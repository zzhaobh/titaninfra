"""Full-matrix DistMuon and AdamW ownership, scheduling and FQN checkpoints."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.components.optim.utils import get_flat_optim_state_dict, init_optim_state, load_flat_optim_state_dict
from torchtitan.distributed.parallelism_context import ParallelismContext

from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEY, QKV_DIST_MUON_KEY
from titaninfra.optimizers._dist_muon_matrix import ParameterGroups, QKVPlan, build_matrix_plan, build_qkv_plan
from titaninfra.optimizers._dist_muon_state import _digest, _parameter_identity, validate_fqn_momentum
from titaninfra.optimizers._matrix_update import matrix_factory
from titaninfra.optimizers.dist_muon_core import DistMuon, bind_update_receipt


def _matching_tensor(saved: Any, live: torch.Tensor) -> bool:
    if not isinstance(saved, torch.Tensor) or saved.shape != live.shape or saved.dtype != live.dtype:
        return False
    if isinstance(live, DTensor):
        return (
            isinstance(saved, DTensor) and saved.placements == live.placements and saved.device_mesh == live.device_mesh
        )
    return not isinstance(saved, DTensor)


class DistMuonContainer(OptimizersContainer):
    """Assemble one optimizer per rate and keep TorchTitan's step and model hooks."""

    dist_muon_layout: str
    _label: str
    _checkpoint_key: str
    _checkpoint_digest: str

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        adamw: AdamW.Config
        """Existing AdamW implementation and moment precision for excluded parameters."""

        layer_lr_overrides: dict[str, float] | None = None
        """Disjoint regexes over canonical trainable FQNs."""

        muon_lr: float = 0.02
        muon_weight_decay: float = 0.1
        muon_momentum: float = 0.95
        muon_nesterov: bool = True
        muon_ns_steps: int = 5

    @classmethod
    def _validate_config(
        cls, config: Config, model_parts: list[torch.nn.Module], enable_accelerator_graph: bool
    ) -> None:
        if len(model_parts) != 1 or enable_accelerator_graph:
            raise ValueError(f"{cls._label} DistMuon requires one model part and accelerator graphs disabled")
        if config.optimizers or not isinstance(config.adamw, AdamW.Config) or config.adamw.pattern != ".*":
            raise ValueError(f"{cls._label} DistMuon requires a single AdamW catch-all config")
        if any(not math.isfinite(lr) or lr <= 0 for lr in (config.muon_lr, config.adamw.lr)):
            raise ValueError(f"{cls._label} DistMuon base learning rates must be finite and positive")
        if (
            not math.isfinite(config.muon_weight_decay)
            or config.muon_weight_decay < 0
            or not 0 <= config.muon_momentum < 1
            or type(config.muon_nesterov) is not bool
            or type(config.muon_ns_steps) is not int
            or not 1 <= config.muon_ns_steps < 100
        ):
            raise ValueError(f"Invalid {cls._label} DistMuon decay, momentum or Newton-Schulz settings")

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[torch.nn.Module],
        parallelism_context: ParallelismContext | None,
        groups: ParameterGroups,
        make_muon: Callable[..., DistMuon],
        ns_backend: str,
        compile_ns: bool,
        merge_equal_rates: bool,
    ) -> None:
        self.model_parts = model_parts
        self.ns_backend = ns_backend
        self.compile_ns = compile_ns
        self.optimizers = []
        self._muon_optimizers: set[DistMuon] = set()
        self._layouts: list[tuple[str, float, tuple[str, ...]]] = []
        self._restored_lrs: tuple[float, ...] | None = None

        # Preserve historical group identities even when two different
        # multipliers round to the same floating-point rate.
        rates = {}
        ordered: ParameterGroups = {}
        for (kind, multiplier), entries in groups.items():
            lr = (config.muon_lr if kind == "muon" else config.adamw.lr) * multiplier
            if not math.isfinite(lr) or lr <= 0:
                raise ValueError(f"Invalid {self._label} effective {kind} learning rate {lr!r}")
            key = (kind, lr if merge_equal_rates else multiplier)
            rates[key] = lr
            ordered.setdefault(key, []).extend(entries)

        all_params = []
        for key in sorted(ordered, key=lambda item: (item[0] != "muon", -item[1])):
            kind, lr = key[0], rates[key]
            entries = sorted(ordered[key], key=lambda entry: entry[0])
            names, params = zip(*entries, strict=True)
            if kind == "muon":
                optimizer = make_muon(
                    entries,
                    lr=lr,
                    weight_decay=config.muon_weight_decay,
                    momentum=config.muon_momentum,
                    nesterov=config.muon_nesterov,
                    ns_steps=config.muon_ns_steps,
                )
                if (
                    optimizer.dist_muon_layout != self.dist_muon_layout
                    or optimizer.ns_backend != ns_backend
                    or optimizer.compile_ns is not compile_ns
                ):
                    raise ValueError(f"{self._label} DistMuon leaf layout or NS execution differs from its recipe")
                self._muon_optimizers.add(optimizer)
            else:
                optimizer = replace(config.adamw, lr=lr).build(
                    params=[{"params": params, "param_names": names}],
                    parallelism_context=parallelism_context,
                )
            (group,) = optimizer.param_groups
            if (
                tuple(group["param_names"]) != names
                or tuple(map(id, group["params"])) != tuple(map(id, params))
                or group["lr"] != lr
            ):
                raise ValueError(f"{self._label} {kind} changed its parameter ownership or learning rate")
            self.optimizers.append(optimizer)
            all_params.extend(params)
            self._layouts.append((kind, lr, names))
            self._log_optimizer(optimizer, 0, f"{self._label} {kind} lr={lr}")
        self._validate_params(all_params)
        self._post_init(all_params)
        # Never override step. PyTorch can wrap both a subclass and its
        # parent, consuming the same model statistics twice in post-hooks.
        self.register_step_pre_hook(self._check_restored_lrs)
        bind_update_receipt(self)

    @staticmethod
    def _muon_state_dict(optimizer: DistMuon) -> dict[str, Any]:
        return get_flat_optim_state_dict(optimizer)

    @staticmethod
    def _load_muon_state_dict(optimizer: DistMuon, flat: dict[str, Any]) -> None:
        load_flat_optim_state_dict(optimizer, flat)

    def state_dict(self) -> dict[str, Any]:
        flat = {self._checkpoint_key: self._checkpoint_digest}
        for optimizer in self.optimizers:
            if optimizer in self._muon_optimizers:
                # FlexShard needs one momentum buffer and no per-parameter
                # step. Avoid a zero-gradient redistribution and NS pass.
                for param in optimizer.param_groups[0]["params"]:
                    if "momentum_buffer" not in optimizer.state[param]:
                        optimizer.state[param]["momentum_buffer"] = torch.zeros_like(
                            param, memory_format=torch.preserve_format
                        )
                state = self._muon_state_dict(optimizer)
            else:
                init_optim_state(optimizer)
                state = get_flat_optim_state_dict(optimizer)
            if overlap := flat.keys() & state.keys():
                raise ValueError(f"Duplicate {self._label} optimizer checkpoint keys: {sorted(overlap)}")
            flat.update(state)
        return flat

    def _validate_checkpoint(self, flat: dict[str, Any]) -> tuple[float, ...]:
        if flat.get(self._checkpoint_key) != self._checkpoint_digest:
            raise ValueError(
                f"{self._label} optimizer checkpoint requires identical groups, inventory, base LR, freeze and recipe"
            )
        expected = self.state_dict()
        if expected.keys() != flat.keys():
            missing = sorted(expected.keys() - flat.keys())
            extra = sorted(flat.keys() - expected.keys())
            raise ValueError(f"{self._label} optimizer checkpoint keys differ; missing={missing}, extra={extra}")

        leaders = []
        rates = {}
        for optimizer in self.optimizers:
            (group,) = optimizer.param_groups
            names = group["param_names"]
            if optimizer in self._muon_optimizers:
                validate_fqn_momentum(group, flat, bound=True)
                # FlexShard coefficients and adapter recipes require tuples,
                # including nested schedules. JSON alone also accepts lists.
                # Check every member before loading any optimizer and leave
                # legacy AdamW sequence representations untouched.
                for field, value in group.items():
                    if field in ("params", "param_names") or not isinstance(value, tuple):
                        continue
                    for name in names:
                        key = f"param_groups.{name}.{field}"
                        if flat[key] != value:
                            raise ValueError(f"{self._label} optimizer checkpoint changed field {key!r}")
            leader = f"param_groups.{names[0]}.lr"
            leaders.append(leader)
            for name in names:
                rates[f"param_groups.{name}.lr"] = leader

        for key, old in expected.items():
            saved = flat[key]
            if key in rates:
                valid = (
                    type(saved) in (int, float) and math.isfinite(saved) and saved >= 0 and saved == flat[rates[key]]
                )
            elif isinstance(old, torch.Tensor):
                valid = _matching_tensor(saved, old)
            else:
                valid = json.dumps(saved) == json.dumps(old)
            if not valid:
                raise ValueError(f"{self._label} optimizer checkpoint changed field {key!r}")
        return tuple(float(flat[key]) for key in leaders)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        restored_lrs = self._validate_checkpoint(state_dict)
        for optimizer in self.optimizers:
            # DCP can restore schedulers before or after optimizers. Compare
            # the live and saved rates only when both objects have loaded.
            live_lr = optimizer.param_groups[0]["lr"]
            if optimizer in self._muon_optimizers:
                self._load_muon_state_dict(optimizer, state_dict)
            else:
                load_flat_optim_state_dict(optimizer, state_dict)
            optimizer.param_groups[0]["lr"] = live_lr
        self._restored_lrs = restored_lrs

    def _check_restored_lrs(self, _optimizer: torch.optim.Optimizer, _args: tuple, _kwargs: dict) -> None:
        if self._restored_lrs is not None:
            live_lrs = tuple(float(optimizer.param_groups[0]["lr"]) for optimizer in self.optimizers)
            if live_lrs != self._restored_lrs:
                raise ValueError(f"Restored {self._label} optimizer learning rates disagree with the resumed scheduler")
            self._restored_lrs = None


class MatrixDistMuonContainer(DistMuonContainer):
    """One canonical optimizer owner per parameter, with complete-matrix Newton-Schulz."""

    dist_muon_layout = "matrix"
    _label = "Matrix"
    _checkpoint_key = MATRIX_DIST_MUON_KEY
    _build_plan = staticmethod(build_matrix_plan)

    @dataclass(kw_only=True, slots=True)
    class Config(DistMuonContainer.Config):
        muon_min_ndim_size: int = 4096
        muon_scale_factor: float = 0.2
        max_nccl_ctas_for_comms: int = 0
        ns_backend: str = "titaninfra"
        matrix_signature: str | None = None
        """Ownership resolved before FSDP. Direct, already materialized builds may omit it."""

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[torch.nn.Module],
        parallelism_context: ParallelismContext | None = None,
        enable_accelerator_graph: bool = False,
        replicated_group: torch.distributed.ProcessGroup | None = None,
    ):
        self._validate_config(config, model_parts, enable_accelerator_graph)
        if config.ns_backend != "titaninfra" or config.muon_scale_factor != 0.2:
            raise ValueError("Matrix DistMuon requires eager TitanInfra BF16 NS with match_rms_adamw scale 0.2")
        if type(config.max_nccl_ctas_for_comms) is not int or config.max_nccl_ctas_for_comms != 0:
            raise ValueError("Matrix DistMuon uses the storage mesh without an NCCL CTA cap")
        if config.layer_lr_overrides:
            raise ValueError("Matrix DistMuon does not support layer_lr_overrides")
        model = model_parts[0]
        plan = self._build_plan(model, muon_min_ndim_size=config.muon_min_ndim_size)
        signature = plan.signature()
        if config.matrix_signature is not None and signature != config.matrix_signature:
            raise ValueError("Matrix DistMuon ownership differs from the pre-sharding matrix signature")
        if isinstance(plan, QKVPlan):
            from titaninfra.optimizers._matrix_update import qkv_factory

            if replicated_group is not None:
                raise ValueError("Replicated drafts require the complete matrix layout")
            if not plan.heads:
                raise ValueError("Per-head DistMuon requires a trainable QKV projection above the matrix threshold")
            if config.matrix_signature is None and any(isinstance(p, DTensor) for p in model.parameters()):
                raise ValueError("Sharded QKV DistMuon requires the pre-sharding matrix signature")
            groups = plan.matrix.groups
            make_muon = qkv_factory(plan, parallelism_context)
        else:
            groups = plan.groups
            make_muon = matrix_factory(plan, parallelism_context, replicated_group=replicated_group)
        super().__init__(
            config,
            model_parts=model_parts,
            parallelism_context=parallelism_context,
            groups=groups,
            make_muon=make_muon,
            ns_backend=config.ns_backend,
            compile_ns=False,
            merge_equal_rates=False,
        )
        inventory = {canonical_fqn(name): _parameter_identity(p) for name, p in model.named_parameters()}
        self._checkpoint_digest = _digest(
            {
                "layout": self.dist_muon_layout,
                "recipe": asdict(replace(config, matrix_signature=signature)),
                "groups": self._layouts,
                "inventory": inventory,
            }
        )


class QKVDistMuonContainer(MatrixDistMuonContainer):
    """Resolve complete projection heads for NS, preserving whole-parameter optimizer state."""

    dist_muon_layout = "qkv"
    _label = "QKV"
    _checkpoint_key = QKV_DIST_MUON_KEY
    _build_plan = staticmethod(build_qkv_plan)

    @dataclass(kw_only=True, slots=True)
    class Config(MatrixDistMuonContainer.Config):
        """Bind the same hyperparameters with a distinct per-head checkpoint identity."""
