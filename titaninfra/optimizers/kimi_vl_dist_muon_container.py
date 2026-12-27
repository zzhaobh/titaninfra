"""FQN optimizer ownership and recovery for Kimi-VL text GRPO."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch
import torch.distributed as dist
from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.components.optim.utils import get_flat_optim_state_dict, init_optim_state, load_flat_optim_state_dict
from torchtitan.distributed.fsdp import resolve_fsdp_mesh, resolve_sparse_fsdp_mesh
from torchtitan.distributed.parallelism_context import ParallelismContext

from titaninfra.optimizers._dist_muon_state import validate_fqn_momentum
from titaninfra.optimizers.dist_muon_comms import _require_nccl
from titaninfra.optimizers.kimi_vl_dist_muon import (
    KimiVLDistMuon,
    kimi_vl_parameter_groups,
    kimi_vl_parameter_inventory,
)

_CHECKPOINT_KEY = "kimi_vl_dist_muon_container_recipe_sha256"
_LAYOUT = "kimi-vl-a3b-hsdp2x2-ep2-full-matrix-v1"


def _transport_meshes(cap: int, context: ParallelismContext) -> tuple:
    if cap == 0:
        return ()
    _require_nccl(context)
    options = dist.ProcessGroupNCCL.Options()
    options.config.max_ctas = cap
    options.config.split_share = 0
    meshes = context.build_optimizer_meshes([("dp_shard",)], backend=dist.Backend.NCCL, pg_options=options)
    if len(meshes) != 1 or not torch.equal(meshes[0].mesh, context.get_mesh("dp_shard").mesh):
        raise ValueError("Kimi DistMuon NCCL transport ranks differ from dp_shard storage ranks")
    return tuple(meshes)


def _recipe_digest(config: KimiVLDistMuonContainer.Config, layouts: list, frozen: tuple[str, ...]) -> str:
    recipe = asdict(config)
    recipe.pop("max_nccl_ctas_for_comms")
    inventory = [(name, entry.shape, entry.role) for name, entry in sorted(kimi_vl_parameter_inventory().items())]
    payload = (_LAYOUT, "titaninfra-eager-bf16-quintic-match_rms_adamw", recipe, layouts, frozen, inventory)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _validate_checkpoint(expected: dict[str, Any], flat: dict[str, Any], optimizers: list) -> tuple[float, ...]:
    if flat.get(_CHECKPOINT_KEY) != expected[_CHECKPOINT_KEY]:
        raise ValueError("Kimi optimizer checkpoint requires identical inventory, groups, base rates and NS recipe")
    if expected.keys() != flat.keys():
        raise ValueError(
            f"Kimi optimizer checkpoint keys differ; missing={sorted(expected.keys() - flat.keys())}, "
            f"extra={sorted(flat.keys() - expected.keys())}"
        )
    rates = {}
    rate_order = []
    for optimizer in optimizers:
        (group,) = optimizer.param_groups
        if isinstance(optimizer, KimiVLDistMuon):
            validate_fqn_momentum(group, flat, bound=True)
        names = group["param_names"]
        leader = f"param_groups.{names[0]}.lr"
        rate_order.append(leader)
        for name in names:
            rates[f"param_groups.{name}.lr"] = leader
    for key, old in expected.items():
        saved = flat[key]
        if key in rates:
            valid = type(saved) in (int, float) and math.isfinite(saved) and saved >= 0 and saved == flat[rates[key]]
        elif isinstance(old, torch.Tensor):
            valid = isinstance(saved, torch.Tensor) and saved.shape == old.shape and saved.dtype == old.dtype
        else:
            valid = json.dumps(saved) == json.dumps(old)
        if not valid:
            raise ValueError(f"Kimi optimizer checkpoint changed field {key!r}")
    return tuple(float(flat[key]) for key in rate_order)


class KimiVLDistMuonContainer(OptimizersContainer):
    """One complete-matrix optimizer per Muon rate and one AdamW per AdamW rate."""

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        adamw: AdamW.Config
        layer_lr_overrides: dict[str, float] | None = None
        muon_lr: float = 0.02
        muon_weight_decay: float = 0.1
        muon_momentum: float = 0.95
        muon_nesterov: bool = True
        muon_ns_steps: int = 5
        max_nccl_ctas_for_comms: int = 0

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[torch.nn.Module],
        parallelism_context: ParallelismContext | None = None,
        enable_accelerator_graph: bool = False,
    ):
        if len(model_parts) != 1 or enable_accelerator_graph:
            raise ValueError("Kimi text DistMuon requires one model part and accelerator graphs disabled")
        if config.optimizers or not isinstance(config.adamw, AdamW.Config) or config.adamw.pattern != ".*":
            raise ValueError("Kimi text DistMuon requires a single AdamW catch-all")
        if (
            not math.isfinite(config.muon_lr) or config.muon_lr <= 0
            or not math.isfinite(config.adamw.lr) or config.adamw.lr <= 0
            or not math.isfinite(config.muon_weight_decay) or config.muon_weight_decay < 0
            or not 0 <= config.muon_momentum < 1 or type(config.muon_nesterov) is not bool
            or type(config.muon_ns_steps) is not int or not 1 <= config.muon_ns_steps < 100
        ):
            raise ValueError("Invalid Kimi DistMuon optimizer rates or Newton-Schulz settings")
        context = parallelism_context
        if (
            context is None or not dist.is_initialized() or dist.get_world_size() != 4
            or (context.dp_replicate, context.dp_shard, context.ep) != (2, 2, 2)
            or (context.tp, context.pp, context.cp) != (1, 1, 1)
        ):
            raise ValueError("Kimi text DistMuon requires a four-rank HSDP 2x2 EP2 trainer")
        dense_mesh, _ = resolve_fsdp_mesh(context)
        expert_mesh, _ = resolve_sparse_fsdp_mesh(context)
        if expert_mesh is None:
            raise ValueError("Kimi text DistMuon requires a live expert storage mesh")
        groups, frozen = kimi_vl_parameter_groups(model_parts[0], config.layer_lr_overrides)
        transports = _transport_meshes(config.max_nccl_ctas_for_comms, context)
        self.model_parts = model_parts
        self.optimizers = []
        self._restored_lrs = None
        all_params = []
        layouts = []
        for (kind, multiplier), entries in sorted(groups.items(), key=lambda row: (row[0][0] != "muon", -row[0][1])):
            lr = (config.muon_lr if kind == "muon" else config.adamw.lr) * multiplier
            if not math.isfinite(lr) or lr <= 0:
                raise ValueError(f"Invalid Kimi effective {kind} learning rate {lr!r}")
            names, params = zip(*entries, strict=True)
            if kind == "muon":
                optimizer = KimiVLDistMuon(
                    entries,
                    dense_mesh=dense_mesh,
                    expert_mesh=expert_mesh,
                    transport_meshes=transports,
                    lr=lr,
                    weight_decay=config.muon_weight_decay,
                    momentum=config.muon_momentum,
                    nesterov=config.muon_nesterov,
                    ns_steps=config.muon_ns_steps,
                )
            else:
                optimizer = replace(config.adamw, lr=lr).build(
                    params=[{"params": params, "param_names": names}],
                    parallelism_context=context,
                )
            self._log_optimizer(optimizer, 0, f"Kimi text {kind} lr={lr}")
            self.optimizers.append(optimizer)
            all_params.extend(params)
            layouts.append((kind, lr, names))
        self._validate_params(all_params)
        self._post_init(all_params)
        self._checkpoint_digest = _recipe_digest(config, layouts, frozen)

    def state_dict(self) -> dict[str, Any]:
        flat = {_CHECKPOINT_KEY: self._checkpoint_digest}
        for optimizer in self.optimizers:
            if isinstance(optimizer, KimiVLDistMuon):
                # Materialize DCP placeholders without a full zero-gradient NS pass.
                for group in optimizer.param_groups:
                    for param in group["params"]:
                        if "momentum_buffer" not in optimizer.state[param]:
                            optimizer.state[param]["momentum_buffer"] = torch.zeros_like(
                                param, memory_format=torch.preserve_format
                            )
            else:
                init_optim_state(optimizer)
            state = get_flat_optim_state_dict(optimizer)
            if overlap := flat.keys() & state.keys():
                raise ValueError(f"Duplicate Kimi checkpoint keys: {sorted(overlap)}")
            flat.update(state)
        return flat

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        restored_lrs = _validate_checkpoint(self.state_dict(), state_dict, self.optimizers)
        for optimizer in self.optimizers:
            # DCP can restore scheduler and optimizer in either order. Leave
            # the live rate intact and compare it against the saved rate before
            # the first update, after both stateful objects have loaded.
            live_lr = optimizer.param_groups[0]["lr"]
            load_flat_optim_state_dict(optimizer, state_dict)
            optimizer.param_groups[0]["lr"] = live_lr
        self._restored_lrs = restored_lrs

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        if self._restored_lrs is not None:
            live_lrs = tuple(float(optimizer.param_groups[0]["lr"]) for optimizer in self.optimizers)
            if live_lrs != self._restored_lrs:
                raise ValueError("Restored Kimi optimizer learning rates disagree with the resumed scheduler")
            self._restored_lrs = None
        return super().step(closure)
