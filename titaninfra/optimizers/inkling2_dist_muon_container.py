"""Explicit full-inventory optimizer container for text-only Inkling-2 Mini."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from functools import cache
from typing import Any

import torch
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.components.optim import AdamW, OptimizersContainer
from torchtitan.components.optim.utils import get_flat_optim_state_dict, init_optim_state, load_flat_optim_state_dict

from titaninfra.optimizers.dist_muon_comms import mini_transport_meshes
from titaninfra.optimizers.inkling2_dist_muon import Inkling2DistMuon, _ForeachInkling2DistMuon, _mixed_layer_buckets
from titaninfra.optimizers.inkling2_dist_muon_preflight import (
    _NATIVE_DENSE,
    _NATIVE_EXPERT,
    _VISION,
    _language_inventory,
    build_inkling2_dist_muon_inventory,
)

_CHECKPOINT_KEY = "inkling2_dist_muon_container_recipe_sha256"
_DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32}


@cache
def _vision_inventory():
    rows = build_inkling2_dist_muon_inventory()["parameters"]
    return {row["fqn"]: tuple(row["shape"]) for row in rows if row["role"] == _VISION}


def _parameter_plan(model, overrides):
    text = _language_inventory()
    seen: dict[str, torch.nn.Parameter] = {}
    seen_ids = set()
    named = []
    for raw, parameter in model.named_parameters(remove_duplicate=False):
        fqn = canonical_fqn(raw)
        if fqn in seen or id(parameter) in seen_ids:
            raise ValueError(f"duplicate Mini optimizer parameter {fqn!r}")
        seen[fqn] = parameter
        seen_ids.add(id(parameter))
        named.append((fqn, parameter))
    if missing := text.keys() - seen.keys():
        raise ValueError(f"Mini optimizer inventory is missing FQNs: {sorted(missing)}")

    vision = _vision_inventory()
    if missing := vision.keys() - seen.keys():
        raise ValueError(f"Mini optimizer inventory is missing vision FQNs: {sorted(missing)}")

    rules = {}
    for pattern, scale in (overrides or {}).items():
        if not isinstance(pattern, str) or not pattern or type(scale) not in (int, float):
            raise ValueError("invalid Mini layer LR rule")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"Mini layer LR scale must be finite and positive for {pattern!r}")
        try:
            rules[pattern] = (re.compile(pattern), scale)
        except re.error as error:
            raise ValueError(f"invalid Mini layer LR pattern {pattern!r}: {error}") from error

    used = set()
    frozen = []
    groups = {}
    for fqn, parameter in sorted(named):
        shape, role = text.get(fqn, (vision.get(fqn), _VISION))
        if shape is None or tuple(parameter.shape) != shape:
            raise ValueError(f"unrecognized Mini optimizer FQN or shape: {fqn!r} {tuple(parameter.shape)}")
        if role == _VISION and parameter.requires_grad:
            raise ValueError(f"Mini text-only DistMuon requires frozen vision: {fqn!r}")
        if not parameter.requires_grad:
            frozen.append(fqn)
            continue
        matches = [pattern for pattern, (regex, _) in rules.items() if regex.search(fqn)]
        if len(matches) > 1:
            raise ValueError(f"conflicting Mini layer LR rules for {fqn!r}: {matches}")
        multiplier = 1.0
        if matches:
            (pattern,) = matches
            used.add(pattern)
            multiplier = rules[pattern][1]
        kind = "muon" if role in (_NATIVE_DENSE, _NATIVE_EXPERT) else "adamw"
        groups.setdefault((kind, multiplier), []).append((fqn, parameter))
    if unused := rules.keys() - used:
        raise ValueError(f"Mini layer LR rules matched no trainable FQN: {sorted(unused)}")
    return groups, frozen


def _merge_state(target, source):
    if duplicate := target.keys() & source.keys():
        raise ValueError(f"duplicate Mini optimizer checkpoint keys: {sorted(duplicate)}")
    target.update(source)


class Inkling2DistMuonContainer(OptimizersContainer):
    """Use the pinned TorchTitan step, hooks and scheduler with Mini optimizer groups."""

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        adamw: AdamW.Config
        """Existing AdamW implementation and moment precision for all excluded matrices."""

        layer_lr_overrides: dict[str, float] | None = None
        """Ordered disjoint regexes over canonical trainable FQNs."""

        muon_lr: float = 0.02
        muon_weight_decay: float = 0.1
        muon_momentum: float = 0.95
        muon_nesterov: bool = True
        muon_ns_steps: int = 5
        muon_ns_dtype: str = "bf16"
        muon_compile_ns: bool = False
        muon_ns_backend: str = "titaninfra"
        """Select the native TorchTitan reference only for eager BF16 full matrices."""
        muon_ns_inductor_deterministic: bool | None = None
        muon_adjust_lr_fn: str = "match_rms_adamw"
        ep: int = 4
        """Use EP4 HSDP 2×4 or opt into the validated eight-rank EP8 layout."""
        max_nccl_ctas_for_comms: int = 0
        """Zero keeps FlexShard on its existing storage groups."""

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[torch.nn.Module],
        parallelism_context: Any = None,
        enable_accelerator_graph: bool = False,
        _step_experiment: str | None = None,
    ):
        # Private construction seam for matched step replays. Keep it out of
        # user recipes and the FQN checkpoint format.
        if _step_experiment is not None and (_step_experiment not in ("mixed", "foreach") or config.ep != 8):
            raise ValueError("Mini DistMuon step experiments require EP8 and a single supported mode")
        if len(model_parts) != 1 or enable_accelerator_graph:
            raise ValueError("Mini text-only DistMuon requires one model part and accelerator graphs disabled")
        if config.optimizers or not isinstance(config.adamw, AdamW.Config) or config.adamw.pattern != ".*":
            raise ValueError("Mini DistMuon requires a single AdamW catch-all config")
        if config.muon_ns_dtype not in _DTYPE or type(config.muon_compile_ns) is not bool:
            raise ValueError("invalid Mini DistMuon NS dtype or compile mode")
        if config.muon_ns_backend not in ("titaninfra", "torchtitan"):
            raise ValueError("invalid Mini DistMuon NS backend")
        if config.muon_ns_backend == "torchtitan" and (
            config.muon_compile_ns
            or config.muon_ns_dtype != "bf16"
            or config.muon_ns_inductor_deterministic is not None
        ):
            raise ValueError("the torchtitan DistMuon reference requires eager BF16 Newton-Schulz")
        if type(config.ep) is not int or config.ep not in (4, 8):
            raise ValueError("Mini DistMuon requires EP4 or EP8")
        if config.ep == 8 and (
            config.muon_ns_dtype != "bf16"
            or config.muon_compile_ns
            or config.muon_ns_inductor_deterministic is not None
        ):
            raise ValueError("Mini EP8 DistMuon requires eager BF16 NS without an Inductor determinism override")
        for base in (config.adamw.lr, config.muon_lr):
            if not math.isfinite(base) or base <= 0:
                raise ValueError("Mini DistMuon base learning rates must be finite and positive")
        groups, frozen = _parameter_plan(model_parts[0], config.layer_lr_overrides)
        if {kind for kind, _ in groups} != {"muon", "adamw"}:
            raise ValueError("Mini DistMuon requires both Muon and AdamW trainable parameters")

        self.model_parts = model_parts
        self.optimizers = []
        all_params = []
        layouts = []
        by_lr = {}
        for (kind, multiplier), entries in groups.items():
            lr = (config.muon_lr if kind == "muon" else config.adamw.lr) * multiplier
            if not math.isfinite(lr) or lr <= 0:
                raise ValueError(f"invalid Mini effective base LR for {kind} multiplier {multiplier!r}")
            by_lr.setdefault((kind, lr), []).extend(entries)
        meshes = mini_transport_meshes(config.max_nccl_ctas_for_comms, parallelism_context, config.ep)
        for (kind, lr), entries in sorted(by_lr.items(), key=lambda group: (group[0][0] != "muon", -group[0][1])):
            entries.sort(key=lambda entry: entry[0])
            names, params = zip(*entries, strict=True)
            if kind == "muon":
                buckets = _mixed_layer_buckets(names, ep=config.ep) if _step_experiment == "mixed" else None
                muon_type = _ForeachInkling2DistMuon if _step_experiment == "foreach" else Inkling2DistMuon
                optimizer = muon_type(
                    entries,
                    bucket_configs=buckets,
                    lr=lr,
                    weight_decay=config.muon_weight_decay,
                    momentum=config.muon_momentum,
                    nesterov=config.muon_nesterov,
                    ns_steps=config.muon_ns_steps,
                    ns_dtype=_DTYPE[config.muon_ns_dtype],
                    compile_ns=config.muon_compile_ns,
                    ns_backend=config.muon_ns_backend,
                    ns_inductor_deterministic=config.muon_ns_inductor_deterministic,
                    adjust_lr_fn=config.muon_adjust_lr_fn,
                    ep=config.ep,
                    transport_meshes=meshes,
                )
            else:
                optimizer = replace(config.adamw, lr=lr).build(
                    params=[{"params": params, "param_names": names}],
                    parallelism_context=parallelism_context,
                )
            self.optimizers.append(optimizer)
            all_params.extend(params)
            layouts.append((kind, lr, names))
            self._log_optimizer(optimizer, 0, f"Mini {kind} lr={lr}")
        self._validate_params(all_params)
        self._post_init(all_params)
        recipe_config = asdict(config)
        # A communicator limit changes neither the matrix layout nor any optimizer state.
        recipe_config.pop("max_nccl_ctas_for_comms")
        if config.muon_ns_backend == "titaninfra":
            # Preserve the exact historical v1 payload on both meshes.
            recipe_config.pop("muon_ns_backend")
        if config.ep == 4:
            # Preserve the original optimizer checkpoint identity byte for byte.
            recipe_config.pop("ep")
            tag = "mini-hsdp2x4-ep4-fqn-flat-v1"
        else:
            tag = "mini-fsdp1x8-ep8-fqn-flat-v1"
        recipe = (tag, recipe_config, layouts, frozen)
        self._checkpoint_digest = hashlib.sha256(
            json.dumps(recipe, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()

    def state_dict(self) -> dict[str, Any]:
        flat = {_CHECKPOINT_KEY: self._checkpoint_digest}
        for optimizer in self.optimizers:
            if isinstance(optimizer, Inkling2DistMuon):
                state = optimizer.fqn_state_dict()
            else:
                init_optim_state(optimizer)
                state = get_flat_optim_state_dict(optimizer)
            _merge_state(flat, state)
        return flat

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get(_CHECKPOINT_KEY) != self._checkpoint_digest:
            raise ValueError("Mini optimizer checkpoint requires identical groups, base LR, freeze and recipe")
        expected = self.state_dict()
        if expected.keys() != state_dict.keys():
            missing = sorted(expected.keys() - state_dict.keys())
            extra = sorted(state_dict.keys() - expected.keys())
            raise ValueError(f"Mini optimizer checkpoint keys differ; missing={missing}, extra={extra}")
        rates = {}
        for optimizer in self.optimizers:
            (group,) = optimizer.param_groups
            names = group["param_names"]
            for name in names:
                rates[f"param_groups.{name}.lr"] = f"param_groups.{names[0]}.lr"
        for key, old in expected.items():
            saved = state_dict[key]
            if key in rates:
                valid = (
                    type(saved) in (int, float)
                    and math.isfinite(saved)
                    and saved >= 0
                    and saved == state_dict[rates[key]]
                )
            elif isinstance(old, torch.Tensor):
                valid = isinstance(saved, torch.Tensor) and saved.shape == old.shape and saved.dtype == old.dtype
            else:
                valid = json.dumps(saved) == json.dumps(old)
            if not valid:
                raise ValueError(f"Mini optimizer checkpoint changed field {key!r}")

        for optimizer in self.optimizers:
            if isinstance(optimizer, Inkling2DistMuon):
                optimizer.load_fqn_state_dict(state_dict)
            else:
                load_flat_optim_state_dict(optimizer, state_dict)
