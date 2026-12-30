"""Loop-weight adapter for the full-matrix DistMuon container."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import cache
from typing import Any

import torch

from titaninfra.optimizers._dist_muon_matrix import ParameterGroups, canonical_parameters, group_parameters
from titaninfra.optimizers.dist_muon_comms import mini_transport_meshes
from titaninfra.optimizers.dist_muon_container import DistMuonContainer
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


def _parameter_plan(
    model: torch.nn.Module, overrides: dict[str, float] | None
) -> tuple[ParameterGroups, tuple[str, ...]]:
    text = _language_inventory()
    named = canonical_parameters(model, label="Mini")
    if missing := text.keys() - named.keys():
        raise ValueError(f"Mini optimizer inventory is missing FQNs: {sorted(missing)}")
    vision = _vision_inventory()
    if missing := vision.keys() - named.keys():
        raise ValueError(f"Mini optimizer inventory is missing vision FQNs: {sorted(missing)}")

    def kind_for(fqn: str, parameter: torch.nn.Parameter) -> str | None:
        shape, role = text.get(fqn, (vision.get(fqn), _VISION))
        if shape is None or tuple(parameter.shape) != shape:
            raise ValueError(f"unrecognized Mini optimizer FQN or shape: {fqn!r} {tuple(parameter.shape)}")
        if role == _VISION and parameter.requires_grad:
            raise ValueError(f"Mini text-only DistMuon requires frozen vision: {fqn!r}")
        if not parameter.requires_grad:
            return None
        return "muon" if role in (_NATIVE_DENSE, _NATIVE_EXPERT) else "adamw"

    return group_parameters(named, overrides, kind_for, label="Mini")


class Inkling2DistMuonContainer(DistMuonContainer):
    """Keep the Loop inventory, EP meshes, experiment seam and v1 recipe."""

    dist_muon_layout = "loop"
    _label = "Mini"
    _checkpoint_key = _CHECKPOINT_KEY

    @dataclass(kw_only=True, slots=True)
    class Config(DistMuonContainer.Config):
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
        self._validate_config(config, model_parts, enable_accelerator_graph)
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
        groups, frozen = _parameter_plan(model_parts[0], config.layer_lr_overrides)
        if {kind for kind, _ in groups} != {"muon", "adamw"}:
            raise ValueError("Mini DistMuon requires both Muon and AdamW trainable parameters")

        meshes = mini_transport_meshes(config.max_nccl_ctas_for_comms, parallelism_context, config.ep)
        muon_type = _ForeachInkling2DistMuon if _step_experiment == "foreach" else Inkling2DistMuon

        def make_muon(entries: list[tuple[str, torch.Tensor]], **kwargs: Any) -> Inkling2DistMuon:
            buckets = None
            if _step_experiment == "mixed":
                buckets = _mixed_layer_buckets(tuple(name for name, _ in entries), ep=config.ep)
            return muon_type(
                entries,
                bucket_configs=buckets,
                ns_dtype=_DTYPE[config.muon_ns_dtype],
                compile_ns=config.muon_compile_ns,
                ns_backend=config.muon_ns_backend,
                ns_inductor_deterministic=config.muon_ns_inductor_deterministic,
                adjust_lr_fn=config.muon_adjust_lr_fn,
                ep=config.ep,
                transport_meshes=meshes,
                **kwargs,
            )

        super().__init__(
            config,
            model_parts=model_parts,
            parallelism_context=parallelism_context,
            groups=groups,
            make_muon=make_muon,
            ns_backend=config.muon_ns_backend,
            compile_ns=config.muon_compile_ns,
            merge_equal_rates=True,
        )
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
        recipe = (tag, recipe_config, self._layouts, frozen)
        self._checkpoint_digest = hashlib.sha256(
            json.dumps(recipe, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()

    @staticmethod
    def _muon_state_dict(optimizer: Inkling2DistMuon) -> dict[str, Any]:
        # Historical Loop checkpoints also bind each group's membership and recipe.
        return optimizer.fqn_state_dict()

    @staticmethod
    def _load_muon_state_dict(optimizer: Inkling2DistMuon, flat: dict[str, Any]) -> None:
        optimizer.load_fqn_state_dict(flat)
