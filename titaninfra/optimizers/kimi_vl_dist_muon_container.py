"""FQN optimizer ownership and recovery for Kimi-VL with frozen vision."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import partial

import torch
import torch.distributed as dist
from torchtitan.distributed.fsdp import resolve_fsdp_mesh, resolve_sparse_fsdp_mesh
from torchtitan.distributed.parallelism_context import ParallelismContext

from titaninfra.optimizers.dist_muon_comms import _require_nccl
from titaninfra.optimizers.dist_muon_container import DistMuonContainer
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


class KimiVLDistMuonContainer(DistMuonContainer):
    """Keep frozen vision, native MLA hooks, EP2 storage and the original v1 recipe."""

    dist_muon_layout = "kimi_vl"
    _label = "Kimi-VL"
    _checkpoint_key = _CHECKPOINT_KEY

    @dataclass(kw_only=True, slots=True)
    class Config(DistMuonContainer.Config):
        max_nccl_ctas_for_comms: int = 0

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[torch.nn.Module],
        parallelism_context: ParallelismContext | None = None,
        enable_accelerator_graph: bool = False,
    ):
        self._validate_config(config, model_parts, enable_accelerator_graph)
        context = parallelism_context
        if (
            context is None
            or not dist.is_initialized()
            or dist.get_world_size() != 4
            or (context.dp_replicate, context.dp_shard, context.ep) != (2, 2, 2)
            or (context.tp, context.pp, context.cp) != (1, 1, 1)
        ):
            raise ValueError("Kimi-VL DistMuon requires a four-rank HSDP 2x2 EP2 trainer")
        dense_mesh, _ = resolve_fsdp_mesh(context)
        expert_mesh, _ = resolve_sparse_fsdp_mesh(context)
        if expert_mesh is None:
            raise ValueError("Kimi-VL DistMuon requires a live expert storage mesh")
        groups, frozen = kimi_vl_parameter_groups(model_parts[0], config.layer_lr_overrides)
        transports = _transport_meshes(config.max_nccl_ctas_for_comms, context)
        super().__init__(
            config,
            model_parts=model_parts,
            parallelism_context=context,
            groups=groups,
            make_muon=partial(
                KimiVLDistMuon,
                dense_mesh=dense_mesh,
                expert_mesh=expert_mesh,
                transport_meshes=transports,
            ),
            ns_backend="titaninfra",
            compile_ns=False,
            merge_equal_rates=False,
        )
        self._checkpoint_digest = _recipe_digest(config, self._layouts, frozen)
