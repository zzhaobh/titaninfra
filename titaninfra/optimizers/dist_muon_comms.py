"""NCCL preflight and dedicated DistMuon redistribution meshes for the pinned engine."""

import torch
import torch.distributed as dist

from titaninfra.optimizers.dist_muon_core import DistMuon


def _require_nccl(parallelism_context):
    if parallelism_context is None:
        raise ValueError("train.optimizer.max_nccl_ctas_for_comms requires a parallelism_context")
    backend = dist.get_backend() if dist.is_initialized() else None
    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or not dist.is_nccl_available()
        or not backend
        or (backend != "nccl" and "cuda:nccl" not in backend.split(","))
    ):
        raise ValueError(
            "Positive train.optimizer.max_nccl_ctas_for_comms requires CUDA and an initialized NCCL backend, "
            f"got {backend!r}. "
            "Set train.optimizer.max_nccl_ctas_for_comms=0 to disable dedicated communicators."
        )


class DistMuonCommsConfig(DistMuon.Config):
    """Bind K3 roles and check workers before FlexShard creates communicators."""

    __slots__ = ()
    dist_muon_layout = "mla_kda"

    def parameter_group(self, model, claimed):
        from titaninfra.optimizers.dist_muon import matrix_group

        return matrix_group(model, self, claimed)

    def build(self, *, params, parallelism_context=None):
        if self.max_nccl_ctas_for_comms > 0:
            _require_nccl(parallelism_context)
        if getattr(parallelism_context, "tp", 1) != 1:
            raise ValueError("K3 DistMuon requires tp=1 on the bound mesh")
        return DistMuon(self, params=params, parallelism_context=parallelism_context)


def mini_transport_meshes(cap, parallelism_context, ep):
    """Create a single dense transport mesh per rank, shared by all Mini learning rates."""
    if cap == 0:
        return ()
    _require_nccl(parallelism_context)
    context = parallelism_context
    if (
        (context.tp, context.cp, context.pp) != (1, 1, 1)
        or context.ep != ep
        or (context.dp_replicate, context.dp_shard) != (8 // ep, ep)
    ):
        raise ValueError("Mini DistMuon redistribution requires the matching EP4 or EP8 trainer mesh")
    # Expert matrices are already complete in local storage on both Mini layouts.
    # Keep FSDP's groups intact and use the same split policy as native DistMuon.
    options = dist.ProcessGroupNCCL.Options()
    options.config.max_ctas = cap
    options.config.split_share = 0
    meshes = context.build_optimizer_meshes([("dp_shard",)], backend=dist.Backend.NCCL, pg_options=options)
    # A mismatch would silently fall back to the uncapped storage group in FlexShard.
    if len(meshes) != 1 or not torch.equal(meshes[0].mesh, context.get_mesh("dp_shard").mesh):
        raise ValueError("Mini DistMuon NCCL transport ranks differ from the dp_shard storage ranks")
    return meshes
