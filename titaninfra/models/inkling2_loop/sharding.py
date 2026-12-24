import os
from typing import TYPE_CHECKING

from titaninfra.config._dist_muon import validate_mini_muon_shard
from titaninfra.config._pipeline import MINI_NUM_EXPERTS, resolve_dp_degree, validate_inkling2_parallelism

if TYPE_CHECKING:
    from torchtitan.config.parallelism import ParallelismConfig


def resolve_data_parallel(model, *, world_size: int | None = None) -> tuple[int, int]:
    """Resolve the Mini world-DP mesh without counting EP as extra data ranks.

    Use the launcher's global size, even when a node hosts only part of the
    mesh. Outside torchrun a fully specified mesh can be validated offline.
    """
    replica, shard, ep = model.dp_replicate, model.dp_shard, model.ep
    if any(type(v) is not int for v in (replica, shard, ep)) or replica < 1 or ep < 1 or (shard < 1 and shard != -1):
        raise ValueError("Mini needs positive DP and EP degrees or dp_shard=-1 for automatic sharding")
    validate_inkling2_parallelism(
        tp=model.tp, cp=model.cp, pp=model.pp, ep=ep, dp_shard=shard, num_experts=MINI_NUM_EXPERTS
    )
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", replica * shard if shard != -1 else 1))
    dp = resolve_dp_degree(model, world_size)
    return dp, dp // replica


def validate_dist_muon_mesh(model, train) -> int:
    """Validate full-matrix storage independently of the EP token dispatcher.

    Both dispatchers preserve expert-axis sharding. The optimizer and its
    checkpoint layout still require one complete EP group per DP shard group.
    """
    _, shard = resolve_data_parallel(model)
    return validate_mini_muon_shard(model, train, shard)


def validate_parallelism(parallelism: "ParallelismConfig", num_experts: int) -> None:
    validate_inkling2_parallelism(
        tp=parallelism.tensor_parallel_degree,
        cp=parallelism.context_parallel_degree,
        pp=parallelism.pipeline_parallel_degree,
        ep=parallelism.expert_parallel_degree,
        dp_shard=parallelism.data_parallel_shard_degree,
        num_experts=num_experts,
    )
