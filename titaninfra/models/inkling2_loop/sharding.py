import os

from torchtitan.config.parallelism import ParallelismConfig


def resolve_data_parallel(model, *, world_size: int | None = None) -> tuple[int, int]:
    """Resolve the Mini world-DP mesh without counting EP as extra data ranks.

    Use the launcher's global size, even when a node hosts only part of the
    mesh. Outside torchrun a fully specified mesh can be validated offline.
    """
    from .flavors import MODEL_FLAVORS

    replica, shard, ep = model.dp_replicate, model.dp_shard, model.ep
    if any(type(v) is not int for v in (replica, shard, ep)) or replica < 1 or ep < 1 or (shard < 1 and shard != -1):
        raise ValueError("Mini needs positive DP and EP degrees or dp_shard=-1 for automatic sharding")
    if (model.tp, model.cp, model.pp) != (1, 1, 1):
        raise ValueError("Mini Grain requires world DP with TP=CP=PP=1")
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", replica * shard if shard != -1 else 1))
    if type(world_size) is not int or world_size < 1 or world_size % replica:
        raise ValueError("Mini dp_replicate must divide the global world size")
    if shard == -1:
        shard = world_size // replica
    if shard * replica != world_size:
        raise ValueError("Mini dp_shard * dp_replicate must equal the global world size")
    if shard % ep or MODEL_FLAVORS["Mini"].num_experts % ep:
        raise ValueError("Mini EP must divide both dp_shard and the number of experts")
    return world_size, shard


def validate_dist_muon_mesh(model, train) -> int:
    """Validate the two Mini full-matrix SFT layouts before creating any optimizer group."""
    _, shard = resolve_data_parallel(model)
    if model.ep_backend != "standard" or (model.dp_replicate, shard, model.ep) not in ((2, 4, 4), (1, 8, 8)):
        raise ValueError("Mini DistMuon Grain SFT needs standard EP4 on 2x4 or EP8 on 1x8")
    if model.ep == 8 and (
        train.dist_muon_compile_ns is not False
        or train.muon_ns_dtype != "bf16"
        or train.muon_ns_inductor_deterministic is not None
    ):
        raise ValueError("Mini DistMuon Grain SFT on EP8 requires eager BF16 Newton-Schulz")
    return model.ep


def validate_parallelism(parallelism: ParallelismConfig, num_experts: int) -> None:
    ep = parallelism.expert_parallel_degree
    if (
        parallelism.tensor_parallel_degree != 1
        or parallelism.pipeline_parallel_degree != 1
        or parallelism.context_parallel_degree != 1
        or ep < 1
        or num_experts % ep
        or (parallelism.data_parallel_shard_degree != -1 and parallelism.data_parallel_shard_degree % ep)
    ):
        raise ValueError("Inkling 2 requires FSDP or HSDP with standard EP dividing both the expert count and dp_shard")
