from torchtitan.config.parallelism import ParallelismConfig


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
