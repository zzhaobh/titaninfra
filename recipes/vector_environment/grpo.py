"""Development template for synchronous text GRPO with a dedicated environment device."""

from recipes.vector_environment.simulation import MAX_STEPS, build, require_private_score
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    ClusterConfig,
    CosineSchedulerConfig,
    DisjointGPUConfig,
    ExpertReplayConfig,
    FunctionRubricConfig,
    GRPOConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    RendererConfig,
    RLConfig,
    RLDiagnosticsConfig,
    RLGeneratorConfig,
    RolloutConfig,
    StabilityConfig,
    SyncConfig,
    TrainConfig,
    VectorEnvironmentConfig,
    VLLMWeightConfig,
    preflight,
)

hf = "/models/Kimi-VL-A3B-Instruct"
output = "/runs/vector-grpo"

model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    dtype="bf16",
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    ac_mode="selective",
    compile=False,
    ep=2,
    dp_shard=-1,
)
algorithm = GRPOConfig(
    num_prompts_per_step=1,
    group_size=4,
    clip_epsilon=0.2,
    kl_coef=0.0,
    normalize_advantage=True,
    advantage_epsilon=1e-6,
    loss_reduction="token_mean",
    expert_replay=ExpertReplayConfig(enabled=True),
)
logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    rl=RLDiagnosticsConfig(record_rollouts=True),
    checkpoint=CheckpointSchedule(interval=1, keep_latest_k=2),
)
train = TrainConfig(
    steps=2,
    seq_len=2048,
    local_batch_size=1,
    global_batch_size=algorithm.num_prompts_per_step * algorithm.group_size,
    freeze_params=["vision_tower", "vision_encoder", "projector"],
    optimizer=AdamWConfig(lr=1e-6, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1, state_dtype="fp32"),
    scheduler=CosineSchedulerConfig(warmup_steps=0, min_lr_ratio=0.1),
    max_grad_norm=1.0,
    logging=logging,
    dump_folder=output,
    ckpt_subdir=f"{output}/checkpoints",
)
rollout = RolloutConfig(
    temperature=1.0,
    top_p=1,
    top_k=0,
    seed=0,
    logprobs_mode="processed_logprobs",
    max_prompt_tokens=512,
    max_response_tokens=64,
)
environment = VectorEnvironmentConfig(
    factory=build,
    dataset="recipes.vector_environment.simulation:scenes",
    dataset_mode="stream",
    num_envs_per_worker=4,
    max_turns=MAX_STEPS,
    max_context_tokens=train.seq_len - rollout.max_response_tokens,
    timeout_seconds=120.0,
    require_session_score=True,
)
resources = DisjointGPUConfig(
    trainer_gpus=2,
    generator_gpus=1,
    environment_gpus=1,
    max_concurrent_rollouts=train.global_batch_size,
    startup_timeout_seconds=1800.0,
    sleep_preserve_parameter_names=DisjointGPUConfig.serving_preserve_parameter_globs("kimi_vl"),
)
generator = RLGeneratorConfig(
    base_url="http://127.0.0.1:18091",
    max_model_len=train.seq_len,
    request_timeout_seconds=environment.timeout_seconds,
    weight_request_timeout_seconds=resources.startup_timeout_seconds,
    policy_version=0,
    expected_weight_version="default",
    enable_prefix_caching=True,
)
config = RLConfig(
    model=model,
    train=train,
    renderer=RendererConfig(family="kimi_vl"),
    algorithm=algorithm,
    rollout=rollout,
    environment=environment,
    rubric=FunctionRubricConfig(fn=require_private_score),
    resources=resources,
    generator=generator,
    weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
    schedule=SyncConfig(),
    stability=StabilityConfig(mode="strict_native", max_abs_logprob_diff=0.1, max_k3_kl=0.01),
)

if __name__ == "__main__":
    from titaninfra.planning.allocation import controller_gpu_count

    cluster = ClusterConfig(nodes=1, gpus_per_node=controller_gpu_count())
    preflight(rl=config, cluster=cluster).require_valid()
    from titaninfra.rl import RLTrainer

    result = RLTrainer(config, hf_ckpt_path=hf).run()
    if result.steps == 0:
        raise RuntimeError("No optimizer update. Inspect action format, complete groups and reward spread.")
