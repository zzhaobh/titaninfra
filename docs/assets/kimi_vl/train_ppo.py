from examples.rl import math_env
from titaninfra.config import (
    AdamWConfig,
    CheckpointSchedule,
    CosineSchedulerConfig,
    DisjointGPUConfig,
    ExpertReplayConfig,
    FunctionRubricConfig,
    LoggingConfig,
    MessageEnvironmentConfig,
    MetricsConfig,
    ModelConfig,
    PPOConfig,
    RLConfig,
    RLDiagnosticsConfig,
    RLGeneratorConfig,
    RolloutConfig,
    StabilityConfig,
    SyncConfig,
    TrainConfig,
    VLLMWeightConfig,
)

hf = "/models/Kimi-VL-A3B-Instruct"
model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    # Only the two trainer GPUs form this mesh. The generator pool is separate.
    dp_shard=2,  # Shard dense parameters across trainer ranks.
    dp_replicate=1,  # One copy of the sharded group.
    ep=2,  # Distribute routed experts over the same ranks.
    tp=1,  # Keep each attention projection on one rank.
    pp=1,  # Each rank runs every decoder layer.
    cp=1,  # Each rank processes the full sequence.
    ep_backend="standard",  # Use the standard all-to-all implementation.
    dtype="bf16",  # FSDP casts parameters for mixed-precision computation.
    param_dtype="fp32",  # Keep persistent weights in FP32 for small updates.
    attn_backend="flex",
    attn_mask_type="block_causal",  # Isolate packed documents and conversations.
    ac_mode="selective",  # Recompute selected activations to save memory.
    compile=False,  # Keep Kimi-VL defaults. FlexAttention compiles separately.
)
algorithm = PPOConfig(
    advantage_estimator="batch_mean",
    # Each completion can include both calculator turns.
    num_prompts_per_step=2,
    group_size=8,  # Completions per prompt.
    clip_epsilon=0.2,  # Bound the clipped probability ratio around 1.
    kl_coef=0.0,  # No reference-policy KL penalty.
    loss_reduction="token_mean",
    normalize_advantage=True,  # Scale advantages before computing the policy loss.
    advantage_epsilon=1e-6,
    # Reuse the expert choices made during sampling when scoring the same tokens.
    expert_replay=ExpertReplayConfig(enabled=True),
)
environment = MessageEnvironmentConfig(
    dataset="examples.rl.kimi_tool_math:tool_math_dataset",
    dataset_mode="fixed_batch",
    factory="examples.rl.kimi_tool_math:make_environment",
    timeout_seconds=60.0,
    max_context_tokens=1_024,
)
rubric = FunctionRubricConfig(fn=math_env.reward)
rollout = RolloutConfig(
    # The response limit applies per turn. The environment also caps total history.
    max_prompt_tokens=512,
    max_response_tokens=256,  # Reserve space for the generated continuation.
    temperature=0.5,  # Control sampling randomness.
    top_p=1,
    top_k=0,
    seed=0,
    logprobs_mode="processed_logprobs",
)

logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    rl=RLDiagnosticsConfig(record_rollouts=True, weight_ulp_sample_size=1024),
    checkpoint=CheckpointSchedule(
        interval=1,
        keep_latest_k=3,
    ),
)
train = TrainConfig(
    local_batch_size=1,  # Rows per data rank per microbatch.
    global_batch_size=algorithm.num_prompts_per_step * algorithm.group_size,
    seq_len=8_192,  # Maximum input positions per row, including padding.
    steps=2,
    freeze_params=[
        "vision_tower",
        "vision_encoder",
        "projector",
    ],  # Keep vision components fixed during text RL.
    optimizer=AdamWConfig(
        state_dtype="fp32",  # Keep AdamW first and second moments in FP32.
        lr=1e-6,  # Peak rate before per-group scaling.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,  # Decoupled AdamW weight decay.
    ),
    scheduler=CosineSchedulerConfig(
        warmup_steps=0,  # Start this short run at the base rate.
        min_lr_ratio=0.1,  # Set the decay floor relative to each group's peak.
    ),
    max_grad_norm=1.0,  # Clip the global gradient norm before the update.
    dump_folder="/outputs/kimi-ppo",
    ckpt_subdir="ckpt",
    logging=logging,
)
resources = DisjointGPUConfig(
    # List trainer devices first, then one device per vLLM replica.
    trainer_gpus=2,
    generator_gpus=2,  # Allocate separate devices for vLLM.
    device_ids=("0", "1", "2", "3"),
    rollout_workers=1,
    max_concurrent_rollouts=train.global_batch_size,  # Bound in-flight completions.
    sleep_preserve_parameter_names=["vision_tower.*", "multi_modal_projector.*"],
    startup_timeout_seconds=1800.0,
)
generator = RLGeneratorConfig(
    base_url="http://127.0.0.1:18091",
    max_model_len=2_048,  # Keep the server context aligned with training.
    max_tokens=rollout.max_response_tokens,
    temperature=rollout.temperature,  # Control sampling randomness.
    top_p=rollout.top_p,
    top_k=rollout.top_k,
    seed=rollout.seed,
    # Kimi-VL ends the assistant turn at <|im_end|>.
    stop_token_ids=(163586,),
    enable_prefix_caching=True,
    policy_version=0,
    expected_weight_version="default",
    request_timeout_seconds=120.0,
    weight_request_timeout_seconds=resources.startup_timeout_seconds,
)
config = RLConfig(
    model=model,
    train=train,
    algorithm=algorithm,
    environment=environment,
    rubric=rubric,
    rollout=rollout,
    resources=resources,
    generator=generator,
    weights=VLLMWeightConfig(
        backend="nccl",
        transfer_dtype="bfloat16",
        nccl_base_port=29500,
    ),
    schedule=SyncConfig(max_consecutive_empty_steps=32),
    stability=StabilityConfig(
        mode="strict_native",
        max_abs_logprob_diff=0.1,  # Limit the largest token log-probability gap.
        max_k3_kl=0.01,
    ),
)

if __name__ == "__main__":
    from titaninfra.rl import RLTrainer

    result = RLTrainer(config, hf_ckpt_path=hf).run()
    print(result.steps)
