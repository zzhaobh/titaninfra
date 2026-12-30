"""Kimi-VL image GRPO with DistMuon on four trainers and four vLLM replicas.

Start from a model snapshot with fresh optimizer state. Existing AdamW runs
resume with kimi_geometry3k. Image rollout uses standard EP without route
replay. The language model keeps its native FlexAttention QK-Clip hook.
"""

from titaninfra.config import (
    CheckpointSchedule,
    CosineSchedulerConfig,
    DisjointGPUConfig,
    DistMuonConfig,
    EvaluationConfig,
    ExpertReplayConfig,
    FunctionRubricConfig,
    GRPOConfig,
    LoggingConfig,
    MessageEnvironmentConfig,
    MetricsConfig,
    ModelConfig,
    RLConfig,
    RLGeneratorConfig,
    RolloutConfig,
    StabilityConfig,
    SyncConfig,
    TrainConfig,
    VLLMWeightConfig,
)
from titaninfra.data.sft.encoders.kimi_vl import KIMI_VL_IM_END_TOKEN_ID

hf = "/models/Kimi-VL-A3B-Instruct"
snapshot = "/datasets/geometry3k"
dataset = "titaninfra.rl.datasets.geometry3k:split_tasks"

model = ModelConfig(
    name="kimi_k2_7/Kimi-VL-A3B",
    dp_replicate=2,
    dp_shard=2,
    ep=2,
    ep_backend="standard",
    freeze_expert_bias=True,
    tp=1,
    pp=1,
    cp=1,
    dtype="bf16",
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    ac_mode="selective",
    compile=False,
)
algorithm = GRPOConfig(
    num_prompts_per_step=4,
    group_size=4,
    clip_epsilon=0.2,
    kl_coef=0.0,
    normalize_advantage=True,
    advantage_epsilon=1e-6,
    loss_reduction="token_mean",
    expert_replay=ExpertReplayConfig(enabled=False),
)
rollout = RolloutConfig(
    max_prompt_tokens=1024,
    max_response_tokens=3584,
    temperature=0.5,
    top_p=1,
    top_k=0,
    seed=0,
    logprobs_mode="processed_logprobs",
)
logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(interval=1, keep_latest_k=3),
)
train = TrainConfig(
    local_batch_size=1,
    global_batch_size=algorithm.num_prompts_per_step * algorithm.group_size,
    seq_len=8192,
    steps=2,
    freeze_params=["vision_encoder"],  # Includes the projector in the training model.
    optimizer=DistMuonConfig(
        dist_muon_compile_ns=False,
        dist_muon_ns_backend="titaninfra",
        muon_lr=5e-6,
        muon_momentum=0.95,
        muon_nesterov=True,
        muon_ns_steps=5,
        muon_weight_decay=0.0,
        muon_min_ndim_size=4096,
        muon_scale_factor=0.2,
        muon_ns_dtype="bf16",
        muon_gather_mode=True,
        muon_include_router=False,
        # AdamW for embeddings, output, norms and routers.
        lr=1e-6,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        state_dtype="fp32",
    ),
    scheduler=CosineSchedulerConfig(warmup_steps=0, min_lr_ratio=0.1),
    max_grad_norm=1.0,
    dump_folder="/outputs/kimi-geometry3k-dist-muon",
    ckpt_subdir="checkpoints",
    logging=logging,
)
resources = DisjointGPUConfig(
    trainer_gpus=4,
    generator_gpus=4,
    rollout_workers=1,
    max_concurrent_rollout_groups=algorithm.num_prompts_per_step,
    max_concurrent_rollouts=train.global_batch_size,
    sleep_preserve_parameter_names=DisjointGPUConfig.serving_preserve_parameter_globs("kimi_vl"),
    startup_timeout_seconds=1800.0,
)
config = RLConfig(
    model=model,
    train=train,
    algorithm=algorithm,
    rollout=rollout,
    resources=resources,
    generator=RLGeneratorConfig(
        base_url="http://127.0.0.1:18091",
        seed=rollout.seed,
        policy_version=0,
        expected_weight_version="default",
        image_inputs=True,
        max_model_len=train.seq_len,
        stop_token_ids=(KIMI_VL_IM_END_TOKEN_ID,),
        enable_prefix_caching=False,
        request_timeout_seconds=None,
        weight_request_timeout_seconds=resources.startup_timeout_seconds,
    ),
    environment=MessageEnvironmentConfig(
        dataset=dataset,
        dataset_mode="stream",
        dataset_kwargs={"path": snapshot, "split": "train"},
        factory="titaninfra.rl.gym:make_image_qa_environment",
        max_turns=1,
        max_context_tokens=rollout.max_prompt_tokens + rollout.max_response_tokens,
        timeout_seconds=None,
    ),
    rubric=FunctionRubricConfig(fn="titaninfra.rl.rubrics.geometry3k:geometry3k_reward"),
    evaluation=EvaluationConfig(
        dataset=dataset,
        dataset_kwargs={"path": snapshot, "split": "validation"},
        sample_count=300,
        before_training=True,
        interval=2,
        seed=0,
    ),
    weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
    schedule=SyncConfig(),
    stability=StabilityConfig(mode="strict_native", max_abs_logprob_diff=0.1, max_k3_kl=0.01),
)


def build_config() -> RLConfig:
    """Give the example planner a separate copy without reading images or weights."""
    return config.model_copy(deep=True)


if __name__ == "__main__":
    from titaninfra.rl import RLTrainer

    RLTrainer(config, hf_ckpt_path=hf).run()
