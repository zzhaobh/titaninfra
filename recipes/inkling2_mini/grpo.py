"""Single-controller Mini math GRPO. Keep the matched raw serving weights available."""

import os

import titaninfra.rl as rl
from titaninfra import ModelConfig, TrainConfig
from titaninfra.models.inkling2_loop.training import layer_lr_overrides
from titaninfra.monitoring.config import CheckpointSchedule, LoggingConfig, MetricsConfig, ResourceMonitorConfig
from titaninfra.rl.services.trainer import serving_preserve_parameter_globs

hf = "/models/mini-hf"
raw = "/models/mini-raw"
output = "/runs/mini-grpo"

# Use the smallest supported layout for CPU inspection. Monarch owns the live allocation.
gpus = 4
if __name__ == "__main__":
    import torch

    if "LOCAL_RANK" in os.environ or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Launch GRPO once per job with launch_multinode.sh --controller")
    gpus = torch.cuda.device_count()
    if gpus not in (4, 8):
        raise ValueError("Mini GRPO requires four or eight visible GPUs on one host")

model = ModelConfig(
    name="inkling2_loop/Mini",
    dtype="bf16",
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    ac_mode="full",
    compile=False,
    dp_shard=gpus,
    ep=gpus,
    ep_backend="standard",
)

algorithm = rl.GRPOConfig(
    num_prompts_per_step=gpus // 2,
    group_size=4,
    clip_epsilon=0.2,
    kl_coef=0.0,
    normalize_advantage=True,
    advantage_epsilon=1e-6,
    loss_reduction="token_mean",
    num_loss_chunks=8,
    # RLConfig derives the Mini routing geometry and prefix cache isolation.
    expert_replay=rl.ExpertReplayConfig(record_artifacts=False),
)

prompts = algorithm.num_prompts_per_step
logging = LoggingConfig(
    metrics=MetricsConfig(interval=1),
    checkpoint=CheckpointSchedule(interval=1, keep_latest_k=2),
)

train = TrainConfig(
    data_backend="torchtitan",
    steps=2,
    seq_len=8192,
    local_batch_size=1,
    global_batch_size=prompts * algorithm.group_size,
    freeze_params=["vision_tower", "vision_encoder", "projector"],
    optimizer_name="MuonAdamW",
    optimizer_state_dtype="fp32",
    lr=1e-6,
    beta1=0.9,
    beta2=0.95,
    eps=1e-8,
    weight_decay=0.1,
    muon_lr=1e-4,
    muon_momentum=0.95,
    muon_nesterov=True,
    muon_ns_steps=5,
    muon_weight_decay=0.0,
    muon_min_ndim_size=4096,
    muon_scale_factor=1.0,
    muon_ns_dtype="bf16",
    muon_gather_mode=False,
    muon_include_router=False,
    layer_lr_overrides=layer_lr_overrides(model.flavor, loop_lr_multiplier=0.5),
    max_grad_norm=1.0,
    warmup_steps=0,
    min_lr_ratio=0.1,
    lr_decay_type="cosine",
    logging=logging,
    dump_folder=output,
    ckpt_subdir=f"{output}/checkpoints",
)

rollout = rl.RolloutConfig(
    temperature=0.5,
    top_p=1,
    top_k=0,
    seed=0,
    effort=0.0,
    logprobs_mode="processed_logprobs",
    max_prompt_tokens=1024,
    max_response_tokens=4096,
)

environment = rl.FunctionEnvConfig(
    dataset="examples.rl.inkling2_mini_grpo:hard_math",
    dataset_mode="stream",
    rollout_fn="examples.rl.math_env:rollout",
    max_turns=1,
    timeout_seconds=None,
)

resources = rl.MonarchConfig(
    trainer_gpus=gpus,
    generator_gpus=gpus,
    device_ids=tuple(map(str, range(gpus))),
    colocate_generators=True,
    colocated_gpu_memory_utilization=0.45,
    startup_timeout_seconds=1800.0,
    rollout_workers=prompts,
    max_concurrent_rollout_groups=prompts,
    max_concurrent_rollouts=train.global_batch_size,
)

generator = rl.VLLMConfig(
    base_url="http://127.0.0.1:18091",
    max_model_len=train.seq_len,
    request_timeout_seconds=None,
    weight_request_timeout_seconds=resources.startup_timeout_seconds,
    policy_version=0,
    expected_weight_version="default",
    stop_token_ids=(200006,),
    enforce_eager=True,
    enable_sleep_mode=True,
    sleep_level=1,
    sleep_preserve_parameter_names=serving_preserve_parameter_globs(model.family),
)

config = rl.RLConfig(
    model=model,
    train=train,
    algorithm=algorithm,
    rollout=rollout,
    renderer=rl.RendererConfig(family=model.family),
    environment=environment,
    rubric=rl.FunctionRubricConfig(fn="titaninfra.rl.rubrics.math:boxed_math_reward"),
    max_num_documents=1,
    resources=resources,
    generator=generator,
    weights=rl.VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
    schedule=rl.SyncConfig(mode=rl.ScheduleMode.COLOCATED_SLEEP),
    stability=rl.StabilityConfig(mode="strict_native", max_abs_logprob_diff=0.1, max_k3_kl=0.01),
    diagnostics=rl.DiagnosticsConfig(
        record_rollouts=True,
        block_metrics=True,
        logprob_ulp=True,
        parity=rl.RolloutParityConfig(mode="native"),
        resources=ResourceMonitorConfig(enabled=True, training_memory=True, vllm_scrape=True),
    ),
)

if __name__ == "__main__":
    os.environ["TITANINFRA_INKLING2_RAW"] = raw
    result = rl.RLTrainer(config, hf_ckpt_path=hf).run()
    if result.steps == 0:
        raise RuntimeError("No optimizer update. Inspect length stops, reward spread and eligible actions.")
