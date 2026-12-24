"""Single-controller Mini math GRPO. Keep the matched raw serving weights available."""

import math
import os
import sys

from examples.rl import math_env
from titaninfra.config import (
    CheckpointSchedule,
    ClusterConfig,
    ColocatedGPUConfig,
    CosineSchedulerConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    LoggingConfig,
    MetricsConfig,
    ModelConfig,
    MuonAdamWConfig,
    PeriodicDiagnosticsConfig,
    RendererConfig,
    ResourceMonitorConfig,
    RLConfig,
    RLDiagnosticsConfig,
    RLGeneratorConfig,
    RolloutConfig,
    RolloutParityConfig,
    StabilityConfig,
    SyncConfig,
    TrainConfig,
    VLLMWeightConfig,
    inkling2_loop_settings,
    preflight,
)
from titaninfra.planning.allocation import controller_gpu_count
from titaninfra.rl.rubrics.math import boxed_math_reward

hf = "/models/mini-hf"
raw = "/models/mini-raw"
output = "/runs/mini-grpo"

preview = ClusterConfig(nodes=1, gpus_per_node=4)
if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit(f"{sys.argv[0]} accepts no script arguments. Edit the Python recipe.")
    gpus = controller_gpu_count()
else:
    if preview.nodes != 1:
        raise ValueError("Mini GRPO needs a single host. Set preview.nodes=1.")
    gpus = preview.gpus_per_node
if gpus < 2 or gpus % 2:
    raise ValueError(
        "This Mini GRPO recipe needs an even number of visible GPUs (at least 2) "
        "to draw one four-response prompt group per two trainer ranks."
    )

cluster = ClusterConfig(gpus_per_node=gpus) if __name__ == "__main__" else preview
loop = inkling2_loop_settings("Mini", loop_lr_multiplier=0.5)
model = ModelConfig(
    name="inkling2_loop/Mini",
    dtype="bf16",
    param_dtype="fp32",
    attn_backend="flex",
    attn_mask_type="block_causal",
    ac_mode="full",
    compile=False,
    dp_shard=gpus,
    ep=math.gcd(gpus, loop.num_experts),
    ep_backend="standard",
)

algorithm = GRPOConfig(
    num_prompts_per_step=gpus // 2,
    group_size=4,
    clip_epsilon=0.2,
    kl_coef=0.0,
    normalize_advantage=True,
    advantage_epsilon=1e-6,
    loss_reduction="token_mean",
    num_loss_chunks=8,
    # RLConfig derives the Mini routing geometry and prefix cache isolation.
    expert_replay=ExpertReplayConfig(record_artifacts=False),
)

prompts = algorithm.num_prompts_per_step
logging = LoggingConfig(
    # Add enabled=False to skip optional monitoring and keep the checkpoint schedule.
    metrics=MetricsConfig(interval=1),
    diagnostics=PeriodicDiagnosticsConfig(
        resources=ResourceMonitorConfig(enabled=True, training_memory=True, vllm_scrape=True),
    ),
    rl=RLDiagnosticsConfig(
        record_rollouts=True,
        block_metrics=True,
        logprob_ulp=True,
        parity=RolloutParityConfig(mode="native"),
    ),
    checkpoint=CheckpointSchedule(interval=1, keep_latest_k=2),
)

train = TrainConfig(
    steps=2,
    seq_len=8192,
    local_batch_size=1,
    global_batch_size=prompts * algorithm.group_size,
    freeze_params=["vision_tower", "vision_encoder", "projector"],
    optimizer=MuonAdamWConfig(
        state_dtype="fp32",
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
        layer_lr_overrides=loop.layer_lr_overrides,
    ),
    max_grad_norm=1.0,
    scheduler=CosineSchedulerConfig(
        warmup_steps=0,
        min_lr_ratio=0.1,
    ),
    logging=logging,
    dump_folder=output,
    ckpt_subdir=f"{output}/checkpoints",
)

rollout = RolloutConfig(
    temperature=0.5,
    top_p=1,
    top_k=0,
    seed=0,
    effort=0.0,
    logprobs_mode="processed_logprobs",
    max_prompt_tokens=1024,
    max_response_tokens=4096,
)

environment = FunctionEnvConfig(
    dataset="examples.rl.inkling2_mini_grpo:hard_math",
    dataset_mode="stream",
    rollout_fn=math_env.rollout,
    max_turns=1,
    timeout_seconds=None,
)

resources = ColocatedGPUConfig(
    gpus=gpus,
    device_ids=tuple(map(str, range(gpus))),
    shared_gpu_memory_utilization=0.45,
    sleep_level=1,
    sleep_preserve_parameter_names=["visual.*"],
    startup_timeout_seconds=1800.0,
    rollout_workers=prompts,
    max_concurrent_rollout_groups=prompts,
    max_concurrent_rollouts=train.global_batch_size,
)

generator = RLGeneratorConfig(
    base_url="http://127.0.0.1:18091",
    max_model_len=train.seq_len,
    request_timeout_seconds=None,
    weight_request_timeout_seconds=resources.startup_timeout_seconds,
    policy_version=0,
    expected_weight_version="default",
    stop_token_ids=(200006,),
    enforce_eager=True,
)

config = RLConfig(
    model=model,
    train=train,
    algorithm=algorithm,
    rollout=rollout,
    renderer=RendererConfig(family=model.family),
    environment=environment,
    rubric=FunctionRubricConfig(fn=boxed_math_reward),
    max_num_documents=1,
    resources=resources,
    generator=generator,
    weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
    schedule=SyncConfig(),
    stability=StabilityConfig(mode="strict_native", max_abs_logprob_diff=0.1, max_k3_kl=0.01),
)

required_prompts = config.train.steps * config.algorithm.num_prompts_per_step
if config.environment.dataset == "examples.rl.inkling2_mini_grpo:hard_math" and required_prompts > 8:
    raise ValueError(
        f"hard_math contains 8 distinct prompts, but this run requires {required_prompts}. "
        "Choose a larger environment.dataset or reduce train.steps."
    )

if __name__ == "__main__":
    preflight(rl=config, cluster=cluster).require_valid()
    from titaninfra.rl import RLTrainer

    os.environ["TITANINFRA_INKLING2_RAW"] = raw
    result = RLTrainer(config, hf_ckpt_path=hf).run()
    if result.steps == 0:
        raise RuntimeError("No optimizer update. Inspect length stops, reward spread and eligible actions.")
