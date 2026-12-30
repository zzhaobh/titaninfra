"""Mini text and screened Base image GRPO with native replay and full-matrix DistMuon."""

import math
import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.rl.services.fixed_actions import FixedActions

from examples.rl import math_env
from titaninfra.config import (
    CheckpointSchedule,
    ClusterConfig,
    ColocatedGPUConfig,
    CosineSchedulerConfig,
    DistMuonConfig,
    ExpertReplayConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    LoggingConfig,
    MessageEnvironmentConfig,
    MetricsConfig,
    ModelConfig,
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
output = "/runs/mini-grpo-dist-muon"

preview = ClusterConfig(nodes=1, gpus_per_node=8)
if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit(f"{sys.argv[0]} accepts no script arguments. Edit the Python recipe.")
    gpus = controller_gpu_count()
else:
    if preview.nodes != 1:
        raise ValueError("Mini GRPO needs a single host. Set preview.nodes=1.")
    gpus = preview.gpus_per_node
if gpus != 8:
    raise ValueError("Mini DistMuon GRPO requires eight GPUs on one host for the 1x8 EP8 layout.")

cluster = ClusterConfig(gpus_per_node=gpus) if __name__ == "__main__" else preview
loop = inkling2_loop_settings("Mini")  # Shared layers use half of each group's scheduled rate.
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
    freeze_params=["vision_encoder"],
    optimizer=DistMuonConfig(
        state_dtype="fp32",
        lr=1e-6,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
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
        dist_muon_compile_ns=False,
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
    max_concurrent_rollouts=prompts * algorithm.group_size,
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


def geometry3k_config(*, path: str, train_ids: list[str], output: str, resume_from: str | None = None) -> RLConfig:
    """Use the full ordered screen once. Each draw consumes four questions, including empty draws."""
    from pathlib import Path

    from titaninfra.config.task_pair import GEOMETRY_BASE_DATASET_PATH

    if not 4 <= len(train_ids) <= 80 or len(train_ids) % prompts:
        raise ValueError("Supply 4 to 80 screened training IDs in complete groups of four")
    root = Path(output).resolve()
    response = 3584
    prompt = train.seq_len - response
    environment = MessageEnvironmentConfig(
        dataset=GEOMETRY_BASE_DATASET_PATH,
        dataset_mode="stream",
        dataset_kwargs={"path": path, "split": "train", "train_ids": list(train_ids)},
        factory="titaninfra.rl.gym:make_image_qa_environment",
        max_turns=1,
        max_context_tokens=prompt,
        timeout_seconds=None,
    )
    return config.model_copy(
        update={
            "model": {"freeze_expert_bias": True},
            "train": {
                "steps": len(train_ids) // prompts,
                "seed": 42,
                "global_batch_size": prompts * algorithm.group_size,
                "dump_folder": str(root),
                "ckpt_subdir": str(root / "checkpoints"),
                "resume_from": resume_from,
                "logging": {
                    "checkpoint": CheckpointSchedule(interval=10, save_first=False, keep_latest_k=2),
                    "rl": {"parity": RolloutParityConfig(mode="report")},
                },
            },
            "algorithm": {
                "normalize_advantage": False,
                "num_loss_chunks": 32,
                "expert_replay": {"record_artifacts": True},
            },
            "environment": environment,
            "rubric": FunctionRubricConfig(fn="titaninfra.rl.rubrics.geometry3k:geometry3k_reward"),
            "renderer": RendererConfig(family="inkling2_loop"),
            "rollout": {"seed": 42, "effort": None, "max_prompt_tokens": prompt, "max_response_tokens": response},
            "generator": {
                "seed": 42,
                "max_tokens": response,
                "image_inputs": True,
                "stop_token_ids": (199999,),
                "inkling2_r3_cache_isolation": True,
            },
            "schedule": SyncConfig(max_consecutive_empty_steps=21),
            "weights": {"verification_mode": "full", "match_inkling2_hf_export_dtypes": True},
        }
    )


def run_geometry3k(
    recipe: RLConfig,
    *,
    hf: str,
    receipt_sha256: str,
    raw_config: str,
    directory: str,
    fixed_actions: "FixedActions | None" = None,
):
    """Bind the verified floating B export and let RLTrainer own the entire update lifecycle."""
    from pathlib import Path

    from titaninfra.config.task_pair import GEOMETRY_BASE_DATASET_PATH
    from titaninfra.rl import RLTrainer
    from titaninfra.rl.weights.inkling_base import activate

    if not recipe.generator.image_inputs or recipe.environment.dataset != GEOMETRY_BASE_DATASET_PATH:
        raise ValueError("Expected the Mini Base image recipe")
    if fixed_actions is not None and (
        recipe.train.steps != 1
        or recipe.train.resume_from is not None
        or fixed_actions.receipt_sha256 != receipt_sha256
    ):
        raise ValueError("Fixed actions require one fresh draw from the same verified B export")
    preflight(rl=recipe, cluster=cluster).require_valid()
    with activate(
        hf, receipt_sha256=receipt_sha256, raw_config=raw_config, directory=Path(directory), fixed_actions=fixed_actions
    ):
        return RLTrainer(recipe, hf_ckpt_path=hf).run()


if __name__ == "__main__":
    preflight(rl=config, cluster=cluster).require_valid()
    from titaninfra.rl import RLTrainer

    os.environ["TITANINFRA_INKLING2_RAW"] = raw
    result = RLTrainer(config, hf_ckpt_path=hf).run()
    if result.steps == 0:
        raise RuntimeError("No optimizer update. Inspect length stops, reward spread and eligible actions.")
