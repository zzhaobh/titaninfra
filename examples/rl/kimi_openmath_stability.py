"""Matched 32-update, 4x4 OpenMath stream experiments.

For longer production runs, override train.ckpt_interval=10 and train.keep_latest_k=2.
Preserve the recipe cadence for acceptance and matched comparisons.
"""

from examples.rl.kimi_openmath16 import make_kimi_openmath16_config
from titaninfra.config import AsyncConfig, DAPOConfig, GRPOConfig, RLConfig, TISConfig


def clip_higher_algorithm(grpo: GRPOConfig) -> DAPOConfig:
    """Keep the lower clip and all common training settings from the control."""
    return DAPOConfig(
        name="dapo", ratio_clip_low=grpo.clip_epsilon, ratio_clip_high=0.28,
        **grpo.model_dump(exclude={"name", "clip_epsilon"}),
    )


def make_kimi_openmath_grpo_baseline_config(*, dump_folder: str, ckpt_subdir: str) -> RLConfig:
    data = make_kimi_openmath16_config(
        dump_folder=dump_folder, ckpt_subdir=ckpt_subdir, expert_replay=True,
        fixed_batch=False, held_out_evaluation=True, evaluation_interval=8,
        lr=2e-6, num_prompts_per_step=4, max_concurrent_rollout_groups=4,
        max_prompt_tokens=1024, max_response_tokens=2048, max_model_len=4096,
    ).model_dump()
    data["algorithm"].update(
        group_size=4, normalize_advantage=True,
        tis=TISConfig(cap=2.0, replace_denominator=True, sequence_mask="geometric"),
    )
    data["algorithm"]["expert_replay"]["record_artifacts"] = True
    data["resources"]["max_concurrent_rollouts"] = 16
    data["train"].update(global_batch_size=16, steps=32, ckpt_interval=4, keep_latest_k=5)
    data["evaluation"]["seed"] = 0
    data["schedule"] = AsyncConfig(window_size=2, max_policy_age=1, stale_policy="correct")
    return RLConfig(**data)


def make_kimi_openmath_grpo_centered_config(*, dump_folder: str, ckpt_subdir: str) -> RLConfig:
    """Center rewards without dividing by the group standard deviation."""
    base = make_kimi_openmath_grpo_baseline_config(dump_folder=dump_folder, ckpt_subdir=ckpt_subdir)
    data = base.model_dump()
    data["algorithm"]["normalize_advantage"] = False
    return RLConfig(**data)


def make_kimi_openmath_dapo_clip_higher_config(*, dump_folder: str, ckpt_subdir: str) -> RLConfig:
    base = make_kimi_openmath_grpo_baseline_config(dump_folder=dump_folder, ckpt_subdir=ckpt_subdir)
    data = base.model_dump()
    data["algorithm"] = clip_higher_algorithm(base.algorithm)
    return RLConfig(**data)
