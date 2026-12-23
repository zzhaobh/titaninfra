"""Synchronous OpenMath Dr. GRPO with a fixed response-token budget."""

from examples.rl.kimi_openmath16 import make_kimi_openmath16_config
from titaninfra.rl import DrGRPOConfig, RLConfig
from titaninfra.rl.expert_replay import ExpertReplayConfig


def make_kimi_dr_grpo_config(*, dump_folder: str, ckpt_subdir: str) -> RLConfig:
    base = make_kimi_openmath16_config(
        dump_folder=dump_folder, ckpt_subdir=ckpt_subdir, expert_replay=False,
    )
    data = base.model_dump()
    data["algorithm"] = DrGRPOConfig(
        # Route replay has not been validated for the Dr. GRPO objective.
        expert_replay=ExpertReplayConfig(enabled=False),
        group_size=base.algorithm.group_size,
        num_prompts_per_step=base.algorithm.num_prompts_per_step,
        clip_epsilon=base.algorithm.clip_epsilon,
        num_loss_chunks=base.algorithm.num_loss_chunks,
        token_normalizer=base.rollout.max_response_tokens,
    )
    return RLConfig(**data)


def build_config() -> RLConfig:
    return make_kimi_dr_grpo_config(
        dump_folder="/outputs/dr-grpo", ckpt_subdir="/outputs/dr-grpo-checkpoints",
    )
