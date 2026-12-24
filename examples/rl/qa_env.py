"""Minimal extractive-QA RL example environment (plan Task 6).

Single-turn rollout/reward functions for the slime-style function adapter,
plus fixed-seed dataset construction over the pinned-revision SQuAD train
split. The rollout requests exactly one completion through
``GenerateContext`` and the reward delegates to the canonical deterministic
QA rubric (normalized exact match, max token F1 over all references); the
original sampled ``Completion`` is never rebuilt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from titaninfra.config import SQuADDatasetConfig

if TYPE_CHECKING:
    from titaninfra.rl.types import Completion, RubricOutput

DEFAULT_SEED = 0
# Short-context budget for the extractive-QA recipe; longer prompts are
# filtered out deterministically by the dataset config.
MAX_PROMPT_CHARS = 512


def build_dataset(seed: int = DEFAULT_SEED, max_samples: int = 16) -> SQuADDatasetConfig:
    """Fixed-seed, pinned-revision SQuAD ``train`` split config for the QA recipe."""
    return SQuADDatasetConfig(
        split="train",
        seed=seed,
        max_samples=max_samples,
        max_prompt_chars=MAX_PROMPT_CHARS,
    )


async def rollout(sample, ctx) -> Completion:
    """Single-turn rollout: one completion from the behavior policy via ``ctx``."""
    return await ctx.generate(sample.messages)


def reward(sample, completion) -> RubricOutput:
    """Normalized EM / max-token-F1 reward over all reference answers."""
    from titaninfra.rl.rubrics.qa import qa_reward

    return qa_reward(sample, completion)
