"""Minimal math RL example environment (plan Task 6).

Single-turn rollout/reward functions for the slime-style function adapter,
plus the fixed-seed dataset construction used by the math recipe. The rollout
requests exactly one completion through ``GenerateContext`` and the reward
delegates to the canonical deterministic math rubric; the original sampled
``Completion`` (token ids and behavior logprobs) is never rebuilt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from titaninfra.config import ArithmeticDatasetConfig

if TYPE_CHECKING:
    from titaninfra.rl.types import Completion, RubricOutput

DEFAULT_SEED = 0


def build_dataset(seed: int = DEFAULT_SEED, num_samples: int = 16) -> ArithmeticDatasetConfig:
    """Fixed-seed arithmetic dataset config for the math recipe."""
    return ArithmeticDatasetConfig(seed=seed, num_samples=num_samples)


async def rollout(sample, ctx) -> Completion:
    """Single-turn rollout: one completion from the behavior policy via ``ctx``."""
    return await ctx.generate(sample.messages)


def reward(sample, completion) -> RubricOutput:
    """Exact numeric-answer reward scored on the original completion text."""
    from titaninfra.rl.rubrics.math import math_reward

    return math_reward(sample, completion)
