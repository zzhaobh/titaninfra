"""Pure Python Clip-Higher reference for flat, aligned token inputs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from titaninfra.rl.algorithms.grpo import group_advantages as dapo_advantages

if TYPE_CHECKING:
    from titaninfra.config import DAPOConfig

__all__ = ["dapo_advantages", "dapo_objective"]


def dapo_objective(
    new_logprobs: Sequence[float],
    old_logprobs: Sequence[float],
    response_mask: Sequence[bool],
    advantages: Sequence[float],
    config: DAPOConfig,
    *,
    global_loss_token_count: int | None = None,
) -> tuple[float, int]:
    """Return token-mean loss and positive tokens in the newly unclipped band.

    For a standalone batch infer the count locally. Pass the full effective
    token count for a chunk contributing to a globally normalized loss.
    """
    low, high = config.ratio_clip_low, config.ratio_clip_high
    total = 0.0
    valid = activated = 0
    for new, old, mask, advantage in zip(
        new_logprobs, old_logprobs, response_mask, advantages, strict=True
    ):
        if not mask or not math.isfinite(old):
            continue
        ratio = math.exp(min(max(new - old, -10.0), 10.0))
        clipped = min(max(ratio, 1 - low), 1 + high)
        total -= min(ratio * advantage, clipped * advantage)
        valid += 1
        if advantage > 0 and 1 + low < ratio <= 1 + high:
            activated += 1
    count = valid if global_loss_token_count is None else global_loss_token_count
    return total / max(count, 1), activated
