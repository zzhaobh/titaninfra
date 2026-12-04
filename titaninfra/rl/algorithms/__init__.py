"""GRPO and critic-free PPO algorithm primitives.

``advantages_for_groups`` is the single dispatch point for computing
advantages once per controller batch: GRPO keeps its existing per-group
estimator unchanged, PPO computes one batch-level baseline over the whole
batch. Unknown algorithm config types fail loudly instead of falling through
to a default estimator.
"""

from __future__ import annotations

from collections.abc import Sequence

from titaninfra.rl.algorithms.grpo import group_advantages
from titaninfra.rl.algorithms.ppo import batch_advantages
from titaninfra.rl.config import GRPOConfig, PPOConfig
from titaninfra.rl.types import RolloutGroup

__all__ = ["advantages_for_groups"]


def advantages_for_groups(
    groups: Sequence[RolloutGroup], algorithm: GRPOConfig | PPOConfig
) -> tuple[tuple[float, ...] | None, ...]:
    """One advantage entry per group, in input order.

    GRPO keeps the existing per-group semantics exactly: each group's rewards
    go through :func:`group_advantages` independently, and a group with a
    missing reward or zero group variance maps to ``None`` (fail-closed
    exclusion); an empty input yields an empty result, matching the
    controller's per-group loop. PPO computes one batch-level baseline over
    all groups via :func:`batch_advantages`, whose empty/non-finite/missing
    reward contract is loud. Any other algorithm config type raises
    ``ValueError``.
    """
    if isinstance(algorithm, PPOConfig):
        return batch_advantages(groups, algorithm)
    if isinstance(algorithm, GRPOConfig):
        advantages: list[tuple[float, ...] | None] = []
        for group in groups:
            rewards = _group_rewards(group)
            advantages.append(
                None if rewards is None else group_advantages(rewards, algorithm)
            )
        return tuple(advantages)
    raise ValueError(
        "advantages_for_groups requires a GRPOConfig or PPOConfig algorithm, "
        f"got {type(algorithm).__name__}"
    )


def _group_rewards(group: RolloutGroup) -> tuple[float, ...] | None:
    """Per-rollout rewards in sibling order, or None when any is missing."""
    rewards: list[float] = []
    for rollout in group.rollouts:
        if rollout.reward is None:
            return None
        rewards.append(rollout.reward.reward)
    return tuple(rewards)
