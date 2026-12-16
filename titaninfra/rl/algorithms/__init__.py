"""Group-relative and critic-free PPO algorithm primitives.

``advantages_for_groups`` is the single dispatch point for computing
advantages once per controller batch: GRPO, Dr. GRPO, GSPO and DAPO share a
per-group estimator, PPO computes one batch-level baseline over the whole
batch. The controller routes the actor-critic (``gae``) arm around this
entry entirely — token-level GAE targets are computed in the trainer
transaction — and the hard ``NotImplementedError`` guard here (and in
``batch_advantages``) stays as defense-in-depth so a ``gae``-armed config
reaching this entry can never silently degrade to ``batch_mean``.
Unknown algorithm config types fail loudly instead of
falling through to a default estimator.
"""

from __future__ import annotations

from collections.abc import Sequence

from titaninfra.rl.algorithms.grpo import group_advantages
from titaninfra.rl.algorithms.ppo import batch_advantages
from titaninfra.rl.config import DAPOConfig, DrGRPOConfig, GRPOConfig, GSPOConfig, PPOConfig
from titaninfra.rl.types import RolloutGroup

__all__ = ["advantages_for_groups"]


def advantages_for_groups(
    groups: Sequence[RolloutGroup], algorithm: GRPOConfig | PPOConfig | DAPOConfig | DrGRPOConfig | GSPOConfig
) -> tuple[tuple[float, ...] | None, ...]:
    """One advantage entry per group, in input order.

    For GRPO, Dr. GRPO, GSPO and DAPO, each group's rewards
    go through :func:`group_advantages` independently, and a group with a
    missing reward or zero group variance maps to ``None`` (fail-closed
    exclusion); an empty input yields an empty result, matching the
    controller's per-group loop. PPO computes one batch-level baseline over
    all groups via :func:`batch_advantages`, whose empty/non-finite/missing
    reward contract is loud. The controller never routes the actor-critic
    (``gae``) arm through this entry — its token-level GAE targets are
    computed in the trainer transaction — so the ``NotImplementedError``
    raised here for any non-``batch_mean`` estimator is defense-in-depth:
    the batch_mean baseline is never silently substituted for an unwired or
    misrouted estimator. Any other algorithm config type raises ``ValueError``.
    """
    if isinstance(algorithm, PPOConfig):
        if algorithm.advantage_estimator != "batch_mean":
            raise NotImplementedError(
                "advantage_estimator='gae' requires the actor-critic trainer "
                "wiring (value pre-pass and GAE targets, actor-critic R3 plan "
                "Task 3); the batch-advantage dispatch never substitutes the "
                "batch_mean baseline for an unwired estimator"
            )
        return batch_advantages(groups, algorithm)
    if isinstance(algorithm, (GRPOConfig, DAPOConfig, DrGRPOConfig, GSPOConfig)):
        advantages: list[tuple[float, ...] | None] = []
        for group in groups:
            rewards = _group_rewards(group)
            advantages.append(
                None if rewards is None else group_advantages(rewards, algorithm)
            )
        return tuple(advantages)
    raise ValueError(
        "advantages_for_groups requires a registered group or PPO algorithm, "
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
