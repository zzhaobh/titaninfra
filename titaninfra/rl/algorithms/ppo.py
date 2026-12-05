"""Critic-free PPO advantages: one batch-level baseline for the whole batch.

The typed config lives in :mod:`titaninfra.rl.config` and is re-exported here
as the canonical import path for algorithm code. The math in this module is
pure Python (no torch/backend imports) so domain semantics can be hand-checked
exactly.

``batch_mean`` flattens every group reward in input order and computes one
population mean and standard deviation over the whole pre-DP train batch. It
is not GRPO's per-group estimator and not RLOO's leave-one-out baseline, and
there is no value model, GAE, value loss or KL term.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from titaninfra.rl.config import PPOConfig
from titaninfra.rl.types import RolloutGroup

__all__ = ["PPOConfig", "batch_advantages"]


def batch_advantages(
    groups: Sequence[RolloutGroup], config: PPOConfig
) -> tuple[tuple[float, ...] | None, ...]:
    """Compute batch-level advantages for every group, in input order.

    Rewards are flattened across groups in input order; one population mean
    and one population standard deviation (ddof=0) are computed over the whole
    batch. With ``normalize_advantage`` the centered rewards are divided by
    ``max(std, advantage_epsilon)``; otherwise the centered rewards are
    returned directly. One tuple per group is returned, holding one advantage
    per rollout in original sibling order. A global zero variance carries no
    learning signal, so every group maps to ``None`` — the existing
    empty-step exclusion path. Zero variance is decided by exact reward
    equality (``min == max``) before any arithmetic: for non-binary-exact
    rewards the rounded mean leaves a ~1e-17 residual std that must not
    bypass the exclusion.

    The contract is loud where GRPO's per-group estimator is silent: an empty
    batch, a non-group entry, a rollout without a reward and any non-finite
    reward all raise ``ValueError`` instead of silently excluding data (a
    skipped reward would misalign the per-rollout advantage tuples). A
    non-``batch_mean`` estimator (the config-admitted ``gae`` arm) raises
    ``NotImplementedError`` before any validation: GAE execution requires the
    actor-critic trainer wiring, and this entry never silently recomputes it
    as ``batch_mean``.
    """
    if config.advantage_estimator != "batch_mean":
        raise NotImplementedError(
            "batch_advantages implements only the 'batch_mean' estimator; "
            f"advantage_estimator={config.advantage_estimator!r} requires the "
            "actor-critic trainer wiring (value pre-pass and GAE targets) and "
            "is never silently recomputed as batch_mean"
        )
    if not groups:
        raise ValueError("batch_advantages requires at least one group")
    per_group_rewards: list[tuple[float, ...]] = []
    for group in groups:
        if not isinstance(group, RolloutGroup):
            raise ValueError(
                "batch_advantages expects RolloutGroup records, got "
                f"{type(group).__name__}"
            )
        rewards: list[float] = []
        for index, rollout in enumerate(group.rollouts):
            if rollout.reward is None:
                raise ValueError(
                    "batch_advantages requires one reward per rollout; "
                    f"group {group.group_id!r} rollout {index} has none"
                )
            reward = rollout.reward.reward
            if not math.isfinite(reward):
                raise ValueError(
                    f"rewards must be finite, got {reward!r} "
                    f"in group {group.group_id!r}"
                )
            rewards.append(reward)
        per_group_rewards.append(tuple(rewards))
    flattened = [reward for rewards in per_group_rewards for reward in rewards]
    if min(flattened) == max(flattened):
        # Exactly-equal rewards carry no learning signal. Short-circuit before
        # the mean/std computation: for non-binary-exact values (0.1, 0.2,
        # 0.7, ...) fsum rounding leaves a ~1e-17 residual std, so a
        # ``std == 0.0`` check alone would admit the batch with ~1e-11 noise
        # advantages instead of taking the empty-step exclusion.
        return (None,) * len(per_group_rewards)
    mean = math.fsum(flattened) / len(flattened)
    variance = math.fsum((reward - mean) ** 2 for reward in flattened) / len(flattened)
    std = math.sqrt(variance)
    if std == 0.0:
        return (None,) * len(per_group_rewards)
    if config.normalize_advantage:
        scale = max(std, config.advantage_epsilon)
        return tuple(
            tuple((reward - mean) / scale for reward in rewards)
            for rewards in per_group_rewards
        )
    return tuple(
        tuple(reward - mean for reward in rewards) for rewards in per_group_rewards
    )
