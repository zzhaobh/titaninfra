"""GRPO algorithm: group advantages and the PPO-clipped surrogate loss.

The typed config lives in :mod:`titaninfra.rl.config` and is re-exported here
as the canonical import path for algorithm code. The math in this module is
pure Python (no torch/backend imports) so domain semantics can be hand-checked
exactly; a torch tensor adapter reproducing the same math lands in a later
task.

The objective has no KL term: a nonzero ``kl_coef`` raises
``NotImplementedError`` rather than being silently ignored.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from titaninfra.rl.config import (
    CISPOConfig,
    DAPOConfig,
    DPPOConfig,
    DrGRPOConfig,
    GRPOConfig,
    GSPOConfig,
    IcePopConfig,
)

__all__ = ["GRPOConfig", "GRPOGroupScore", "group_advantages", "grpo_objective", "score_grpo_group"]


@dataclass(frozen=True, slots=True)
class GRPOGroupScore:
    """Original and training scores in the same compact, eligible sibling order."""

    raw_rewards: tuple[float, ...]
    lengths: tuple[int, ...]
    penalties: tuple[float, ...]
    training_rewards: tuple[float, ...]
    advantages: tuple[float, ...] | None
    length_only: bool


def score_grpo_group(
    raw_rewards: Sequence[float], response_lengths: Sequence[int], config: GRPOConfig
) -> GRPOGroupScore:
    """Score one prompt after exclusions, before assignment to trainer ranks.

    Count every sampled token across turns, including reasoning and sampled
    terminators. Neither prompt tokens nor external observations count.
    """
    raw = tuple(raw_rewards)
    lengths = tuple(response_lengths)
    if len(lengths) != len(raw) or any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("expected one nonnegative integer response length per reward")

    policy = config.length_penalty
    if policy is None:
        return GRPOGroupScore(raw, lengths, (0.0,) * len(raw), raw, group_advantages(raw, config), False)
    if any(type(r) not in (int, float) or r not in (0, 1) for r in raw):
        raise ValueError("GRPO length_penalty requires binary rewards of 0 or 1")
    correct = [n for r, n in zip(raw, lengths, strict=True) if r == 1]
    baseline = max(policy.free_tokens, min(correct, default=0))
    penalties = tuple(
        policy.max_penalty * (min(n - baseline, policy.ramp_tokens) / policy.ramp_tokens)
        if r == 1 and n - baseline >= policy.min_delta_tokens else 0.0
        for r, n in zip(raw, lengths, strict=True)
    )
    training = tuple(r - p for r, p in zip(raw, penalties, strict=True))
    # Unit variance on a flat correctness group would turn a tiny preference
    # into a full-scale correctness signal, cancelling the penalty bound.
    all_correct = bool(raw) and len(correct) == len(raw)
    estimator = config.model_copy(update={"normalize_advantage": False}) if all_correct else config
    advantages = group_advantages(training, estimator)
    return GRPOGroupScore(raw, lengths, penalties, training, advantages, all_correct and advantages is not None)


def group_advantages(
    rewards: Sequence[float],
    config: GRPOConfig | DAPOConfig | DrGRPOConfig | GSPOConfig | CISPOConfig | IcePopConfig | DPPOConfig,
) -> tuple[float, ...] | None:
    """Normalize rewards within one rollout group.

    Returns ``None`` when the group carries no trainable signal: an empty
    group, any non-finite reward, or zero group standard deviation (ddof=0).
    Otherwise centers rewards on the group mean and, when
    ``normalize_advantage`` is set, divides by ``max(std,
    advantage_epsilon)``; with normalization off, the centered values are
    returned as-is.
    """
    values = tuple(float(reward) for reward in rewards)
    if not values or any(not math.isfinite(reward) for reward in values):
        return None
    # Equal non-binary rewards can leave a rounding residual after division.
    if min(values) == max(values):
        return None
    mean = math.fsum(values) / len(values)
    variance = math.fsum((reward - mean) ** 2 for reward in values) / len(values)
    std = math.sqrt(variance)
    if std == 0.0:
        return None
    if not config.normalize_advantage:
        return tuple(reward - mean for reward in values)
    scale = max(std, config.advantage_epsilon)
    return tuple((reward - mean) / scale for reward in values)


def grpo_objective(
    new_logprobs: Sequence[Sequence[float]],
    old_logprobs: Sequence[Sequence[float]],
    response_mask: Sequence[Sequence[float]],
    advantages: Sequence[float],
    config: GRPOConfig,
) -> float:
    """PPO-clipped GRPO surrogate over per-token log-ratios, negated as loss.

    Per token the surrogate is ``min(ratio * A, clip(ratio, 1 - eps, 1 + eps)
    * A)`` with ``ratio = exp(new_logprob - old_logprob)``. Numerator and
    denominator are masked together over effective tokens, and each sequence
    must contain at least one effective token. ``loss_reduction`` selects the
    reduction: ``sequence_mean`` averages within each sequence and then over
    sequences; ``token_mean`` pools all effective tokens globally
    (numerator / denominator). Length mismatches, an empty batch, sequences
    with no effective tokens, and unknown reduction modes raise
    ``ValueError``.
    """
    if config.kl_coef != 0:
        raise NotImplementedError(
            "grpo_objective has no KL term; nonzero "
            f"kl_coef ({config.kl_coef}) is not supported in the pure domain module"
        )
    reduction = config.loss_reduction
    if reduction not in ("sequence_mean", "token_mean"):
        raise ValueError(
            "loss_reduction must be 'sequence_mean' or 'token_mean', "
            f"got {reduction!r}"
        )
    num_sequences = len(new_logprobs)
    if (
        len(old_logprobs) != num_sequences
        or len(response_mask) != num_sequences
        or len(advantages) != num_sequences
    ):
        raise ValueError(
            "new_logprobs, old_logprobs, response_mask and advantages must "
            "contain one entry per sequence"
        )
    if num_sequences == 0:
        raise ValueError("grpo_objective requires at least one sequence")

    lower = 1.0 - config.clip_epsilon
    upper = 1.0 + config.clip_epsilon
    if reduction == "token_mean":
        total_numerator = 0.0
        total_denominator = 0
        for index in range(num_sequences):
            numerator, denominator = _masked_surrogate_sum(
                new_logprobs[index], old_logprobs[index], response_mask[index],
                advantages[index], lower, upper, index,
            )
            total_numerator += numerator
            total_denominator += denominator
        if total_denominator == 0:
            raise ValueError("batch has no effective tokens")
        return -(total_numerator / total_denominator)

    sequence_means: list[float] = []
    for index in range(num_sequences):
        numerator, denominator = _masked_surrogate_sum(
            new_logprobs[index], old_logprobs[index], response_mask[index],
            advantages[index], lower, upper, index,
        )
        sequence_means.append(numerator / denominator)
    return -math.fsum(sequence_means) / len(sequence_means)


def _masked_surrogate_sum(
    new_seq: Sequence[float],
    old_seq: Sequence[float],
    mask_seq: Sequence[float],
    advantage: float,
    lower: float,
    upper: float,
    index: int,
) -> tuple[float, int]:
    """Masked surrogate numerator and effective-token count for one sequence."""
    if len(new_seq) != len(old_seq) or len(new_seq) != len(mask_seq):
        raise ValueError(
            f"sequence {index}: new_logprobs, old_logprobs and "
            "response_mask must have equal lengths"
        )
    advantage = float(advantage)
    numerator = 0.0
    denominator = 0
    for new_logprob, old_logprob, flag in zip(new_seq, old_seq, mask_seq, strict=True):
        if not flag:
            continue
        ratio = math.exp(new_logprob - old_logprob)
        clipped = min(max(ratio, lower), upper)
        numerator += min(ratio * advantage, clipped * advantage)
        denominator += 1
    if denominator == 0:
        raise ValueError(f"sequence {index} has no effective tokens")
    return numerator, denominator
