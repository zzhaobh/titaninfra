"""Pure composed rubric builders: weighted per-sibling terms and one group term.

The builders are deterministic and side-effect free. They wrap resolved
trusted functions, coerce every result through the existing
``_coerce_reward`` contract and attach composite evidence
(``composite/1``): raw per-term rewards, normalized weights and, when all
present values agree, the propagated ``source_dataset``. Term and group
exceptions, non-finite rewards and wrong return types propagate unchanged —
a rubric bug is never silently scored. The rollout service is wired to these
builders separately; nothing here performs I/O, retries or judge calls.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from titaninfra.rl.environments.function import RewardFn, _coerce_reward
from titaninfra.rl.types import Rollout, RolloutStatus, RubricOutput

__all__ = [
    "COMPOSITE_VERIFIER_VERSION",
    "ComposedRewardFn",
    "GroupRewardCallable",
    "GroupRewardFn",
    "ResolvedGroupTerm",
    "ResolvedRewardTerm",
    "is_group_candidate",
    "is_scoreable",
]

COMPOSITE_VERIFIER_VERSION = "composite/1"

# The post-group scoring seam: one call over the ordered sibling rollouts of
# a sample returns one ordered output per rollout — a merged ``RubricOutput``
# exactly for the scoreable siblings and ``None`` for the rest.
GroupRewardCallable = Callable[[Any, Sequence[Rollout]], Sequence[RubricOutput | None]]


def _validate_term_record(path: str, weight: float) -> None:
    if not isinstance(path, str) or not path:
        raise ValueError(f"term path must be a nonempty string, got {path!r}")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError(f"term weight must be a number, got {weight!r}")
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError(f"term weight must be a finite positive number, got {weight!r}")


@dataclass(frozen=True, slots=True)
class ResolvedRewardTerm:
    """A trusted per-sibling reward function with its explicit positive weight."""

    path: str
    fn: RewardFn
    weight: float

    def __post_init__(self) -> None:
        _validate_term_record(self.path, self.weight)


@dataclass(frozen=True, slots=True)
class ResolvedGroupTerm:
    """A trusted group reward function with its explicit positive weight.

    The function maps ``(sample, rollouts)`` to one ordered output per
    rollout: a finite reward exactly for the scoreable siblings — scoreable
    means ``status.is_trainable and bool(turns)`` — and ``None`` for the
    rest.
    """

    path: str
    fn: Callable[[Any, Sequence[Rollout]], Sequence[float | RubricOutput | None]]
    weight: float

    def __post_init__(self) -> None:
        _validate_term_record(self.path, self.weight)


def _term_evidence(path, output):
    return {"reward": output.reward, "breakdown": dict(output.breakdown or {})}


def _combined_breakdown(terms, weights, source_dataset=None):
    breakdown = {
        "verifier_version": COMPOSITE_VERIFIER_VERSION,
        "normalize": "weight_sum",
        "terms": terms,
        "weights": weights,
    }
    if source_dataset is not None:
        breakdown["source_dataset"] = source_dataset
    return breakdown


def _merged_source_dataset(*breakdowns: Mapping[str, Any] | None) -> Any:
    """Return the single agreed ``source_dataset``, ``None`` when absent everywhere.

    Every present value must agree; conflicting values are a wiring error and
    fail loudly instead of picking one silently.
    """
    values: dict[Any, None] = {}
    for breakdown in breakdowns:
        if not breakdown:
            continue
        value = breakdown.get("source_dataset")
        if value is not None:
            values.setdefault(value)
    if not values:
        return None
    if len(values) > 1:
        raise ValueError(
            "conflicting source_dataset values across composite rubric "
            f"evidence: {sorted(str(value) for value in values)}"
        )
    return next(iter(values))


def is_scoreable(rollout: Rollout) -> bool:
    """Whether a sibling can carry a reward: trainable status and at least one turn.

    This is the single source of the scoreable predicate; the rollout
    service's group gate, :class:`GroupRewardFn` and the word-rank group
    verifier all reuse it.
    """
    return rollout.status.is_trainable and bool(rollout.turns)


def is_group_candidate(rollout: Rollout) -> bool:
    """Whether a sibling belongs in group ranking and GRPO estimation.

    Task-defined failures with a completed response remain candidates because
    their status is trainable and they retain turns. Budget-cut trajectories,
    infrastructure failures, detector-owned repetition rewards and prompt
    rejections do not participate in group-relative ranking.
    """
    return is_scoreable(rollout) and not rollout.is_truncated and rollout.status is not RolloutStatus.REPETITION


def _require_composite_evidence(rollout: Rollout) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Return the sibling reward's ``(terms, weights)`` composite evidence or raise.

    A mixed merge anchors alpha on the sibling's existing per-sibling
    composite reward, so that reward must carry auditable composite evidence:
    the composite verifier version, ``terms``/``weights`` mappings with
    matching keys, finite positive weight entries and weights summing to 1.
    A hand-wired plain reward fails loudly instead of producing empty term
    evidence or joint weights summing below 1.
    """
    reward = rollout.reward
    if reward is None:
        raise ValueError(
            f"trainable rollout {rollout.sample_id!r} has per-sibling "
            "terms but no existing reward to merge"
        )
    breakdown = reward.breakdown
    version = breakdown.get("verifier_version") if isinstance(breakdown, Mapping) else None
    if version != COMPOSITE_VERIFIER_VERSION:
        raise ValueError(
            f"rollout {rollout.sample_id!r} sibling reward is not composite "
            f"evidence (verifier_version={version!r}); per-sibling terms require "
            "a ComposedRewardFn-produced reward"
        )
    terms = breakdown.get("terms")
    weights = breakdown.get("weights")
    if (
        not isinstance(terms, Mapping)
        or not isinstance(weights, Mapping)
        or not weights
        or set(weights) != set(terms)
    ):
        raise ValueError(
            f"rollout {rollout.sample_id!r} composite sibling reward terms/weights "
            "must be non-empty mappings with matching keys"
        )
    total = 0.0
    for path, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(
                f"rollout {rollout.sample_id!r} composite sibling reward weights "
                f"must be finite positive numbers, got {path}={weight!r}"
            )
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(
                f"rollout {rollout.sample_id!r} composite sibling reward weights "
                f"must be finite positive numbers, got {path}={weight!r}"
            )
        total += weight
    if not math.isclose(total, 1.0):
        raise ValueError(
            f"rollout {rollout.sample_id!r} composite sibling reward weights "
            f"must sum to 1, got {total!r}"
        )
    return terms, weights


class ComposedRewardFn:
    """Per-sibling composite reward: weighted sum of resolved terms.

    Duplicate term paths are rejected at construction and the weight sum is
    computed once. Every term result is coerced through ``_coerce_reward``;
    the returned breakdown keeps each term's raw reward and breakdown plus
    the normalized weights actually applied.
    """

    def __init__(self, terms: Sequence[ResolvedRewardTerm]) -> None:
        resolved = tuple(terms)
        if not resolved:
            raise ValueError("ComposedRewardFn requires at least one term")
        paths = [term.path for term in resolved]
        duplicates = sorted({path for path in paths if paths.count(path) > 1})
        if duplicates:
            raise ValueError(f"composite rubric term paths must be unique, got duplicates: {duplicates}")
        self._terms = resolved
        self._weight_sum = sum((term.weight for term in resolved), 0.0)

    def __call__(self, sample: Any, completion: Any) -> RubricOutput:
        terms_evidence: dict[str, Any] = {}
        weights: dict[str, float] = {}
        breakdowns: list[Mapping[str, Any] | None] = []
        reward = 0.0
        for term in self._terms:
            output = _coerce_reward(term.fn(sample, completion))
            normalized = term.weight / self._weight_sum
            reward += normalized * output.reward
            terms_evidence[term.path] = _term_evidence(term.path, output)
            weights[term.path] = normalized
            breakdowns.append(output.breakdown)
        return RubricOutput(
            reward=reward,
            breakdown=_combined_breakdown(terms_evidence, weights, _merged_source_dataset(*breakdowns)),
        )


class GroupRewardFn:
    """Group-level composite reward over one prompt's sibling rollouts.

    The resolved group function returns one ordered raw output per rollout —
    an ordered ``Sequence`` such as list/tuple (unordered containers like
    sets, and ``str`` / ``bytes`` / mappings, are rejected): a finite reward
    exactly for the scoreable siblings — trainable status *and* at least one
    turn — and ``None`` for the rest; the bidirectional contract is validated
    before any merging. With per-sibling terms the
    final reward is ``alpha * sibling_reward + beta * group_reward`` where
    ``alpha = term_weight_sum / (term_weight_sum + group.weight)`` and
    ``beta = group.weight / (term_weight_sum + group.weight)``; the sibling's
    existing reward must then carry auditable ``ComposedRewardFn`` composite
    evidence and is never recomputed here. With only a group term the group
    reward is returned directly and no existing sibling reward is required.
    A group path colliding with a per-sibling term path in the merged
    evidence is a wiring error and fails loudly instead of silently
    overwriting the term weight and leaving the joint weights below 1.
    """

    def __init__(self, *, group: ResolvedGroupTerm, term_weight_sum: float) -> None:
        if isinstance(term_weight_sum, bool) or not isinstance(term_weight_sum, (int, float)):
            raise ValueError(f"term_weight_sum must be a number, got {term_weight_sum!r}")
        if not math.isfinite(term_weight_sum) or term_weight_sum < 0:
            raise ValueError(f"term_weight_sum must be finite and nonnegative, got {term_weight_sum!r}")
        self._group = group
        self._term_weight_sum = float(term_weight_sum)
        total = self._term_weight_sum + group.weight
        self._alpha = self._term_weight_sum / total
        self._beta = group.weight / total

    def __call__(self, sample: Any, rollouts: Sequence[Rollout]) -> tuple[RubricOutput | None, ...]:
        rollouts = tuple(rollouts)
        raw_outputs = self._group.fn(sample, rollouts)
        if isinstance(raw_outputs, (str, bytes)) or not isinstance(raw_outputs, Sequence):
            raise TypeError(
                f"group term {self._group.path} must return an ordered sequence "
                f"of per-rollout outputs, got {type(raw_outputs).__name__}"
            )
        outputs = tuple(raw_outputs)
        if len(outputs) != len(rollouts):
            raise ValueError(
                f"group term {self._group.path} returned {len(outputs)} outputs "
                f"for {len(rollouts)} rollouts; the ordered output length must match"
            )
        results: list[RubricOutput | None] = []
        for index, (rollout, raw) in enumerate(zip(rollouts, outputs, strict=True)):
            if not is_scoreable(rollout):
                if raw is not None:
                    raise ValueError(
                        f"group term {self._group.path} returned a reward for "
                        f"non-scoreable rollout at index {index} "
                        f"(status={rollout.status.value}, turns={len(rollout.turns)}); "
                        "the output must be None"
                    )
                results.append(None)
                continue
            if raw is None:
                raise ValueError(
                    f"group term {self._group.path} returned None for scoreable "
                    f"rollout at index {index} (trainable with turns); every "
                    "scoreable rollout requires an output"
                )
            results.append(self._merge(rollout, _coerce_reward(raw)))
        return tuple(results)

    def _merge(self, rollout: Rollout, group_output: RubricOutput) -> RubricOutput:
        if self._term_weight_sum > 0:
            child_terms, child_weights = _require_composite_evidence(rollout)
            if self._group.path in child_weights:
                # A group path colliding with a per-sibling term path would
                # silently overwrite that term's weight below, leaving the
                # joint weights summing under 1; fail loudly instead. The
                # config validator rejects this wiring at configuration time;
                # this is the last line of defense for hand-wired evidence.
                raise ValueError(
                    f"group term path {self._group.path!r} collides with a "
                    "per-sibling term path in the composite evidence of "
                    f"rollout {rollout.sample_id!r}; the merged joint weights "
                    "would sum below 1"
                )
            child_breakdown = rollout.reward.breakdown
            reward = self._alpha * rollout.reward.reward + self._beta * group_output.reward
            terms_evidence = dict(child_terms)
            weights = {path: self._alpha * weight for path, weight in child_weights.items()}
        else:
            child_breakdown = rollout.reward.breakdown if rollout.reward is not None else None
            reward = group_output.reward
            terms_evidence = {}
            weights = {}
        weights[self._group.path] = self._beta
        breakdown = _combined_breakdown(
            terms_evidence,
            weights,
            _merged_source_dataset(child_breakdown, group_output.breakdown),
        )
        breakdown["group"] = {
            "fn": self._group.path,
            "reward": group_output.reward,
            "breakdown": dict(group_output.breakdown or {}),
        }
        # A sole group scorer owns the task outcome. Mixed reward terms
        # have no implicit rule for combining their success flags.
        success = group_output.success if self._term_weight_sum == 0 else None
        return RubricOutput(reward=reward, breakdown=breakdown, success=success)
