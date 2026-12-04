"""Deterministic per-task verifiers; no learned or remote judge."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation

from titaninfra.rl.rl_gym.config import RL_GYM_VERSION
from titaninfra.rl.rubrics.composed import is_scoreable
from titaninfra.rl.rubrics.math import extract_boxed_or_last_number, math_reward
from titaninfra.rl.rubrics.qa import _rollout_text, qa_reward
from titaninfra.rl.types import Rollout, RubricOutput

VERIFIER_VERSION = f"rl_gym/{RL_GYM_VERSION}"


def _decimal(value: object, name: str) -> Decimal:
    try:
        parsed = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{name} must be a finite decimal, got {value!r}") from exc
    if not parsed.is_finite():
        raise ValueError(f"{name} must be a finite decimal, got {value!r}")
    return parsed


def decimal_arithmetic_reward(sample: object, completion: object) -> RubricOutput:
    metadata = getattr(sample, "metadata", {}) or {}
    expected = _decimal(metadata.get("answer"), "expected answer")
    tolerance = _decimal(metadata.get("tolerance"), "decimal tolerance")
    if tolerance < 0:
        raise ValueError("decimal tolerance must be nonnegative")
    extracted = extract_boxed_or_last_number(_rollout_text(completion))
    reward = 0.0
    if extracted is not None:
        try:
            predicted = Decimal(extracted)
        except InvalidOperation:
            predicted = None
        if predicted is not None and predicted.is_finite():
            reward = float(abs(predicted - expected) <= tolerance)
    return RubricOutput(
        reward=reward,
        breakdown={
            "verifier_version": VERIFIER_VERSION,
            "source_dataset": "decimal_arithmetic",
            "source_index": metadata.get("source_index"),
            "correct": reward,
            "extracted": extracted,
            "expected": str(expected),
            "tolerance": str(tolerance),
        },
    )


def decimal_exact_reward(sample: object, completion: object) -> RubricOutput:
    """Exact decimal equality after boxed/last-number extraction; no tolerance band."""
    metadata = getattr(sample, "metadata", {}) or {}
    expected = _decimal(metadata.get("answer"), "expected answer")
    extracted = extract_boxed_or_last_number(_rollout_text(completion))
    reward = 0.0
    if extracted is not None:
        try:
            predicted = Decimal(extracted)
        except InvalidOperation:
            predicted = None
        if predicted is not None and predicted.is_finite():
            reward = float(predicted == expected)
    return RubricOutput(
        reward=reward,
        breakdown={
            "verifier_version": VERIFIER_VERSION,
            "source_dataset": "decimal_arithmetic",
            "source_index": metadata.get("source_index"),
            "correct": reward,
            "extracted": extracted,
            "expected": str(expected),
        },
    )


def word_sorting_score(answer: str | None, expected: Sequence[str]) -> float:
    if not expected:
        raise ValueError("word sorting expects at least one reference word")
    if not isinstance(answer, str) or not answer:
        return 0.0
    words = [word.strip() for word in answer.split(",")]
    if words == list(expected):
        return 1.0
    correct = sum(word == expected[index] for index, word in enumerate(words) if index < len(expected))
    score = correct / len(expected)
    if sorted(words) == sorted(expected):
        score = max(score, 0.2)
    return score


def word_sorting_reward(sample: object, completion: object) -> RubricOutput:
    metadata = getattr(sample, "metadata", {}) or {}
    expected = metadata.get("sorted_words")
    if not isinstance(expected, (list, tuple)) or not all(isinstance(word, str) for word in expected):
        raise ValueError("word sorting metadata.sorted_words must be a string sequence")
    reward = word_sorting_score(_rollout_text(completion), expected)
    return RubricOutput(
        reward=reward,
        breakdown={"sorted_words": list(expected)},
    )


def word_sorting_rank_reward(sample: object, rollouts: Sequence[Rollout]) -> tuple[RubricOutput | None, ...]:
    """Rank scoreable siblings by base word-sorting score with average ties.

    Base rewards are computed only for scoreable siblings — trainable status
    *and* at least one turn; every non-scoreable sibling receives ``None``
    and never enters the base/rank computation. Each scoreable sibling's
    reward is ``(n - rank) / (n - 1)`` over the ``n`` scoreable siblings
    (``0.5`` for a singleton), where ``rank = 1 + greater + tied / 2`` counts
    the strictly greater base scores plus half of the tied ones, excluding
    only the sibling's own integer index — never float identity or input
    order.
    """
    metadata = getattr(sample, "metadata", {}) or {}
    expected = metadata.get("sorted_words")
    if not isinstance(expected, (list, tuple)) or not all(isinstance(word, str) for word in expected):
        raise ValueError("word sorting metadata.sorted_words must be a string sequence")
    rollouts = tuple(rollouts)
    base_rewards: list[float | None] = []
    for rollout in rollouts:
        if is_scoreable(rollout):
            base_rewards.append(word_sorting_score(_rollout_text(rollout), expected))
        else:
            base_rewards.append(None)
    scores = [score for score in base_rewards if score is not None]
    results: list[RubricOutput | None] = []
    score_index = 0
    for base in base_rewards:
        if base is None:
            results.append(None)
            continue
        greater = sum(other > base for index, other in enumerate(scores) if index != score_index)
        tied = sum(other == base for index, other in enumerate(scores) if index != score_index)
        rank = 1 + greater + tied / 2
        reward = 0.5 if len(scores) == 1 else (len(scores) - rank) / (len(scores) - 1)
        results.append(
            RubricOutput(
                reward=reward,
                breakdown={
                    "verifier_version": VERIFIER_VERSION,
                    "source_dataset": "word_sorting",
                    "source_index": metadata.get("source_index"),
                    "base_reward": base,
                    "rank": rank,
                    "tie_count": tied,
                    "eligible_count": len(scores),
                },
            )
        )
        score_index += 1
    return tuple(results)


def rl_gym_reward(sample: object, completion: object) -> RubricOutput:
    metadata: Mapping = getattr(sample, "metadata", {}) or {}
    kind = metadata.get("kind", metadata.get("task_id"))
    if kind in {"arithmetic", "leg_counting"}:
        result = math_reward(sample, completion)
    elif kind == "decimal_arithmetic":
        result = decimal_arithmetic_reward(sample, completion)
    elif kind == "search":
        result = qa_reward(sample, completion)
    elif kind == "word_sorting":
        result = word_sorting_reward(sample, completion)
    else:
        raise ValueError(f"unsupported rl_gym task kind {kind!r}")
    breakdown = dict(result.breakdown or {})
    breakdown.update(
        verifier_version=VERIFIER_VERSION,
        source_dataset=kind,
        source_index=metadata.get("source_index"),
    )
    return RubricOutput(reward=result.reward, breakdown=breakdown)


__all__ = [
    "VERIFIER_VERSION",
    "decimal_arithmetic_reward",
    "decimal_exact_reward",
    "rl_gym_reward",
    "word_sorting_rank_reward",
    "word_sorting_reward",
    "word_sorting_score",
]
