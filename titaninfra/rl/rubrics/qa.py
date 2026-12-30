"""Deterministic QA reward: normalized exact match and maximum token F1 over references."""

from __future__ import annotations

import string
from collections import Counter
from collections.abc import Mapping

from titaninfra.rl.rubrics._text import rollout_text
from titaninfra.rl.types import RubricOutput

_ARTICLES = {"a", "an", "the"}
_PUNCT_TABLE = str.maketrans({char: " " for char in string.punctuation})


def normalize_qa_answer(text: str) -> str:
    """Lowercase, remove punctuation and articles, and collapse whitespace."""
    lowered = str(text).lower().translate(_PUNCT_TABLE)
    tokens = [token for token in lowered.split() if token not in _ARTICLES]
    return " ".join(tokens)


def _token_f1(prediction_tokens: list[str], reference_tokens: list[str]) -> float:
    # An empty prediction is a non-answer: it must never score, even against
    # an empty (e.g. article-only) reference.
    if not prediction_tokens:
        return 0.0
    if not reference_tokens:
        return 0.0
    common = sum((Counter(prediction_tokens) & Counter(reference_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(prediction_tokens)
    recall = common / len(reference_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _references(metadata: Mapping) -> list[str]:
    raw = metadata.get("references")
    if raw is None:
        raw = metadata.get("answers", metadata.get("answer"))
    if isinstance(raw, (list, tuple)):
        references = [str(item) for item in raw]
    elif raw is None:
        references = []
    else:
        references = [str(raw)]
    if not references:
        raise ValueError("sample metadata has no reference answers to score against")
    return references


def qa_reward(sample: object, rollout: object) -> RubricOutput:
    """Score a rollout as 1.0 on exact match, otherwise the max token F1 over references.

    Samples without reference answers are rejected with ``ValueError`` rather
    than scored against nothing. ``RubricOutput`` itself rejects nonfinite
    rewards; the reward computed here is always in [0.0, 1.0].
    """
    metadata = getattr(sample, "metadata", {}) or {}
    references = _references(metadata)
    prediction = normalize_qa_answer(rollout_text(rollout))
    prediction_tokens = prediction.split()
    em = 0.0
    best_f1 = 0.0
    for reference in references:
        normalized = normalize_qa_answer(reference)
        if normalized and normalized == prediction:
            em = 1.0
        best_f1 = max(best_f1, _token_f1(prediction_tokens, normalized.split()))
    reward = 1.0 if em else best_f1
    return RubricOutput(
        reward=reward,
        breakdown={"em": em, "f1": best_f1, "prediction": prediction},
    )
