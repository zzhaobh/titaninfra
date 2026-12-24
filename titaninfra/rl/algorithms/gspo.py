"""Sequence-level importance ratios for GSPO (pure Python domain semantics).

The tensor loss and engine mixin live in :mod:`titaninfra.rl.backends.gspo`;
the geometric-mean ratio calculation here runs without the training backend.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = ["gspo_sequence_ratios"]


def gspo_sequence_ratios(
    new_logprobs: Sequence[float],
    old_logprobs: Sequence[float],
    response_mask: Sequence[bool],
) -> float | None:
    """Return ``exp(mean(new_logprob - old_logprob))`` over effective tokens.

    Returns ``None`` when no token is effective; non-finite logprob deltas on
    effective tokens raise ``ValueError`` rather than producing a NaN ratio.
    """
    if not (len(new_logprobs) == len(old_logprobs) == len(response_mask)):
        raise ValueError("new_logprobs, old_logprobs and response_mask must have equal lengths")
    deltas = [
        float(new) - float(old)
        for new, old, keep in zip(new_logprobs, old_logprobs, response_mask, strict=True)
        if keep
    ]
    if not deltas:
        return None
    if any(not math.isfinite(delta) for delta in deltas):
        raise ValueError("effective GSPO logprob deltas must be finite")
    return math.exp(math.fsum(deltas) / len(deltas))
