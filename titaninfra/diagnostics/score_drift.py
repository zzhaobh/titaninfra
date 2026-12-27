"""Offline logprob comparisons for the same policy and aligned valid actions."""

import math
from collections.abc import Iterable

from titaninfra.diagnostics.precision import ErrorStats, pool_errors, summarize_deltas

GUIDE = 0.1


def score_drift(deltas: Iterable[float]) -> dict:
    """Report a routine verdict separately from any strict replay checks."""
    return _report(summarize_deltas(deltas, atol=GUIDE))


def pool_score_drift(rows: Iterable[dict]) -> dict:
    """Pool disjoint score_drift reports from requests or ranks."""
    parts = (
        ErrorStats(
            atol=GUIDE,
            count=row["count"],
            different=row["different"],
            mae=row["mae"],
            max_abs=row["max_abs"],
            over=row["over_0_1"],
            mean_excess=row["mean_excess"],
        )
        for row in rows
    )
    return _report(pool_errors(parts, atol=GUIDE))


def routine_verdict(mae: float, max_excess: float, *, over: int, count: int) -> str:
    # A score-only flag cannot establish a bad update. Keep the actual tail
    # visible for review without turning an outlier percentage into a gate.
    if not all(math.isfinite(value) and value >= 0 for value in (mae, max_excess)):
        raise ValueError("Invalid action logprob statistics")
    if not 0 <= over <= count or count <= 0:
        raise ValueError("Invalid action logprob denominator")
    # A low average can hide a majority of scores just outside the guide.
    widespread = over > count - over
    return "watch" if widespread or mae > GUIDE or max_excess > GUIDE else "pass"


def _report(stats: ErrorStats) -> dict:
    verdict = "unavailable"
    if stats.mae is not None and stats.max_excess is not None:
        verdict = routine_verdict(stats.mae, stats.max_excess, over=stats.over, count=stats.count)
    return {
        "verdict": verdict,
        "count": stats.count,
        "different": stats.different,
        "mae": stats.mae,
        "max_abs": stats.max_abs,
        "over_0_1": stats.over,
        "over_0_1_fraction": stats.over_fraction,
        "mean_excess": stats.mean_excess,
        "max_excess": stats.max_excess,
    }
