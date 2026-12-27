"""Offline absolute errors for aligned, valid observations in any training task.

The caller establishes identity, order and masks and supplies the tolerance
in the units of the data. These statistics do not decide acceptance.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ErrorStats:
    """Mean excess uses only values with absolute error strictly above atol."""

    atol: float
    count: int
    different: int
    mae: float | None
    max_abs: float | None
    over: int
    mean_excess: float | None

    def __post_init__(self) -> None:
        if isinstance(self.atol, bool) or not math.isfinite(self.atol) or self.atol < 0:
            raise ValueError("atol must be finite and nonnegative")
        if (
            any(type(n) is not int for n in (self.count, self.different, self.over))
            or not 0 <= self.over <= self.different <= self.count
        ):
            raise ValueError("Inconsistent error counts")
        for value in (self.mae, self.max_abs, self.mean_excess):
            if self.count == 0:
                if value is not None:
                    raise ValueError("An empty sample has no error measurements")
            elif value is None or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid absolute error measurement")
        if self.max_abs is not None and (self.max_abs > self.atol) != bool(self.over):
            raise ValueError("Maximum error does not agree with exceedance count")

    @property
    def over_fraction(self) -> float | None:
        return self.over / self.count if self.count else None

    @property
    def max_excess(self) -> float | None:
        return max(0.0, self.max_abs - self.atol) if self.max_abs is not None else None


def summarize_deltas(deltas: Iterable[float], *, atol: float) -> ErrorStats:
    """Summarize already paired differences. Reject nonfinite active values."""
    absolute = [abs(float(delta)) for delta in deltas]
    if not all(map(math.isfinite, absolute)):
        raise ValueError("Nonfinite difference in aligned values")
    if not absolute:
        return ErrorStats(atol, 0, 0, None, None, 0, None)
    maximum = max(absolute)
    excess = [value - atol for value in absolute if value > atol]
    return ErrorStats(
        atol=atol,
        count=len(absolute),
        different=sum(value != 0 for value in absolute),
        # Rounding the sum of identical errors can push the mean above their maximum.
        mae=min(math.fsum(absolute) / len(absolute), maximum),
        max_abs=maximum,
        over=len(excess),
        mean_excess=math.fsum(excess) / len(excess) if excess else 0.0,
    )


def compare_values(reference: Iterable[float], actual: Iterable[float], *, atol: float) -> ErrorStats:
    """Compare matching scalar sequences. Unequal lengths are a structural error."""
    return summarize_deltas((float(b) - float(a) for a, b in zip(reference, actual, strict=True)), atol=atol)


def pool_errors(rows: Iterable[ErrorStats], *, atol: float) -> ErrorStats:
    """Merge disjoint samples, weighting MAE by observations and excess by exceedances."""
    parts = list(rows)
    if any(row.atol != atol for row in parts):
        raise ValueError("Cannot pool different absolute tolerances")
    count = sum(row.count for row in parts)
    if not count:
        return ErrorStats(atol, 0, 0, None, None, 0, None)
    over = sum(row.over for row in parts)
    maximum = max(row.max_abs for row in parts if row.max_abs is not None)
    total = math.fsum(row.mae * row.count for row in parts if row.mae is not None)
    excess = math.fsum(row.mean_excess * row.over for row in parts if row.mean_excess is not None)
    return ErrorStats(
        atol=atol,
        count=count,
        different=sum(row.different for row in parts),
        mae=min(total / count, maximum),
        max_abs=maximum,
        over=over,
        mean_excess=excess / over if over else 0.0,
    )
