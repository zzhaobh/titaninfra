"""Describe the training horizon using only counts already available to the loader."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import accumulate

_FINITE = {"strict", "drop_last"}
_SHARED = _FINITE | {"infinite"}


@dataclass(frozen=True, kw_only=True)
class StreamExposure:
    """One stream in one counting unit. Planned and committed are cumulative, including resume."""

    sid: str
    unit: str
    policy: str
    committed: int | None
    capacity: int | None = None
    share: float | None = None
    quota: float | None = None
    planned: float | None = None
    sample_size: int | None = None
    first_exhaustion: int | None = None
    dropped: int | None = None
    source_passes: float | None = None
    notes: tuple[str, ...] = ()
    proportional: bool = False
    independent_epochs: bool = False
    input_tokens: int | None = None
    loss_tokens: int | None = None


def _shared_epoch(streams: list[StreamExposure]) -> dict[str, tuple[float, float | None]]:
    """Approximate consumption and first depletion fraction under proportional draws.

    In a global epoch, consumption at a common draw scale t is min(capacity, t * share).
    At each depletion redistribute the residual budget among the remaining streams.
    Never extrapolate a global restart from a single stream's local exhaustion.
    """
    active = [s for s in streams if s.share != 0]
    if not active or any(
        s.independent_epochs or s.capacity is None or s.planned is None or s.share is None for s in active
    ):
        return {}
    if len({(s.unit, s.policy) for s in active}) != 1 or active[0].policy not in _SHARED:
        return {}
    if not math.isclose(math.fsum(s.share for s in active), 1.0):
        return {}
    total = math.fsum(s.planned for s in active)
    capacity = sum(s.capacity for s in active)
    if not total or not capacity:
        return {}

    # Only a complete traversal of every active source permits another global epoch.
    epochs, remaining = divmod(total, capacity) if active[0].policy == "infinite" else (0, total)
    result = {}
    depleted = 0
    active.sort(key=lambda s: s.capacity / s.share)
    # Avoid subtracting a dominant weight from 1 and losing a rare residual.
    masses = list(accumulate(s.share for s in reversed(active)))
    for stream, mass in zip(active, reversed(masses), strict=True):
        limit = stream.capacity
        until_empty = depleted + limit * mass / stream.share
        fraction = min(1.0, until_empty / total) if until_empty <= total + math.ulp(total) else None
        amount = min(limit, remaining * stream.share / mass)
        result[stream.sid] = (epochs * limit + amount, fraction)
        remaining = max(0.0, remaining - amount)
        depleted += limit
    return result


def _estimate(
    stream: StreamExposure, shared: dict[str, tuple[float, float | None]]
) -> tuple[float | None, float | None]:
    if stream.planned == 0 or stream.capacity == 0 or stream.share == 0:
        return 0, None
    if stream.planned is None:
        return None, None
    if stream.policy == "quota":
        # Fully trained occurrences exclude a final split record if its suffix was dropped.
        return stream.planned - (stream.dropped or 0), None
    if stream.policy in _SHARED and not stream.independent_epochs:
        return shared.get(stream.sid, (None, None))
    if stream.policy == "preload" or (stream.policy == "infinite" and stream.independent_epochs):
        if stream.capacity and stream.planned >= stream.capacity:
            return stream.planned, stream.capacity / stream.planned
        return stream.planned, None
    raise ValueError(f"unknown stream exposure policy {stream.policy!r}")


def _ratio(amount: float | None, capacity: int | float | None) -> float | None:
    return amount / capacity if amount is not None and capacity else None


def mix_deviation_pp(unit: str, target: float | None, actual: float | None) -> float | None:
    """Only compare current proportional targets in the sampler's own unit."""
    if unit not in ("row", "input_tokens") or target is None or actual is None:
        return None
    return (actual - target) * 100


def _total(counts: list[int | None]) -> int | None:
    total = 0
    for count in counts:
        if count is None:
            return None
        total += count
    return total


def exposure_report(streams: list[StreamExposure], *, steps: int | None, completed_steps: int) -> dict:
    """Build a JSON-ready snapshot. Keep source passes separate from effective passes.

    Remaining demand is the original target less known drops and cumulative
    commits. It can stay positive after exhaustion even at the final step.
    Forecasts use proportional rates and exclude discrete packing effects.
    """
    if len({s.sid for s in streams}) != len(streams):
        raise ValueError("stream exposure requires distinct stream IDs")
    shared = _shared_epoch(streams)
    total = _total([s.committed for s in streams]) if len({s.unit for s in streams}) == 1 else None
    inputs = _total([s.input_tokens for s in streams])
    losses = _total([s.loss_tokens for s in streams])
    compare = len(streams) > 1 and all(s.proportional for s in streams)

    rows = {}
    warnings = []
    for stream in streams:
        capacity, planned, committed = stream.capacity, stream.planned, stream.committed
        expected, fraction = _estimate(stream, shared)
        target = planned - (stream.dropped or 0) if planned is not None else None
        remaining = max(0, target - committed) if target is not None and committed is not None else None
        exhaustion = stream.first_exhaustion
        if exhaustion is None and fraction is not None and steps:
            at = steps * fraction
            exhaustion = max(1, math.ceil(at - math.ulp(at)))

        required = _ratio(planned, capacity)
        achievable = _ratio(expected, capacity)
        reuse = max(0, expected - capacity) if capacity is not None and expected is not None else None
        actual = _ratio(committed, total)
        row = asdict(stream)
        row.update(
            notes=list(stream.notes),
            estimated=stream.policy != "quota",
            remaining=remaining,
            committed_share=actual,
            mix_deviation_pp=mix_deviation_pp(stream.unit, stream.share, actual) if compare else None,
            input_share=_ratio(stream.input_tokens, inputs),
            loss_share=_ratio(stream.loss_tokens, losses),
            committed_passes=_ratio(committed, capacity),
            coverage=_ratio(committed, planned) if stream.policy == "quota" else None,
            required_passes=required,
            achievable_passes=achievable,
            max_passes=1 if stream.policy in _FINITE else None,
            expected_consumption=expected,
            expected_reuse=reuse,
            first_exhaustion=exhaustion,
            first_exhaustion_estimated=stream.first_exhaustion is None and exhaustion is not None,
        )
        rows[stream.sid] = row
        if planned and (capacity == 0 or (stream.policy in _FINITE and required is not None and required > 1)):
            warnings.append(f"{stream.sid!r}: insufficient capacity for requested consumption")
        if achievable is not None and achievable > 1:
            label = "heavy reuse" if achievable >= 2 else "reuse"
            warnings.append(f"{stream.sid!r}: expected {label} ({achievable:.4g} passes)")
        if (
            stream.policy in _SHARED
            and expected is not None
            and planned is not None
            and not math.isclose(expected, planned)
        ):
            warnings.append(f"{stream.sid!r}: exhaustion changes the requested allocation")
        if stream.dropped:
            warnings.append(f"{stream.sid!r}: dropped tail ({stream.dropped} occurrences)")
    return dict(steps=steps, completed_steps=completed_steps, streams=rows, warnings=warnings)


def format_exposure_report(report: dict) -> str:
    """Render a single table for the ordinary run owner."""

    def value(number: float | None, *, estimate: bool = False) -> str:
        if number is None:
            return "unknown"
        text = str(number) if isinstance(number, int) else f"{number:.6g}"
        return f"~{text}" if estimate else text

    lines = [
        f"Stream exposure after {report['completed_steps']}/{value(report['steps'])} updates (~ estimate)",
        "stream | unit | policy | capacity | share or quota | planned | committed | remaining | "
        "committed share | mix delta (pp) | input share | supervision share | "
        "required passes | achievable passes | first empty step | reuse | dropped | sample | notes",
    ]
    multi = len(report["streams"]) > 1
    for sid, row in report["streams"].items():
        compare = multi and row["proportional"] and row["unit"] in ("row", "input_tokens")
        quota = row["policy"] == "quota"
        request = value(row["quota"]) if quota else value(row["share"])
        limit = value(row["achievable_passes"], estimate=not quota)
        if row["achievable_passes"] is None and row["max_passes"] is not None:
            limit = f"at most {row['max_passes']}"
        cells = [
            repr(sid),
            row["unit"],
            row["policy"],
            value(row["capacity"], estimate=row["sample_size"] is not None),
            request,
            value(row["planned"], estimate=not quota),
            value(row["committed"]),
            value(row["remaining"], estimate=not quota),
            value(row["committed_share"]),
            value(row["mix_deviation_pp"]) if compare else "N/A",
            value(row["input_share"]),
            value(row["loss_share"]),
            value(row["required_passes"], estimate=not quota),
            limit,
            value(row["first_exhaustion"], estimate=row["first_exhaustion_estimated"]),
            value(row["expected_reuse"], estimate=not quota),
            value(row["dropped"]),
            value(row["sample_size"]),
            ", ".join(row["notes"]),
        ]
        lines.append(" | ".join(cells))
    return "\n".join([*lines, *report["warnings"]])
