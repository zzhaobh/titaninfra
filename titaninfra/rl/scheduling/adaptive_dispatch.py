"""Cost-aware early accumulation at a fixed policy and admission boundary."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from time import monotonic as _now
from typing import Any

from titaninfra.rl.scheduling.early_dispatch import EarlyDispatch
from titaninfra.rl.types import RolloutGroup


@dataclass(frozen=True)
class DispatchCost:
    """Estimates from one committed draw, in seconds on the controller clock."""

    seconds_per_group: float
    extra_seconds: float
    progress_interval: float | None = None

    @classmethod
    def from_metrics(cls, metrics: Mapping[str, Any] | None) -> DispatchCost | None:
        """Use the slowest rank once per RPC. Missing optional timers leave the cold policy intact."""
        if not metrics:
            return None
        rates, overheads = [], []
        try:
            intervals = metrics["stream/early_backward_intervals"]
            ranks = metrics["stream/dispatches"]
            if not intervals or not ranks or any(len(rank) != len(intervals) for rank in ranks):
                return None
            # TitanRL measures the original grid. Once any rank reports trimming,
            # require the executed width's padding on every dispatch and rank.
            trimmed = any(
                "packing/executed_padding_fraction" in row or "packing/executed_slots_per_rank" in row
                for rank in ranks for row in rank
            )
            padding_key = "packing/executed_padding_fraction" if trimmed else "train_batch/padding_frac"
            for index, (start, end) in enumerate(intervals):
                elapsed = end - start
                rows = [rank[index] for rank in ranks]
                groups = rows[0]["stream/group_ids"]
                if not groups or any(row["stream/group_ids"] != groups for row in rows):
                    return None
                times = [row["compute/forward_backward_s"] for row in rows]
                padding = [row[padding_key] for row in rows]
                if not all(0 < t <= elapsed < math.inf for t in times):
                    return None
                if not all(type(p) in (float, int) and 0 <= p <= 1 for p in padding):
                    return None
                compute = max(times)
                rates.append(compute / len(groups))
                # Approximate the cost of a split with RPC time outside compute and
                # the padded fraction of compute. These are estimates, not savings.
                overheads.append(elapsed - compute + compute * sum(padding) / len(padding))
        except (KeyError, TypeError, ValueError, IndexError, OverflowError):
            return None
        period = metrics.get("stream/progress_interval_s")
        if type(period) not in (float, int) or not 0 < period < math.inf:
            period = None
        return cls(median(rates), median(overheads), period)

    def savings(self, *, remaining_seconds: float, groups: int) -> float:
        return min(remaining_seconds, self.seconds_per_group * groups) - self.extra_seconds


class AdaptiveDispatch(EarlyDispatch):
    """Hold the ready prefix while busy, reconsider it when the trainer returns."""

    def __init__(
        self,
        trainer: Any,
        version: int,
        groups_per_batch: int,
        ready_window: int | None = None,
        *,
        target: int,
        cost: DispatchCost | None,
    ) -> None:
        super().__init__(trainer, version, groups_per_batch, ready_window)
        self.target = target
        self.cost = cost
        self.decisions: list[dict[str, Any]] = []
        self._ready: tuple[RolloutGroup, ...] = ()
        self._first: tuple[int, float] | None = None
        self._latest: tuple[int, float] = (0, 0.0)

    def offer(self, admitted: Sequence[RolloutGroup], *, progress: int | None = None) -> None:
        """Sync counts resolved prompts. Async counts eligible groups after FIFO and age checks."""
        if self._closed:
            raise RuntimeError("early dispatch is closed")
        if self.task is not None and self.task.done():
            self.task.result()
        count = len(admitted) if progress is None else progress
        if not len(admitted) <= count <= self.target or count < self._latest[0]:
            raise RuntimeError("invalid adaptive progress")
        self._ready = tuple(admitted)
        if count > self._latest[0]:
            self._latest = (count, _now())
            if self._first is None:
                self._first = self._latest
        self._consider()

    @property
    def progress_interval(self) -> float | None:
        """Mean seconds between settled sync prompts or admitted async groups."""
        count, end = self._latest
        if self._first is None or count <= self._first[0]:
            return None
        return (end - self._first[1]) / (count - self._first[0])

    def _after_backward(self) -> None:
        if not self._closed and not self._aborting:
            self._consider()

    def _consider(self) -> None:
        progress, latest = self._latest
        ready = self._ready[len(self._offered):]
        if (
            progress == self.target or len(ready) < self.groups_per_batch
            or len(self.batch_ids) != len(self.backward_intervals)
        ):
            return
        now = _now()
        period = self.progress_interval
        source = "live"
        if period is None and self.cost is not None:
            # A prefetched backlog arrives as a single event. Use the preceding
            # commit only until the current draw gives us two observations.
            period = self.cost.progress_interval
            source = "previous_commit"
        if self.cost is None or period is None:
            action = "cold_start"
            batch = ready[:self.groups_per_batch]
            prediction = {}
        else:
            remaining = max(0.0, period * (self.target - progress) - (now - latest))
            # With a constant per-dispatch cost the largest ready prefix maximizes
            # min(remaining, movable) - extra and also minimizes the number of calls.
            savings = self.cost.savings(remaining_seconds=remaining, groups=len(ready))
            prediction = {
                "progress_source": source,
                "progress_interval_s": period,
                "remaining_seconds": remaining,
                "movable_seconds": self.cost.seconds_per_group * len(ready),
                "extra_seconds": self.cost.extra_seconds,
                "predicted_savings_seconds": savings,
            }
            action = "dispatch" if savings > 0 else "wait"
            batch = ready if savings > 0 else ()
        self._record(action, batch, now, **prediction)
        if batch:
            self._enqueue(batch)
            if self.task is None:
                self.task = asyncio.create_task(self._backward())

    def _record(
        self, action: str, batch: Sequence[RolloutGroup], now: float, **prediction: float | str,
    ) -> None:
        self.decisions.append({
            "action": action,
            "group_ids": [group.group_id for group in batch],
            "progress": self._latest[0],
            "target": self.target,
            "ready_groups": len(self._ready) - len(self._offered),
            "at": now,
            **prediction,
        })

    def _flush(self, admitted: Sequence[RolloutGroup]) -> None:
        remainder = tuple(admitted[len(self._offered):])
        if remainder:
            self._close_decision("flush", admitted, remainder)
            self._enqueue(remainder)

    def whole(self, admitted: Sequence[RolloutGroup]) -> None:
        if self.task is not None or self._closed:
            raise RuntimeError("cannot run a whole update after dispatch")
        self._close_decision("whole", admitted, admitted)
        self._closed = True

    def _close_decision(
        self, action: str, admitted: Sequence[RolloutGroup], remainder: Sequence[RolloutGroup],
    ) -> None:
        now = _now()
        if self._latest[0] < self.target:
            self._latest = self.target, now
        self._ready = tuple(admitted)
        self._record(action, remainder, now)
