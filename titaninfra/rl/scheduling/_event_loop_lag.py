"""Adapt TitanRL's event loop sampling to async step metrics and shutdown."""

from __future__ import annotations

import asyncio

from torchtitan.rl.observability.metrics.loop_lag import EventLoopLag
from torchtitan.rl.observability.metrics.types import Max, Mean


class _EventLoopLag:
    def __init__(self) -> None:
        self._probe = EventLoopLag("async")

    def flush(self) -> dict[str, float]:
        metrics = {}
        for metric in self._probe.flush():
            value = metric.value
            if isinstance(value, Max):
                metrics[metric.key] = value.value
            elif isinstance(value, Mean) and value.count > 0:
                metrics[metric.key] = value.value / value.count
        return metrics

    def cancel(self) -> asyncio.Task[None]:
        self._probe.close()
        # The pinned probe's close() requests cancellation without joining its sampler.
        return self._probe._task
