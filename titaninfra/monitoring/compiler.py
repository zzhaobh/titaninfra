"""Attach process-local launch and exit facts to the worker's existing run manifest."""

import os
from typing import Any

from titaninfra.compile_cache.observations import CompilerObservations, TorchTitanSeed, observed_environment


def bind_compiler_seed(output, engine) -> None:
    """Attach only the training engine's observed seed change to its process receipt."""
    receipt = getattr(output, "_compiler_receipt", None)
    change = getattr(engine, "compiler_seed_change", None)
    if isinstance(receipt, CompilerReceipt) and isinstance(change, TorchTitanSeed):
        receipt.seed_change = change


class CompilerReceipt:
    """Keep worker facts out of the resolved recipe and its checkpoint digest."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.seed_change: TorchTitanSeed | None = None
        self._counters = None
        mode = os.environ.get("TITANINFRA_COMPILE_CACHE_MODE")
        if mode not in ("auto", "cold", "warm", "off"):
            return
        self._counters = CompilerObservations()
        self._report = state["compile_cache"] = {
            "scope": "process",
            "mode": mode,
            "environment": observed_environment(),
            "events": None,
            "warm_miss_observed": None,
        }

    def finish(self) -> None:
        if self._counters is None:
            return
        events = self._counters.finish(seed_change=self.seed_change)
        self._report["events"] = events
        if self._report["mode"] == "warm":
            # A warm seed does not cover every shape. Unknown counters are not zeroes.
            misses = [group.get("misses") for key in ("fx", "aot") if isinstance(group := events[key], dict)]
            if any(misses):
                self._report["warm_miss_observed"] = True
            elif misses == [0, 0]:
                self._report["warm_miss_observed"] = False
        self._counters = None
