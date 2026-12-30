"""Candidate pretraining signal from the globally normalized, per-update CE.

DeepSeek-V4 §4.2 describes automatic detection and rollback but does not
specify a cutoff. The constants here are conservative CPU probe values.
Calibrate against real training histories before enabling the response.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import median

_HISTORY = 16


@dataclass(frozen=True, slots=True)
class LossSpike:
    step: int
    loss: float
    baseline: float
    threshold: float
    loss_tokens: int

    def __post_init__(self) -> None:
        if (
            type(self.step) is not int
            or self.step <= _HISTORY
            or type(self.loss_tokens) is not int
            or self.loss_tokens <= 0
            or not all(_valid_loss(x) for x in (self.baseline, self.threshold, self.loss))
            or not self.baseline < self.threshold < self.loss
        ):
            raise ValueError("invalid pretraining loss spike")


def _valid_loss(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


@dataclass(frozen=True, slots=True)
class PretrainingLoss:
    """Keep the last committed observations. A tentative update never mutates this state."""

    step: int = 0
    recent: tuple[float, ...] = ()
    started_at: int = 0

    def __post_init__(self) -> None:
        if (
            type(self.step) is not int
            or type(self.started_at) is not int
            or not 0 <= self.started_at <= self.step
            or type(self.recent) is not tuple
            or len(self.recent) != min(self.step - self.started_at, _HISTORY)
            or not all(_valid_loss(x) for x in self.recent)
        ):
            raise ValueError("invalid pretraining loss history")

    def observe(self, *, step: int, global_ce: float, loss_tokens: int) -> tuple[PretrainingLoss, LossSpike | None]:
        """Use Grain's global CE once, without dividing by the token count again.

        Adopt the returned history only after the matching update and cursor
        commit. A rejected or rolled-back step must not train the detector.
        """
        if type(step) is not int or step != self.step + 1:
            raise ValueError("pretraining loss requires the next consecutive update")
        if type(loss_tokens) is not int or loss_tokens <= 0 or not _valid_loss(global_ce):
            raise ValueError("expected finite nonnegative global CE with a positive loss token count")
        candidate = self._append(global_ce)
        if len(self.recent) < _HISTORY:
            return candidate, None
        baseline = median(self.recent)
        mad = median(abs(value - baseline) for value in self.recent)
        # Require both a material relative rise and an outlier against the
        # recent spread. The absolute floor handles nearly zero, flat traces.
        threshold = baseline + max(0.01, 0.25 * baseline, 6 * 1.4826 * mad)
        signal = LossSpike(step, global_ce, baseline, threshold, loss_tokens) if global_ce > threshold else None
        return candidate, signal

    def _append(self, loss: float) -> PretrainingLoss:
        return PretrainingLoss(self.step + 1, (*self.recent, float(loss))[-_HISTORY:], self.started_at)

    def follows(self, current: PretrainingLoss) -> bool:
        return bool(self.recent) and self == current._append(self.recent[-1])

    def state_dict(self) -> dict:
        if self.started_at:
            return dict(
                format="pretraining-ce-v2", step=self.step, recent=list(self.recent), started_at=self.started_at
            )
        return {"format": "pretraining-ce-v1", "step": self.step, "recent": list(self.recent)}

    @classmethod
    def restore(cls, state: dict, *, committed_step: int) -> PretrainingLoss:
        started_at = 0
        if type(state) is dict and state.get("format") == "pretraining-ce-v2":
            state = state.copy()
            started_at = state.pop("started_at", None)
            if type(started_at) is not int or started_at < 1:
                raise ValueError("missing legacy pretraining loss boundary")
            state["format"] = "pretraining-ce-v1"
        if (
            type(committed_step) is not int
            or type(state) is not dict
            or state.keys() != {"format", "step", "recent"}
            or state["format"] != "pretraining-ce-v1"
            or state["step"] != committed_step
            or type(state["recent"]) is not list
        ):
            raise ValueError("pretraining loss history does not match the committed step")
        return cls(state["step"], tuple(state["recent"]), started_at)


@dataclass(frozen=True, slots=True)
class PendingSpike:
    """A rejected update and the one intervening CE since its rollback point.

    The committed history comes from the bound Grain FULL snapshot. The
    pending record stores no weights, expert choices or speculative cursor.
    """

    run: str
    origin: str
    batch: str
    previous_ce: float
    signal: LossSpike

    def validate(self, history: PretrainingLoss, *, run: str, receipt: str, target: int) -> None:
        if (
            not isinstance(self.run, str)
            or not self.run
            or self.run != run
            or self.origin != receipt
            or not all(isinstance(k, str) and re.fullmatch("[a-f0-9]{64}", k) for k in (self.origin, self.batch))
            or type(self.signal) is not LossSpike
            or self.signal.step != history.step + 2
            or self.signal.loss_tokens != target
        ):
            raise ValueError("pending spike differs from the committed run or rollback version")
        # Reconstruct the exact decision. A threshold copied from a different
        # step or an event recorded during detector warmup cannot authorize it.
        warm, earlier = history.observe(step=history.step + 1, global_ce=self.previous_ce, loss_tokens=target)
        _, signal = warm.observe(step=self.signal.step, global_ce=self.signal.loss, loss_tokens=self.signal.loss_tokens)
        if earlier is not None or signal != self.signal:
            raise ValueError("pending spike disagrees with the committed loss history")
