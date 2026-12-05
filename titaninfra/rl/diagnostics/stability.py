"""Explicit stability diagnostic modes for the synchronous controller (P2 Task 3).

Three modes, all fail-loud, none of which changes the production semantics:

* ``strict_native`` — pass through to the controller's normal synchronous
  transaction, optionally gated by :func:`check_drift` at call sites that
  hold probe measurements;
* ``freeze_policy`` — fresh diagnostic rollouts and scoring under the frozen
  policy plus a born-fresh probe of the unchanged version; the optimizer and
  the whole weight-swap path stay untouched;
* ``replay_rollout`` — retrain from saved rollout records verbatim; the
  rollout service is never consulted, so nothing is resampled and the saved
  original token ids / behavior logprobs feed training unchanged.

Mode misuse (sample-based steps in replay mode, replay in any other mode)
raises :class:`StabilityError` instead of silently picking a behavior.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from titaninfra.rl.config import StabilityConfig
from titaninfra.rl.scheduling.controller import StepResult, SyncController
from titaninfra.rl.types import RolloutGroup

__all__ = ["StabilityError", "StabilityManager", "check_drift"]


class StabilityError(Exception):
    """Rejected drift measurement or diagnostic-mode misuse."""


def check_drift(
    config: StabilityConfig,
    *,
    max_abs_logprob_diff: float,
    k3_kl: float,
) -> None:
    """Gate one drift measurement against the configured thresholds.

    Non-finite measurements (NaN, ±inf) and finite values above either
    threshold raise :class:`StabilityError`; values within the thresholds
    pass, with the threshold boundary inclusive.
    """
    for name, value in (
        ("max_abs_logprob_diff", max_abs_logprob_diff),
        ("k3_kl", k3_kl),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise StabilityError(f"{name} must be a finite number, got {value!r}")
    if abs(max_abs_logprob_diff) > config.max_abs_logprob_diff:
        raise StabilityError(
            f"max_abs_logprob_diff {max_abs_logprob_diff} exceeds the configured "
            f"threshold {config.max_abs_logprob_diff}"
        )
    if k3_kl > config.max_k3_kl:
        raise StabilityError(
            f"k3_kl {k3_kl} exceeds the configured threshold {config.max_k3_kl}"
        )


class StabilityManager:
    """Dispatches the configured stability mode over a sync controller.

    The manager owns no services itself; it reuses the controller's
    machinery so versions, failure latching and count semantics stay
    identical across diagnostic and production paths.
    """

    def __init__(self, config: StabilityConfig, controller: SyncController) -> None:
        self._config = config
        self._controller = controller

    async def run_step(self, samples: Sequence[Any]) -> StepResult:
        """Run one step in the configured mode.

        ``strict_native`` and ``freeze_policy`` accept fresh samples;
        ``replay_rollout`` never resamples, so sample-based steps are a
        programming error and raise :class:`StabilityError`.
        """
        mode = self._config.mode
        if mode == "strict_native":
            return await self._controller.run_step(samples)
        if mode == "freeze_policy":
            return await self._controller.freeze_step(samples)
        raise StabilityError(
            "stability mode 'replay_rollout' never resamples; "
            "feed saved groups to run_replay(saved_groups) instead"
        )

    async def run_replay(self, saved_groups: Sequence[RolloutGroup]) -> StepResult:
        """Replay saved rollout groups through the commit path.

        The saved records are committed verbatim — no rollout service call,
        no resampling, original token ids and behavior logprobs unchanged.
        """
        if self._config.mode != "replay_rollout":
            raise StabilityError(
                "run_replay requires stability mode 'replay_rollout', "
                f"got {self._config.mode!r}"
            )
        groups = tuple(saved_groups)
        for group in groups:
            if not isinstance(group, RolloutGroup):
                raise StabilityError(
                    "saved groups must be RolloutGroup records, "
                    f"got {type(group).__name__}"
                )
        return await self._controller.commit_saved_groups(groups)
