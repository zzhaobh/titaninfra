"""Bounded FIFO rollout window over the synchronous disjoint transaction."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace

from titaninfra.rl.config import AsyncConfig, ScheduleMode
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.scheduling.controller import (
    ControllerStateError,
    RunState,
    StepResult,
    SyncController,
    _BatchSelection,
)
from titaninfra.rl.types import RolloutGroup, Sample


@dataclass(frozen=True, slots=True)
class AsyncStepResult(StepResult):
    dropped_stale: bool = False


class AsyncDrainError(ControllerStateError):
    """A later rollout failed after the head trained, before weight publication."""

    def __init__(self, result: StepResult):
        super().__init__(result.error)
        self.result = result


@dataclass(frozen=True, slots=True)
class _Batch:
    batch_serial: int
    behavior_version: int
    samples: list[Sample]
    task: asyncio.Task[tuple[list[RolloutGroup], tuple[float, float]]]
    include_groups: bool

    def snapshot(self):
        return dict(
            batch_serial=self.batch_serial,
            behavior_version=self.behavior_version,
            sample_ids=[s.sample_id for s in self.samples],
        )


class AsyncController(SyncController):
    def __init__(self, *args, config: AsyncConfig, initial_state=None, rollout_timeout: float | None = None, **kwargs):
        super().__init__(*args, initial_state=initial_state, **kwargs)
        if self._schedule is not ScheduleMode.STATIC_DISJOINT:
            raise ControllerStateError("AsyncConfig requires static_disjoint")
        config.validate_algorithm(self._algorithm)
        self.config = config
        self._timeout = rollout_timeout
        self._queue: deque[_Batch] = deque()
        self._closed = False
        self._owner = None
        self._drop = False
        self._drain_failure = None
        saved = (initial_state or {}).get("async_state", {})
        if saved.get("committed_batch_serial", self._step_serial) != self._step_serial:
            raise ControllerStateError("async checkpoint serial mismatch")
        self.interrupted = list(saved.get("in_flight", []))
        self._interrupted_by_serial = {entry["batch_serial"]: entry for entry in self.interrupted}
        self.interrupted = list(self._interrupted_by_serial.values())

    def run_step(self, *args, **kwargs):
        raise ControllerStateError("use submit_step and commit_next")

    commit_saved_groups = run_step

    async def freeze_step(
        self,
        samples: Sequence[Sample],
        *,
        include_groups: bool = False,
        request_seed: int | None = None,
        evaluation_prompts: int | None = None,
    ) -> StepResult:
        if self._owner is not None:
            raise ControllerStateError("freeze_step cannot run during an async commit")
        self._check_idle()
        if evaluation_prompts is not None and self._queue:
            raise ControllerStateError("global evaluation requires an empty async rollout queue")
        return await super().freeze_step(
            samples, include_groups=include_groups, request_seed=request_seed, evaluation_prompts=evaluation_prompts
        )

    @property
    def in_flight_count(self) -> int:
        return len(self._queue)

    def _check_idle(self):
        self._ensure_usable()
        if self._closed or self._owner is not None:
            raise ControllerStateError("async controller closed or commit in progress")

    async def _rollout_one_group(self, *args, **kwargs):
        return await asyncio.wait_for(super()._rollout_one_group(*args, **kwargs), self._timeout)

    async def submit_step(self, samples: Sequence[Sample], *, include_groups: bool = False) -> int:
        self._check_idle()
        if self.in_flight_count >= self.config.effective_window:
            raise ControllerStateError("async window full")
        batch = self._validate_samples(samples)
        sample_ids = [sample.sample_id for sample in batch]
        serial = self._step_serial + 1
        interrupted = self._interrupted_by_serial.get(serial)
        if interrupted is not None and interrupted["sample_ids"] != sample_ids:
            raise ControllerStateError("interrupted batch sample ids do not match replay")

        async def timed_rollout():
            started = time.monotonic()
            groups = await self._rollout_groups(batch, serial=serial)
            return groups, (started, time.monotonic())

        task = asyncio.create_task(timed_rollout())
        self._step_serial = serial
        self._queue.append(_Batch(serial, self._version, batch, task, include_groups))
        return serial

    async def _persist_barrier(self, state, *, optimizer_updated, force=False):
        snapshot = {
            "committed_batch_serial": state["step_serial"],
            "in_flight": [b.snapshot() for b in self._queue if b.batch_serial != state["step_serial"]],
        }
        return await super()._persist_barrier(
            {**state, "async_state": snapshot}, optimizer_updated=optimizer_updated, force=force
        )

    def _classify(self, groups):
        if self._drop:
            slots = sum(len(g.rollouts) for g in groups)
            return _BatchSelection((), 0, slots, {"stale_policy": slots})
        return super()._classify(groups)

    async def _train_admitted(self, admitted):
        result = await super()._train_admitted(admitted)
        # Completed tasks retain FIFO positions until their own durable commit.
        try:
            await asyncio.gather(*(b.task for b in self._queue))
        except Exception as exc:
            # The base transaction cannot see the trainer reply when this
            # coroutine raises. Preserve it until the failed head is assembled.
            self._drain_failure = exc, result
            raise
        return result

    async def commit_next(self, *, force_checkpoint: bool = False, timeout: float | None = None) -> StepResult | None:
        self._check_idle()
        if not self._queue:
            return None
        self._owner = asyncio.current_task()
        batch = self._queue[0]
        try:
            done, _ = await asyncio.wait([batch.task], timeout=timeout)
            if not done:
                return None
            groups, rollout_window = batch.task.result()
            age = self._version - batch.behavior_version
            if age < 0 or any(r.policy_version != batch.behavior_version for g in groups for r in g.rollouts):
                raise ControllerStateError("rollout behavior version mismatch")
            stale = age > self.config.max_policy_age
            if stale and self.config.stale_policy == "wait":
                raise ControllerStateError("policy age exceeded wait admission bound")
            self._drop = stale and self.config.stale_policy == "drop"
            self._committing_batch_serial = batch.batch_serial
            result = await self._commit_groups(
                groups, num_new_samples=len(batch.samples), include_groups=batch.include_groups,
                rollout_window=rollout_window,
                force_checkpoint=force_checkpoint,
            )
            if self._drain_failure is not None:
                cause, (trained, metrics) = self._drain_failure
                raise AsyncDrainError(
                    replace(result, policy_age=age, trained_version=trained, training_metrics=metrics)
                ) from cause
            if result.state is RunState.FAILED:
                await self.aclose()
                return replace(result, policy_age=age)
            self._queue.popleft()
            if self._drop:
                result = replace(
                    result,
                    training_metrics={
                        "async/dropped_stale_batches": 1,
                        "async/dropped_stale_rollouts": result.excluded,
                    },
                )
            return AsyncStepResult(
                **{f.name: getattr(result, f.name) for f in fields(StepResult) if f.name != "policy_age"},
                policy_age=age,
                dropped_stale=self._drop,
            )
        except BaseException as exc:
            self._failed = True
            await self.aclose()
            # A worker may now reject a mismatched sibling before the FIFO
            # version check. Preserve the async API and the worker's cause.
            if isinstance(exc, RolloutPolicyError):
                raise ControllerStateError(str(exc)) from exc
            raise
        finally:
            self._owner = None
            self._drain_failure = None
            self._drop = False
            self._committing_batch_serial = None

    async def aclose(self, timeout_seconds: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        tasks = [b.task for b in self._queue]
        self._queue.clear()
        if self._owner is not None and self._owner is not asyncio.current_task():
            tasks.append(self._owner)
        for task in tasks:
            task.cancel()
        if tasks:
            drain = asyncio.gather(*tasks, return_exceptions=True)
            _, pending = await asyncio.wait([drain], timeout=timeout_seconds)
            if pending:
                drain.cancel()
                raise TimeoutError("async controller drain exceeded shutdown budget")
