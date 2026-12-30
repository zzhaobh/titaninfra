"""Bounded asynchronous rollout over the disjoint training transaction."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING

from titaninfra.config import AsyncConfig, GRPOConfig, ScheduleMode
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.scheduling.adaptive_dispatch import AdaptiveDispatch
from titaninfra.rl.scheduling.controller import (
    ControllerStateError,
    RunState,
    StepResult,
    SyncController,
    _attach_rollout_evidence,
    _BatchSelection,
    _preserve_step_failure,
    _record_rewards,
)
from titaninfra.rl.scheduling.early_dispatch import EarlyDispatch
from titaninfra.rl.scheduling.group_buffer import GroupBuffer, GroupIdentity, GroupSlot, close_cursor
from titaninfra.rl.scheduling.stream_commit import restore_async_group_state
from titaninfra.rl.types import RolloutGroup, RolloutStatus, Sample

if TYPE_CHECKING:
    from titaninfra.rl.scheduling._event_loop_lag import _EventLoopLag


@dataclass(frozen=True, slots=True)
class AsyncStepResult(StepResult):
    dropped_stale: bool = False
    source_positions: tuple[int, ...] = ()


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


@dataclass(frozen=True, slots=True)
class _ScoredGroup:
    identity: GroupIdentity
    group: RolloutGroup
    selection: _BatchSelection
    window: tuple[float, float]
    include_group: bool

    def snapshot(self) -> dict:
        return {
            **self.identity.snapshot(),
            "completed_at": self.window[1],
            "siblings": [
                {
                    "status": rollout.status.value,
                    "behavior_version": rollout.policy_version,
                    "request_ids": [turn.completion.request_id for turn in rollout.turns],
                    "sampling_seeds": [turn.completion.sampling_seed for turn in rollout.turns],
                }
                for rollout in self.group.rollouts
            ],
        }


@dataclass(slots=True)
class _GroupRollout:
    task: asyncio.Task[_ScoredGroup]
    replay: bool
    launch_ready: asyncio.Event | None = None
    checkpoint_reservation: bool = False
    started_at: float | None = None
    finished_at: float | None = None


@dataclass(slots=True)
class _GroupMode:
    buffer: GroupBuffer[_ScoredGroup]
    semaphore: asyncio.Semaphore
    run_attempt: str
    next_position: int
    consumed_positions: dict[int, str]
    interrupted: dict[int, GroupIdentity]
    launch_limit: int
    launch_waiters: deque[asyncio.Event] = field(default_factory=deque)
    rollouts: dict[int, _GroupRollout] = field(default_factory=dict)
    publication_gate: asyncio.Event = field(default_factory=asyncio.Event)
    prefetch_version: int | None = None
    selected: list[_ScoredGroup] = field(default_factory=list)
    rejected: list[_ScoredGroup] = field(default_factory=list)
    excluded_by_reason: dict[str, int] = field(default_factory=dict)
    stale_count: int = 0
    stale_tokens: int = 0
    bypasses: int = 0
    publication_metrics: dict = field(default_factory=dict)
    input_sealed: bool = False
    selection: _BatchSelection | None = None
    candidate_positions: dict[int, str] | None = None
    committing_positions: tuple[int, ...] = ()

    def waiting_for_checkpoint(self) -> list[int]:
        return [
            position for position, rollout in self.rollouts.items()
            if rollout.checkpoint_reservation and rollout.launch_ready is not None
            and not rollout.launch_ready.is_set()
        ]

    def reserve_launch(self, *, replay: bool, for_checkpoint: bool) -> asyncio.Event | None:
        # A checkpoint reservation waits even if ordinary lookahead has room.
        # Replays already own their behavior policy, including a restored
        # pending prefix larger than the current launch limit.
        if replay or (not for_checkpoint and self.buffer.capacity - self.buffer.available <= self.launch_limit):
            return None
        ready = asyncio.Event()
        self.launch_waiters.append(ready)
        return ready

    def release_group(self, position: int) -> None:
        self.buffer.release(position)
        reserved = self.buffer.capacity - self.buffer.available - len(self.launch_waiters)
        if self.launch_waiters and reserved < self.launch_limit:
            self.launch_waiters.popleft().set()


class AsyncController(SyncController):
    def __init__(
        self, *args, config: AsyncConfig, initial_state=None, rollout_timeout: float | None = None,
        group_run_attempt: str | None = None, monitor_event_loop_lag: bool = False, **kwargs,
    ):
        super().__init__(*args, initial_state=initial_state, **kwargs)
        if self._schedule is not ScheduleMode.STATIC_DISJOINT:
            raise ControllerStateError("AsyncConfig requires static_disjoint")
        config.validate_algorithm(self._algorithm)
        self.config = config
        self._timeout = rollout_timeout
        self._queue: deque[_Batch] = deque()
        self._closed = False
        self._monitor_event_loop_lag = monitor_event_loop_lag
        self._event_loop_lag: _EventLoopLag | None = None
        self._owner = None
        self._drop = False
        self._drain_failure = None
        saved = (initial_state or {}).get("async_state", {})
        if saved.get("committed_batch_serial", self._step_serial) != self._step_serial:
            raise ControllerStateError("async checkpoint serial mismatch")
        self.interrupted = list(saved.get("in_flight", []))
        self._interrupted_by_serial = {entry["batch_serial"]: entry for entry in self.interrupted}
        self.interrupted = list(self._interrupted_by_serial.values())
        self._group_mode: _GroupMode | None = None
        group_state = (initial_state or {}).get("async_group_state")
        if config.group_mode:
            if not isinstance(self._algorithm, GRPOConfig):
                raise ControllerStateError("async group mode requires GRPO")
            if self.interrupted:
                raise ControllerStateError("cannot restore legacy async batches into group mode")
            self._group_mode = self._restore_group_mode(group_state, group_run_attempt)
        elif group_state is not None:
            raise ControllerStateError("cannot restore async group state into legacy batch mode")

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
        if evaluation_prompts is not None and self.in_flight_count:
            raise ControllerStateError("global evaluation requires an empty async rollout queue")
        return await super().freeze_step(
            samples, include_groups=include_groups, request_seed=request_seed, evaluation_prompts=evaluation_prompts
        )

    @property
    def in_flight_count(self) -> int:
        if self._group_mode is not None:
            buffer = self._group_mode.buffer
            return buffer.capacity - buffer.available
        return len(self._queue)

    @property
    def available_group_slots(self) -> int:
        mode = self._require_group_mode()
        return 0 if self._closed or mode.input_sealed else mode.buffer.available

    def _require_group_mode(self) -> _GroupMode:
        if self._group_mode is None:
            raise ControllerStateError("async group mode is disabled")
        return self._group_mode

    def _restore_group_mode(self, state: Mapping | None, run_attempt: str | None) -> _GroupMode:
        prompts = self._algorithm.num_prompts_per_step
        batches = self.config.windowed_fifo_batches
        consumed, interrupted = restore_async_group_state(
            state, cursor=self._data_cursor, policy_version=self._version,
        )
        mode = _GroupMode(
            GroupBuffer(prompts * self.config.effective_window, None if batches is None else prompts * batches),
            asyncio.Semaphore(self._max_concurrent_rollout_groups),
            run_attempt or "local",
            self._data_cursor,
            consumed,
            interrupted,
            self.config.group_launch_limit(prompts),
        )
        mode.publication_gate.set()
        return mode

    async def submit_group(
        self, sample: Sample, *, include_groups: bool = False, reserve_for_checkpoint: bool = False,
    ) -> int:
        self._check_idle()
        mode = self._require_group_mode()
        if not self.available_group_slots:
            raise ControllerStateError("async group buffer full or input sealed")
        if not isinstance(sample, Sample):
            raise TypeError("async group input must be a Sample")
        # Saved reservations form a suffix after exactly one target's worth
        # of ordinary work. Reject a mixed buffer before the optimizer runs.
        if reserve_for_checkpoint or (self.config.checkpoint_prefetch_groups and mode.launch_waiters):
            target = self._algorithm.num_prompts_per_step
            reserved = len(mode.waiting_for_checkpoint())
            limit = target + self.config.checkpoint_prefetch_groups
            if reserve_for_checkpoint and not target <= self.in_flight_count < limit:
                raise ControllerStateError("checkpoint reservation outside the configured spare group budget")
            if (reserve_for_checkpoint and self.in_flight_count - reserved != target) or (
                not reserve_for_checkpoint and reserved
            ):
                raise ControllerStateError("cannot mix ordinary lookahead and checkpoint reservations")
        position = mode.next_position
        while position in mode.consumed_positions:
            position += 1
        group_id = f"g1-{position}"
        interrupted = mode.interrupted.get(position)
        if interrupted is not None and (interrupted.sample_id, interrupted.group_id) != (sample.sample_id, group_id):
            raise ControllerStateError("interrupted async group identity does not match replay")
        identity = interrupted or GroupIdentity(mode.run_attempt, position, sample.sample_id, self._version, group_id)
        self._start_event_loop_lag()
        slot = mode.buffer.acquire(identity)
        replay = interrupted is not None
        launch_ready = mode.reserve_launch(replay=replay, for_checkpoint=reserve_for_checkpoint)
        task = asyncio.create_task(self._score_group(slot, sample, include_groups))
        mode.rollouts[position] = _GroupRollout(
            task, replay=replay, launch_ready=launch_ready, checkpoint_reservation=reserve_for_checkpoint,
        )
        mode.interrupted.pop(position, None)
        mode.next_position = position + 1
        return position

    async def _score_group(
        self, slot: GroupSlot[_ScoredGroup], sample: Sample, include_group: bool,
    ) -> _ScoredGroup:
        mode = self._require_group_mode()
        rollout = mode.rollouts[slot.identity.position]
        if rollout.launch_ready is not None:
            await rollout.launch_ready.wait()
        while True:
            if not rollout.replay:
                await mode.publication_gate.wait()
            async with mode.semaphore:
                if not rollout.replay:
                    if not mode.publication_gate.is_set():
                        continue
                    version = self._version if mode.prefetch_version is None else mode.prefetch_version
                    slot.identity = replace(slot.identity, behavior_version=version)
                identity = slot.identity
                started = rollout.started_at = time.monotonic()
                try:
                    group = await self._rollout_one_group(
                        sample, identity.group_id, self._algorithm.group_size, identity.behavior_version,
                    )
                finally:
                    rollout.finished_at = time.monotonic()
                break
        selection = super()._classify((group,))
        scored = _ScoredGroup(identity, group, selection, (started, time.monotonic()), include_group)
        slot.settled = scored
        return scored

    async def seal_group_input(self) -> None:
        self._check_idle()
        mode = self._require_group_mode()
        if mode.interrupted:
            raise ControllerStateError("async input exhausted before replaying pending group identities")
        mode.input_sealed = True

    def _check_idle(self):
        self._ensure_usable()
        if self._closed or self._owner is not None:
            raise ControllerStateError("async controller closed or commit in progress")

    async def _rollout_one_group(self, *args, **kwargs):
        return await asyncio.wait_for(super()._rollout_one_group(*args, **kwargs), self._timeout)

    async def submit_step(self, samples: Sequence[Sample], *, include_groups: bool = False) -> int:
        self._check_idle()
        if self._group_mode is not None:
            raise ControllerStateError("use submit_group in async group mode")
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

        self._start_event_loop_lag()
        task = asyncio.create_task(timed_rollout())
        self._step_serial = serial
        self._queue.append(_Batch(serial, self._version, batch, task, include_groups))
        return serial

    def _start_event_loop_lag(self) -> None:
        if self._monitor_event_loop_lag and self._event_loop_lag is None:
            from titaninfra.rl.scheduling._event_loop_lag import _EventLoopLag

            self._event_loop_lag = _EventLoopLag()

    def _with_event_loop_lag[T: StepResult](self, result: T) -> T:
        if self._event_loop_lag is None:
            return result
        return replace(result, training_metrics={
            **(result.training_metrics or {}),
            **self._event_loop_lag.flush(),
        })

    async def _persist_barrier(self, state, *, optimizer_updated, force=False):
        mode = self._group_mode
        if mode is not None:
            assert mode.candidate_positions is not None
            if optimizer_updated:
                mode.publication_metrics["async/publication_verified_at"] = time.monotonic()
            pending = [
                self._checkpoint_group(slot, mode, state["policy_version"], optimizer_updated)
                for slot in mode.buffer.slots
                if slot.identity.position not in mode.committing_positions
            ]
            pending.extend(identity.snapshot() for identity in mode.interrupted.values())
            snapshot = {
                "consumed_positions": {
                    str(position): sample for position, sample in sorted(mode.candidate_positions.items())
                },
                "pending_groups": pending,
            }
            # Freeze the source partition before exposing the verified policy.
            # The owner still holds the commit through the whole save, so no
            # selection, backward or cursor advance can race the sidecar.
            if optimizer_updated and self.config.checkpoint_prefetch_groups:
                self._start_checkpoint_prefetch(mode, state["policy_version"])
            try:
                return await super()._persist_barrier(
                    {**state, "async_group_state": snapshot}, optimizer_updated=optimizer_updated, force=force
                )
            finally:
                if mode.prefetch_version is not None:
                    mode.publication_gate.clear()
                    mode.prefetch_version = None
        snapshot = {
            "committed_batch_serial": state["step_serial"],
            "in_flight": [b.snapshot() for b in self._queue if b.batch_serial != state["step_serial"]],
        }
        return await super()._persist_barrier(
            {**state, "async_state": snapshot}, optimizer_updated=optimizer_updated, force=force
        )

    @staticmethod
    def _start_checkpoint_prefetch(mode: _GroupMode, version: int) -> None:
        waiting = mode.waiting_for_checkpoint()
        if not waiting:
            return
        if len(waiting) != len(mode.rollouts) or len(waiting) != len(mode.launch_waiters) or mode.interrupted:
            raise ControllerStateError("checkpoint prefetch requires a fully drained old policy")
        mode.publication_metrics["async/checkpoint_prefetch_positions"] = waiting
        mode.prefetch_version = version
        mode.publication_gate.set()
        while mode.launch_waiters:
            mode.launch_waiters.popleft().set()

    @staticmethod
    def _checkpoint_group(slot: GroupSlot[_ScoredGroup], mode: _GroupMode, version: int, updated: bool) -> dict:
        if slot.settled is not None:
            return slot.settled.snapshot()
        rollout = mode.rollouts[slot.identity.position]
        identity = slot.identity
        if updated and rollout.started_at is None and not rollout.replay:
            identity = replace(identity, behavior_version=version)
        return identity.snapshot()

    def _classify(self, groups):
        if self._group_mode is not None and self._group_mode.selection is not None:
            return self._group_mode.selection
        if self._drop:
            return self._reject_selection(groups, "stale_policy")
        return super()._classify(groups)

    def _reject_selection(self, groups: Sequence[RolloutGroup], reason: str) -> _BatchSelection:
        slots = sum(len(group.rollouts) for group in groups)
        return _BatchSelection(
            (), 0, slots, {reason: slots},
            lance_rejections=tuple((reason,) * len(g.rollouts) for g in groups) if self._lance_admission else None,
        )

    async def _train_admitted(self, admitted):
        mode = self._group_mode
        train_started = time.monotonic()
        dispatch = self._early_dispatch
        result = await super()._train_admitted(admitted)
        # The generator swaps weights in place. Finish already bound requests before the swap.
        # Completed tasks retain FIFO positions until their own durable commit.
        try:
            if mode is None:
                await asyncio.gather(*(b.task for b in self._queue))
            else:
                await self._drain_group_rollouts(mode, train_started, dispatch)
        except Exception as exc:
            # The base transaction cannot see the trainer reply when this
            # coroutine raises. Preserve it until the failed head is assembled.
            self._drain_failure = exc, result
            raise
        return result

    async def _drain_group_rollouts(
        self, mode: _GroupMode, train_started: float, dispatch: EarlyDispatch | None,
    ) -> None:
        # Run-to-completion for anything that can still issue an old-policy
        # request. Unstarted prompts can stay queued until verified publication.
        mode.publication_gate.clear()
        barrier_started = time.monotonic()
        drain = []
        deferred_positions = []
        for position, rollout in mode.rollouts.items():
            if rollout.task.done() or rollout.started_at is not None or rollout.replay:
                drain.append(rollout)
            else:
                deferred_positions.append(position)
        outstanding = sum(not item.task.done() for item in drain)
        metrics = mode.publication_metrics
        metrics.update({
            "async/publication_barrier_started_at": barrier_started,
            "async/publication_blocking_groups": outstanding,
            "async/publication_deferred_groups": len(deferred_positions),
            "async/publication_deferred_positions": deferred_positions,
        })
        try:
            # Check settled failures and newly returned infrastructure errors
            # without waiting for stragglers. Failure cleanup owns cancellation.
            for completed in asyncio.as_completed([item.task for item in drain]):
                scored = await completed
                if any(rollout.status is RolloutStatus.ERROR_INFRA for rollout in scored.group.rollouts):
                    raise ControllerStateError(f"rollout infrastructure failure in {scored.identity.group_id}")
        finally:
            drained_at = time.monotonic()
            intervals = [(train_started, barrier_started)]
            if dispatch is not None:
                intervals[:0] = [
                    (start, min(end, train_started))
                    for start, end in dispatch.backward_intervals if start < train_started
                ]
            # Count overlap per group from driver-side rollout RPC boundaries.
            metrics["async/rollout_training_group_seconds"] = sum(
                max(0.0, min(end, item.finished_at or barrier_started) - max(start, item.started_at))
                for item in drain if item.started_at is not None
                for start, end in intervals
            )
            metrics["async/rollout_drain_finished_at"] = drained_at
            metrics["async/rollout_drain_seconds"] = drained_at - barrier_started if outstanding else 0.0

    async def commit_next(
        self, *, force_checkpoint: bool = False, timeout: float | None = None,
        wait_for_group_progress: bool = False,
    ) -> StepResult | None:
        self._check_idle()
        if self._group_mode is not None:
            return await self._commit_next_groups(
                self._group_mode, force_checkpoint=force_checkpoint, timeout=timeout,
                wait_for_progress=wait_for_group_progress,
            )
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
                cause, (trained, metrics, _) = self._drain_failure
                failed = replace(result, policy_age=age, trained_version=trained, training_metrics=metrics)
                raise AsyncDrainError(self._with_event_loop_lag(failed)) from cause
            if result.state is RunState.FAILED:
                failed = self._with_event_loop_lag(replace(result, policy_age=age))
                await self._close_after_failure(failed.error)
                return failed
            self._queue.popleft()
            if self._drop:
                result = replace(
                    result,
                    training_metrics={
                        "async/dropped_stale_batches": 1,
                        "async/dropped_stale_rollouts": result.excluded,
                    },
                )
            result = self._with_event_loop_lag(result)
            return AsyncStepResult(
                **{f.name: getattr(result, f.name) for f in fields(StepResult) if f.name != "policy_age"},
                policy_age=age,
                dropped_stale=self._drop,
            )
        except BaseException as exc:
            self._failed = True
            await self._close_after_failure(exc)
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

    def _consume_ready_groups(self, mode: _GroupMode) -> StepResult | None:
        previous = len(mode.selected)
        dispatch = self._early_dispatch
        for rollout in mode.rollouts.values():
            if rollout.task.done():
                scored = rollout.task.result()
                failure = self._infra_failure(
                    (scored.group,), include_groups=scored.include_group, abort_on_partial=True,
                )
                if failure is not None:
                    return AsyncStepResult(
                        **{item.name: getattr(failure, item.name) for item in fields(StepResult)},
                        source_positions=(scored.identity.position,),
                    )
        while (
            len(mode.selected) < self._algorithm.num_prompts_per_step
            and len(mode.rejected) < mode.buffer.capacity
        ):
            ready = mode.buffer.select()
            if ready is None:
                break
            slot, bypass = ready
            scored = slot.settled
            assert scored is not None
            mode.rollouts.pop(scored.identity.position)
            mode.bypasses += bypass
            if slot.policy_age(self._version) > self.config.max_policy_age:
                self._reject_group(mode, scored, "stale_policy")
                mode.stale_count += 1
                mode.stale_tokens += sum(
                    len(turn.completion.token_ids)
                    for rollout in scored.group.rollouts
                    for turn in rollout.turns
                )
            elif scored.selection.admitted:
                mode.selected.append(scored)
                if dispatch is not None and not isinstance(dispatch, AdaptiveDispatch):
                    dispatch.offer(
                        tuple(group.selection.admitted[0] for group in mode.selected),
                    )
            else:
                self._reject_group(mode, scored)
        if isinstance(dispatch, AdaptiveDispatch) and len(mode.selected) > previous:
            # Include the entire already-ready FIFO prefix in one decision.
            dispatch.offer(tuple(group.selection.admitted[0] for group in mode.selected))
        return None

    def _reject_group(self, mode: _GroupMode, scored: _ScoredGroup, reason: str | None = None) -> None:
        reasons = scored.selection.excluded_by_reason if reason is None else {reason: len(scored.group.rollouts)}
        for name, count in reasons.items():
            mode.excluded_by_reason[name] = mode.excluded_by_reason.get(name, 0) + count
        if reason is not None and self._lance_admission:
            # Staleness at consumption supersedes the earlier estimator decision.
            scored = replace(scored, selection=self._reject_selection((scored.group,), reason))
        mode.rejected.append(scored)
        mode.release_group(scored.identity.position)

    def _group_rejections(
        self, audited: Sequence[_ScoredGroup], *, exhausted: int = 0,
    ) -> tuple[tuple[str | None, ...], ...] | None:
        if not self._lance_admission:
            return None
        rows: list[tuple[str | None, ...]] = []
        for index, scored in enumerate(audited):
            if index < exhausted:
                rows.append(("input_exhausted",) * len(scored.group.rollouts))
            else:
                assert scored.selection.lance_rejections is not None
                rows.append(scored.selection.lance_rejections[0])
        return tuple(rows)

    async def _commit_next_groups(
        self, mode: _GroupMode, *, force_checkpoint: bool, timeout: float | None, wait_for_progress: bool,
    ) -> StepResult | None:
        self._owner = asyncio.current_task()
        deadline = None if timeout is None else time.monotonic() + timeout
        waited = False
        try:
            while True:
                rejected_before = len(mode.rejected)
                failure = self._consume_ready_groups(mode)
                if failure is not None:
                    failure = self._with_event_loop_lag(failure)
                    await self._close_after_failure(failure.error)
                    return failure
                if len(mode.selected) == self._algorithm.num_prompts_per_step:
                    break
                # Bound the audit backlog while allowing a partial eligible prefix to retain its slots.
                if len(mode.rejected) >= mode.buffer.capacity:
                    break
                if mode.input_sealed and not mode.rollouts:
                    return await self._finish_partial_groups(mode)
                # A rejection already released quota for a replacement. Selected
                # groups keep their slots until commit, so they do not wake admission.
                released = len(mode.rejected) > rejected_before
                if self.available_group_slots and (not wait_for_progress or waited or released):
                    return None
                pending = [item.task for item in mode.rollouts.values() if not item.task.done()]
                if not pending:
                    if self.available_group_slots:
                        return None
                    raise ControllerStateError("full async group buffer cannot make forward progress")
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                done, _ = await asyncio.wait(pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
                waited = True
                if not done:
                    return None
            if not mode.selected and not mode.rejected:
                return None
            return await self._commit_group_selection(mode, force_checkpoint=force_checkpoint)
        except BaseException as exc:
            self._failed = True
            await self._close_after_failure(exc)
            if isinstance(exc, RolloutPolicyError):
                raise ControllerStateError(str(exc)) from exc
            raise
        finally:
            self._owner = None
            self._drain_failure = None

    async def _finish_partial_groups(self, mode: _GroupMode) -> AsyncStepResult | None:
        audited = (*mode.selected, *mode.rejected)
        if not audited:
            return None
        groups = tuple(scored.group for scored in audited)
        unfinished = sum(len(scored.group.rollouts) for scored in mode.selected)
        result = AsyncStepResult(
            RunState.FAILED, self._version, 0, sum(len(group.rollouts) for group in groups), 0, False,
            f"async group input exhausted with {len(mode.selected)} of "
            f"{self._algorithm.num_prompts_per_step} eligible groups",
            _record_rewards(groups),
            source_positions=tuple(scored.identity.position for scored in audited),
            dropped_stale=mode.stale_count > 0,
        )
        failure = _attach_rollout_evidence(
            result, groups, include_groups=any(scored.include_group for scored in audited),
            excluded_by_reason={**mode.excluded_by_reason, "input_exhausted": unfinished},
            lance_admitted=() if self._lance_admission else None,
            lance_rejections=self._group_rejections(audited, exhausted=len(mode.selected)),
        )
        assert isinstance(failure, AsyncStepResult)
        failure = self._with_event_loop_lag(failure)
        self._failed = True
        await self._close_after_failure(failure.error)
        return failure

    async def _commit_group_selection(self, mode: _GroupMode, *, force_checkpoint: bool) -> AsyncStepResult:
        selected = mode.selected if len(mode.selected) == self._algorithm.num_prompts_per_step else []
        audited = (*selected, *mode.rejected)
        positions = tuple(group.identity.position for group in audited)
        decisions = tuple(group.identity for group in audited)
        cursor, mode.candidate_positions = close_cursor(self._data_cursor, mode.consumed_positions, decisions)
        accepted = sum(group.selection.accepted for group in selected)
        excluded = sum(len(group.group.rollouts) for group in audited) - accepted
        reasons = dict(mode.excluded_by_reason)
        for scored in selected:
            for reason, count in scored.selection.excluded_by_reason.items():
                reasons[reason] = reasons.get(reason, 0) + count
        # Recompute batch length diagnostics only when configured. The
        # admitted advantages are the ones frozen at initial classification.
        length_metrics: dict[str, int | float] = {}
        if isinstance(self._algorithm, GRPOConfig) and self._algorithm.length_penalty is not None:
            scored_groups = tuple(group.group for group in audited)
            length_metrics = super()._classify(scored_groups).length_metrics
        mode.selection = _BatchSelection(
            tuple(scored.selection.admitted[0] for scored in selected),
            accepted, excluded, reasons, length_metrics,
            lance_rejections=self._group_rejections(audited),
        )
        mode.committing_positions = positions
        policy_ages = [self._version - scored.identity.behavior_version for scored in selected]
        selected_count = len(selected)
        self._step_serial += 1
        try:
            result = await self._commit_groups(
                tuple(group.group for group in audited),
                num_new_samples=cursor - self._data_cursor,
                force_checkpoint=force_checkpoint,
                include_groups=any(group.include_group for group in audited),
                rollout_window=(min(group.window[0] for group in audited), max(group.window[1] for group in audited)),
            )
        finally:
            mode.selection = None
            mode.committing_positions = ()
        if "async/publication_barrier_started_at" in mode.publication_metrics:
            mode.publication_metrics["async/publication_barrier_finished_at"] = time.monotonic()
            mode.publication_metrics["async/publication_admission_reopened"] = result.state is RunState.COMMITTED
        age = max(policy_ages, default=None)
        metrics = {
            **(result.training_metrics or {}),
            "async/group_capacity": mode.buffer.capacity,
            "async/group_launch_limit": mode.launch_limit,
            "async/selection_span": mode.buffer.selection_span,
            "async/attempted_groups": len(audited),
            "async/rollout_drain_seconds": 0.0,
            **mode.publication_metrics,
            "async/selected_groups": selected_count,
            "async/selected_group_ids": [group.identity.group_id for group in selected],
            "async/group_bypasses": mode.bypasses,
            "async/dropped_stale_groups": mode.stale_count,
            "async/dropped_stale_tokens": mode.stale_tokens,
        }
        for version_age in set(policy_ages):
            metrics[f"async/age_{version_age}_groups"] = policy_ages.count(version_age)
        result = replace(result, policy_age=age, training_metrics=metrics)
        drain_failure = self._drain_failure
        if drain_failure is not None:
            _, (trained, training_metrics, _) = drain_failure
            result = replace(
                result, trained_version=trained, training_metrics={**metrics, **(training_metrics or {})},
            )
        result = self._with_event_loop_lag(result)
        if result.state is RunState.FAILED:
            await self._close_after_failure(result.error)
        else:
            for scored in selected:
                mode.release_group(scored.identity.position)
            assert mode.candidate_positions is not None
            mode.consumed_positions = mode.candidate_positions
            mode.publication_gate.set()
        selected.clear()
        mode.rejected.clear()
        mode.excluded_by_reason.clear()
        mode.bypasses = mode.stale_count = mode.stale_tokens = 0
        mode.publication_metrics.clear()
        mode.candidate_positions = None
        group_result = AsyncStepResult(
            **{item.name: getattr(result, item.name) for item in fields(StepResult)},
            source_positions=positions,
            dropped_stale=metrics["async/dropped_stale_groups"] > 0,
        )
        if drain_failure is not None:
            raise AsyncDrainError(group_result) from drain_failure[0]
        return group_result

    async def _close_after_failure(self, failure: BaseException | str | None) -> None:
        with _preserve_step_failure(failure, "Async controller shutdown"):
            await self.aclose()

    async def aclose(self, timeout_seconds: float = 5.0) -> None:
        if self._closed:
            return
        self._closed = True
        tasks = [b.task for b in self._queue]
        self._queue.clear()
        mode = self._group_mode
        if mode is not None:
            tasks.extend(item.task for item in mode.rollouts.values())
            mode.rollouts.clear()
            mode.launch_waiters.clear()
            for slot in mode.buffer.slots:
                mode.buffer.release(slot.identity.position)
            mode.selected.clear()
            mode.rejected.clear()
        if self._owner is not None and self._owner is not asyncio.current_task():
            tasks.append(self._owner)
        for task in tasks:
            task.cancel()
        if self._event_loop_lag is not None:
            tasks.append(self._event_loop_lag.cancel())
            self._event_loop_lag = None
        early_abort = asyncio.create_task(self._abort_early_dispatch()) if mode is not None else None
        if early_abort is not None:
            tasks.append(early_abort)
        if tasks:
            drain = asyncio.gather(*tasks, return_exceptions=True)
            _, pending = await asyncio.wait([drain], timeout=timeout_seconds)
            if pending:
                drain.cancel()
                raise TimeoutError("async controller drain exceeded shutdown budget")
        if early_abort is not None:
            early_abort.result()
