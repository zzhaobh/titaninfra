"""On-policy pipelined controller: bounded policy age 0 or 1 (age-1 Task 2).

A :class:`PipelinedController` reuses the synchronous transaction of
:class:`~titaninfra.rl.scheduling.controller.SyncController` but splits one step into
explicit ``prepare_step`` (group rollouts under the committed in-memory
version) and ``commit_prepared`` (the inherited weight-swap, verification
and probe transaction), with ``wait_checkpoint`` as the durable barrier
between a commit and its manifest record.

Age 0 (the default, the P3a schedule) overlaps only the previous commit's DCP
checkpoint save against the next batch's rollout: training never overlaps a
save, never runs under a stale policy and never starts before the previous
save finished.

Age 1 (the bounded off-policy extension) additionally overlaps exactly one
lookahead rollout with the current batch's optimizer update:
``commit_prepared`` accepts the next batch's samples, starts that prepare at
the train-start seam under the current pre-publish version, and drains it
before the base transaction's pause phase — no generation ever crosses into
the weight swap or runs under the newly published policy. The drained
lookahead rides the commit as ``PipelineCommit.next_prepared`` and is trained
one version later through the recipe's declared PPO-clip correction (the
correction lives in the unchanged shared loss; this controller adds no loss
code). A lookahead failure rides as ``PipelineCommit.next_error`` evidence
and never turns the current independently valid commit into a FAILED or
negative-reward sample; a vacuous step starts no lookahead and advances no
age.

Admission is bounded: one committing batch plus at most one lookahead, so at
most ``2 * num_prompts_per_step`` group slots exist — no second scheduler or
semaphore. ``prepare_step`` requires an open gate (no prepared batch, no
in-flight prepare, no committing batch, not failed, not closed). At commit
start the current batch is detached from the admission registry but keeps its
slot ownership through install/verify/probe; the lookahead (age 1 only) then
takes the registry slot at the train-start seam and holds it until its own
commit. One commit runs at a time: a second concurrent ``commit_prepared`` is
refused with a ``RuntimeError`` before the trainer, so a re-entrant caller can
never train the same batch twice.

Age is computed at consumption, before the trainer is invoked:
``age = pre_commit_version - batch.policy_version`` with every rollout
carrying the batch version. Ages 0 through ``max_policy_age`` are admitted; a
stale batch, a batch from the future or a non-uniform batch is a loud
``ValueError`` that latches the run — never a silent drop and never a
silently admitted update. The actual age is attached to the commit's
``StepResult`` as ``policy_age`` and, for an age-1 recipe, emitted as the
structured ``rl_pipeline event=commit ... age=<n>`` log line (the age-0 event
stream is unchanged).

Durability is deferred, never weakened. The subclass overrides only
``_persist_barrier``: for a real optimizer update it records the timing /
pre-commit evidence synchronously and schedules the base persistence RPC as a
task; the ``state`` mapping is the complete commit-time snapshot built by the
base ``_save_barrier`` (``step_serial``, cursor, totals and policy version
included), so the deferred RPC never reads live controller state. While a
commit transaction runs, ``_committing_batch_serial`` is pinned to the
committing batch's serial (cleared in the transaction's ``finally``), so the
lookahead prepare incrementing the live in-memory serial can never leak into
the committing batch's durable barrier. Vacuous steps keep the sync behavior
and persist their sidecar inline. The facade must await ``wait_checkpoint``
for the current commit before committing the next batch; as the hard backstop
of that ordering — never the primary mechanism — every ``commit_prepared``
also first awaits the previous deferred save itself, so training never
overlaps a save even under a misordered caller. ``wait_checkpoint`` returns
the commit's :class:`StepResult` only after the deferred save succeeded, and
it accepts only the exact commit object the controller issued for the pending
save: a forged :class:`PipelineCommit` reusing the same ``batch_serial`` is
rejected, never resolved against someone else's durability. A failed save is
reconstructed as FAILED at the pre-commit version with the real
training/rollout evidence preserved and the verification/probe claims dropped
(they never reached durability), the in-flight next prepare is cancelled and
drained, any admitted-but-uncommitted lookahead is discarded, and the
controller latches: no unrecoverable resume point is ever announced. A commit
whose transaction failed before the barrier has no deferred save and its
FAILED result is returned unchanged; the drained lookahead is discarded with
it. A failed prepare latches the run but never touches the previous commit's
pending durability.

The inherited synchronous entry points (``run_step``,
``commit_saved_groups``) refuse loudly with
:class:`~titaninfra.rl.scheduling.controller.ControllerStateError`: the pipeline is
driven only through prepare/commit/wait. The base transaction uses the
physical schedule selected by the recipe. Colocated sleep permits only
age zero because training and generation share devices.

``aclose(timeout_seconds)`` is the bounded teardown under one shared shutdown
deadline: it cancels and drains any in-flight prepare (public or lookahead)
*and* any in-flight commit (a commit parked on the previous save is cancelled
without destroying that save — the ordering barrier shields it), discards a
prepared but uncommitted batch (never persisted — a resume regenerates it
from the durable cursor, and an uncommitted lookahead never advanced it) and
awaits the remaining save within the budget left, cancelling it at the
deadline. Every cancel-and-drain waits at most the remaining budget (plus a
small fixed cancellation-delivery grace): a cancellation-resistant task is
logged and abandoned, never allowed to hang close. Mid-train cancellation
keeps the inherited latch semantics. No prepared task, in-flight save or slot
lease survives close.

Every phase transition is logged on this module's logger as
``rl_pipeline event=<name> batch=<serial> version=<version> ts_ns=<ns>`` with
``time.monotonic_ns()`` timestamps — ``prepare_start``/``prepare_done`` carry
the batch's rollout base version, ``train_start``/``train_end`` carry the
consumption (pre-commit) version, which for a lookahead batch sits one above
its rollout base, ``save_scheduled``/``save_done``/``gate_open`` carry the
newly committed version, and the age-1 recipe's ``commit`` event carries the
pre-commit base version plus the consumption-time ``age`` — so the Task 3
overlap verifier can reconstruct save/prepare/train windows without trusting
wall clocks.

These are pure asyncio semantics over the inherited service seams: no
Monarch, no vLLM, no torch.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from titaninfra.config import GRPOConfig, PPOConfig, ScheduleMode
from titaninfra.rl.scheduling.controller import (
    ControllerStateError,
    RunState,
    StepResult,
    SyncController,
    weight_swap_phases,
)
from titaninfra.rl.services.worker_logging import configure_worker_logging
from titaninfra.rl.types import RolloutGroup, Sample

__all__ = [
    "PreparedBatch",
    "PipelineCommit",
    "PipelinedController",
]

logger = logging.getLogger(__name__)

#: Fixed cancellation-delivery grace for close-time drains: after the shared
#: shutdown budget is exhausted, a cancelled task still gets this small bounded
#: window to actually process the cancellation before it is abandoned, so a
#: healthy task is never misreported as wedged while a resistant one can never
#: hang close.
_CANCEL_DRAIN_GRACE_SECONDS = 0.1

_SYNC_API_REFUSAL = (
    "PipelinedController does not run synchronous steps: drive the on-policy "
    "pipeline through prepare_step/commit_prepared/wait_checkpoint"
)


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _log_event(event: str, *, batch: int, version: int, ts_ns: int | None = None) -> None:
    logger.info(
        "rl_pipeline event=%s batch=%d version=%d ts_ns=%d",
        event,
        batch,
        version,
        time.monotonic_ns() if ts_ns is None else ts_ns,
    )


def _log_commit_event(*, batch: int, version: int, age: int) -> None:
    """The age-1 recipe's consumption record: base version plus actual age.

    Emitted only when ``max_policy_age == 1`` so the age-0 event stream stays
    byte-identical to the P3a contract the overlap verifier already consumes.
    """
    logger.info(
        "rl_pipeline event=commit batch=%d version=%d ts_ns=%d age=%d",
        batch,
        version,
        time.monotonic_ns(),
        age,
    )


@dataclass(frozen=True, slots=True)
class PreparedBatch:
    """One admitted-but-uncommitted rollout batch.

    ``policy_version`` is the single in-memory version the whole batch was
    rolled out under; ``batch_serial`` is the controller step serial the
    inherited rollout allocated; ``started_ns``/``finished_ns`` bracket the
    rollout phase with monotonic nanoseconds. The batch holds its admission
    slots until :meth:`PipelinedController.commit_prepared` finishes the
    install/verify/probe transaction.
    """

    samples: tuple[Sample, ...]
    groups: tuple[RolloutGroup, ...]
    policy_version: int
    batch_serial: int
    started_ns: int
    finished_ns: int


@dataclass(frozen=True, slots=True)
class PipelineCommit:
    """The commit-time record of one prepared batch.

    ``result`` is the inherited transaction's terminal record — on success
    already COMMITTED at the new version, with the DCP save still in flight —
    carrying the consumption-time ``policy_age`` computed before the trainer
    ran. ``pre_commit_version`` is the previous in-memory version before this
    commit; a failed deferred save is reconstructed as FAILED at exactly this
    version. ``save_started_ns`` is the monotonic timestamp at which the
    deferred save task was scheduled, or ``None`` when no save was deferred
    (a vacuous step, or a transaction that failed before the barrier).
    ``next_prepared`` is the drained age-1 lookahead batch, still admitted
    for its own commit (``None`` at age 0, for a vacuous step, when no
    lookahead was requested, after a lookahead failure or after a failed
    commit — a failed commit discards it rather than announcing it).
    ``next_error`` carries a lookahead prepare failure as evidence; it never
    invalidates this commit's own result. Both are trailing defaults so
    age-0 commit records are unchanged.
    """

    result: StepResult
    pre_commit_version: int
    batch_serial: int
    save_started_ns: int | None
    next_prepared: PreparedBatch | None = None
    next_error: BaseException | None = None


@dataclass(frozen=True, slots=True)
class _DeferredSave:
    """Controller-retained state of one scheduled DCP persistence RPC."""

    task: asyncio.Task
    batch_serial: int
    save_started_ns: int


class PipelinedController(SyncController):
    """On-policy pipeline over the synchronous transaction seams.

    ``schedule`` selects the synchronous weight-swap table.
    ``max_policy_age`` is the strict integer
    0 (default, P3a) or 1 (bounded lookahead); booleans, floats, strings and
    ``None`` are configuration errors, exactly like the typed schedule
    config. The runtime wires it from ``PipelinedConfig.max_policy_age``.
    """

    def __init__(
        self,
        rollout_service: Any,
        trainer_service: Any,
        generator_service: Any,
        algorithm: GRPOConfig | PPOConfig,
        *,
        initial_state: Mapping[str, Any] | None = None,
        max_concurrent_rollout_groups: int = 1,
        max_policy_age: int = 0,
        schedule: ScheduleMode = ScheduleMode.STATIC_DISJOINT,
        log_events: bool = True,
    ) -> None:
        # bool first: True is an int subclass, never a policy age; floats,
        # strings and None are rejected instead of coerced, mirroring the
        # strictness of PipelinedConfig.max_policy_age.
        if isinstance(max_policy_age, bool) or not isinstance(max_policy_age, int):
            raise TypeError(
                f"max_policy_age must be the integer 0 or 1, got {max_policy_age!r}"
            )
        if max_policy_age not in (0, 1):
            raise ValueError(f"max_policy_age must be 0 or 1, got {max_policy_age}")
        weight_swap_phases(schedule)
        if max_policy_age and schedule is ScheduleMode.COLOCATED_SLEEP:
            raise ValueError("colocated_sleep requires max_policy_age=0")
        super().__init__(
            rollout_service,
            trainer_service,
            generator_service,
            algorithm,
            initial_state=initial_state,
            max_concurrent_rollout_groups=max_concurrent_rollout_groups,
            schedule=schedule,
        )
        # The rl_pipeline event lines are the overlap verifier's evidence:
        # route them to the driver console exactly once, with the same
        # handler discipline as the router/environment/generator services
        # (an existing root/pytest handler setup is left untouched).
        self._log_events = log_events
        if log_events:
            configure_worker_logging(logger)
        self._max_policy_age = max_policy_age
        self._prepared: PreparedBatch | None = None
        self._prepared_include_groups = False
        self._prepare_task: asyncio.Task | None = None
        self._commit_task: asyncio.Task | None = None
        # The committing batch is detached from the admission registry for
        # the duration of its transaction; its slots stay owned here through
        # the probe, so at most one committing batch plus one lookahead (2P
        # group slots) exist at any moment.
        self._committing_batch: PreparedBatch | None = None
        self._committing_include_groups = False
        # The lookahead request of the in-flight commit (samples plus the
        # include_groups option) and the failure evidence drained from it.
        self._lookahead_request: tuple[list[Sample], bool] | None = None
        self._lookahead_error: BaseException | None = None
        self._pending_save: _DeferredSave | None = None
        # The exact PipelineCommit issued for the pending save: the
        # authoritative reference wait_checkpoint binds durability to, so a
        # caller-forged commit with a reused batch_serial is never accepted.
        self._pending_commit: PipelineCommit | None = None
        self._closed = False

    # ------------------------------------------------------------------
    # Forbidden synchronous entry points
    # ------------------------------------------------------------------

    def run_step(self, samples: Sequence[Sample], *, include_groups: bool = False) -> StepResult:
        raise ControllerStateError(_SYNC_API_REFUSAL)

    async def freeze_step(
        self,
        samples: Sequence[Sample],
        *,
        include_groups: bool = False,
        request_seed: int | None = None,
        evaluation_prompts: int | None = None,
    ) -> StepResult:
        self._ensure_open()
        if any(
            value is not None
            for value in (
                self._prepared,
                self._prepare_task,
                self._committing_batch,
                self._pending_save,
            )
        ):
            raise ControllerStateError(
                "freeze_step requires no prepared, in-flight, committing, or pending-save batch"
            )
        return await super().freeze_step(
            samples, include_groups=include_groups, request_seed=request_seed, evaluation_prompts=evaluation_prompts
        )

    def commit_saved_groups(self, groups: Sequence[RolloutGroup]) -> StepResult:
        raise ControllerStateError(_SYNC_API_REFUSAL)

    # ------------------------------------------------------------------
    # Prepare / commit / durable wait
    # ------------------------------------------------------------------

    async def prepare_step(
        self, samples: Sequence[Sample], *, include_groups: bool = False
    ) -> PreparedBatch:
        """Roll out one batch under the committed in-memory version.

        Requires an open admission gate: at most one prepared batch exists at
        a time — and never while a commit transaction holds its detached
        batch — and its slots are held until its commit's probe completes.
        ``include_groups`` is remembered for the commit and controls whether
        the commit's ``StepResult`` carries the raw rollout groups. A rollout
        failure latches the run and re-raises (the previous commit's pending
        durability is never touched). The synchronous rollout rules allow
        retry after cancellation only when the interrupted draw drained.
        """
        self._ensure_open()
        self._ensure_usable()
        sample_list = self._validate_draw_samples(samples)
        if (
            self._prepared is not None
            or self._prepare_task is not None
            or self._committing_batch is not None
        ):
            raise ControllerStateError(
                "pipelined controller admits one prepared batch at a time; "
                "commit the prepared batch before preparing the next"
            )
        return await self._prepare_batch(sample_list, include_groups)

    async def _prepare_batch(
        self, sample_list: list[Sample], include_groups: bool
    ) -> PreparedBatch:
        """Shared rollout core of the public prepare and the age-1 lookahead.

        The caller owns admission: the public :meth:`prepare_step` gates on an
        empty registry, while the lookahead is started by the in-flight
        commit at the train-start seam. Either way the running task is
        registered so a failed durable wait or aclose can cancel and drain it
        from another coroutine.
        """
        batch_serial = self._step_serial + 1
        version = self._version
        started_ns = time.monotonic_ns()
        if self._log_events:
            _log_event("prepare_start", batch=batch_serial, version=version, ts_ns=started_ns)
        self._prepare_task = asyncio.current_task()
        try:
            groups = await self._rollout_groups(sample_list)
        except asyncio.CancelledError:
            # The shared draw owner already decided whether a retry is safe.
            raise
        except (TypeError, ValueError):
            # Contract violations from the rollout seam are loud: latch and
            # re-raise, exactly like the synchronous controller.
            self._failed = True
            raise
        except Exception:
            logger.exception("pipelined prepare aborted during rollout; latching FAILED")
            self._failed = True
            raise
        finally:
            self._prepare_task = None
        finished_ns = time.monotonic_ns()
        batch = PreparedBatch(
            samples=tuple(sample_list),
            groups=tuple(groups),
            policy_version=version,
            batch_serial=batch_serial,
            started_ns=started_ns,
            finished_ns=finished_ns,
        )
        self._prepared = batch
        self._prepared_include_groups = include_groups
        if self._log_events:
            _log_event("prepare_done", batch=batch_serial, version=version, ts_ns=finished_ns)
        return batch

    async def commit_prepared(
        self, batch: PreparedBatch, *, force_checkpoint: bool = False, lookahead_samples: Sequence[Sample] | None = None
    ) -> PipelineCommit:
        """Commit the prepared batch through the inherited transaction.

        One commit runs at a time: a second concurrent ``commit_prepared`` is
        refused with a ``RuntimeError`` before the trainer, so a re-entrant
        caller can never train the same batch twice. The facade must await
        :meth:`wait_checkpoint` for the current commit before committing the
        next batch; as the hard backstop of that ordering, this method first
        awaits the previous commit's deferred save itself (a failed save
        latches and re-raises before any training).

        Before the trainer is invoked the consumption-time age
        ``pre_commit_version - batch.policy_version`` is computed and every
        rollout is asserted to carry the batch version: ages 0 through
        ``max_policy_age`` are admitted, anything else is a loud ``ValueError``
        that latches the run with zero trainer calls. The actual age is
        attached to the commit's ``StepResult`` as ``policy_age``.

        At commit start the batch is detached from the admission registry
        (its slots stay owned through install/verify/probe). With
        ``max_policy_age=1`` and ``lookahead_samples`` given — validated up
        front like any prepare's sample count — exactly one lookahead prepare
        starts at the train-start seam under the pre-publish version and is
        drained before the pause phase; the public path cannot create another
        prepare during that window. Age 0 rejects ``lookahead_samples``
        loudly before the transaction. The drained lookahead stays admitted
        as ``PipelineCommit.next_prepared`` until its own commit; a lookahead
        failure rides as ``PipelineCommit.next_error`` without invalidating
        this commit, and a failed commit discards the lookahead instead. A
        vacuous step never starts a lookahead and never advances the age.
        """
        self._ensure_open()
        self._ensure_usable()
        if not isinstance(batch, PreparedBatch):
            raise TypeError(
                f"commit_prepared expects a PreparedBatch, got {type(batch).__name__}"
            )
        if self._commit_task is not None:
            raise ControllerStateError(
                "a commit is already in flight; the pipelined controller "
                "commits one prepared batch at a time"
            )
        if self._prepared is None or batch is not self._prepared:
            raise ControllerStateError(
                "commit_prepared requires the currently prepared batch — the "
                "one returned by prepare_step; it was already committed or "
                "never prepared"
            )
        lookahead_request: tuple[list[Sample], bool] | None = None
        if lookahead_samples is not None:
            if self._max_policy_age == 0:
                raise ValueError(
                    "lookahead_samples requires max_policy_age=1: the age-0 "
                    "pipeline overlaps only the previous DCP save and admits "
                    "no lookahead rollout"
                )
            lookahead_request = (
                self._validate_samples(lookahead_samples),
                self._prepared_include_groups,
            )
        self._commit_task = asyncio.current_task()
        try:
            pre_commit_version = self._version
            await self._await_pending_save()
            age = self._admit_consumption_age(batch, pre_commit_version)
            # Detach the committing batch from the admission registry: its
            # slots stay owned through _committing_batch until the probe
            # completes, while the lookahead (age 1 only) takes the registry
            # slot at the train-start seam. The serial pin keeps the durable
            # barrier on this batch's serial even after the lookahead
            # increments the live in-memory serial.
            self._committing_batch = batch
            self._committing_include_groups = self._prepared_include_groups
            self._prepared = None
            self._prepared_include_groups = False
            self._committing_batch_serial = batch.batch_serial
            self._lookahead_request = lookahead_request
            self._lookahead_error = None
            try:
                result = await self._commit_groups(
                    batch.groups,
                    rollout_window=(batch.started_ns / 1e9, batch.finished_ns / 1e9),
                    num_new_samples=len(batch.samples),
                    include_groups=self._committing_include_groups,
                    force_checkpoint=force_checkpoint,
                )
            except BaseException:
                # A cancelled or raising transaction latches the run and can
                # never commit the drained lookahead: discard it immediately —
                # it was never persisted and never advanced the durable
                # cursor — instead of leaving residue until aclose.
                self._prepared = None
                self._prepared_include_groups = False
                raise
            finally:
                # The batch is consumed by the transaction attempt — committed,
                # failed or cancelled — and its slots never survive the commit.
                self._committing_batch = None
                self._committing_include_groups = False
                self._committing_batch_serial = None
                self._lookahead_request = None
            result = replace(result, policy_age=age)
            next_error = self._lookahead_error
            if result.state is RunState.COMMITTED:
                # The drained lookahead (None at age 0, for a vacuous step or
                # after a lookahead failure) stays admitted for its own
                # commit; nothing prepared ever enters the checkpoint.
                next_prepared = self._prepared
            else:
                # A failed commit latches the run: the uncommittable lookahead
                # is discarded, never announced and never persisted.
                next_prepared = None
                self._prepared = None
                self._prepared_include_groups = False
            if self._log_events and self._max_policy_age == 1:
                _log_commit_event(
                    batch=batch.batch_serial, version=pre_commit_version, age=age
                )
            pending = self._pending_save
            save_started_ns = (
                pending.save_started_ns
                if pending is not None and pending.batch_serial == batch.batch_serial
                else None
            )
            commit = PipelineCommit(
                result=result,
                pre_commit_version=pre_commit_version,
                batch_serial=batch.batch_serial,
                save_started_ns=save_started_ns,
                next_prepared=next_prepared,
                next_error=next_error,
            )
            if save_started_ns is not None:
                # Bind the deferred save to the commit object actually issued:
                # wait_checkpoint resolves durability by this identity, never
                # by a caller-supplied serial.
                self._pending_commit = commit
            if self._log_events and result.state is RunState.COMMITTED:
                _log_event("gate_open", batch=batch.batch_serial, version=self._version)
            return commit
        finally:
            self._commit_task = None

    async def wait_checkpoint(self, commit: PipelineCommit) -> StepResult:
        """Make one commit durable and only then return its result.

        Awaits the deferred save scheduled by the matching commit. Only the
        exact commit object issued by :meth:`commit_prepared` for the pending
        save is accepted — a forged :class:`PipelineCommit` reusing the same
        ``batch_serial`` is refused loudly. On success the commit's COMMITTED
        result is returned unchanged. On save failure the result is
        reconstructed as FAILED at the pre-commit version: the real
        training/rollout evidence is preserved, the verification/probe claims
        that never reached durability are dropped, the in-flight next prepare
        is cancelled and drained, and the controller latches. A commit that
        never scheduled a save (vacuous step, or a transaction that failed
        before the barrier) returns its result unchanged.
        """
        if not isinstance(commit, PipelineCommit):
            raise TypeError(
                f"wait_checkpoint expects a PipelineCommit, got {type(commit).__name__}"
            )
        if commit.save_started_ns is None:
            return commit.result
        pending = self._pending_save
        if (
            pending is None
            or self._pending_commit is not commit
            or pending.batch_serial != commit.batch_serial
        ):
            raise ControllerStateError(
                "no deferred checkpoint save matches this commit; the save was "
                "already awaited or never scheduled, or the commit was not the "
                "one issued by this controller"
            )
        try:
            await pending.task
        except asyncio.CancelledError:
            # Durability is now unknowable: latch and let the owner tear the
            # run down; the cancelled save stays recorded for aclose to drain.
            self._failed = True
            raise
        except Exception as exc:
            self._clear_pending_save()
            self._failed = True
            logger.exception(
                "deferred checkpoint save for batch %d failed; failing the committed batch",
                pending.batch_serial,
            )
            await self._cancel_inflight_prepare()
            # Discard any admitted-but-uncommitted batch (the age-1 lookahead
            # already drained into the registry): the latch makes it
            # uncommittable, so it is dropped here rather than surviving
            # until close. It was never persisted and never advanced the
            # durable cursor.
            self._prepared = None
            self._prepared_include_groups = False
            return replace(
                commit.result,
                state=RunState.FAILED,
                committed_version=commit.pre_commit_version,
                optimizer_updated=False,
                error=_describe(exc),
                weight_verification=None,
                probe=None,
            )
        self._clear_pending_save()
        finished_ns, saved = pending.task.result()
        seconds = (finished_ns - pending.save_started_ns) / 1e9
        phases = commit.result.phase_seconds
        if phases is not None:
            phases["total_step"] += seconds - phases["checkpoint"]
            phases["checkpoint"] = seconds
        return commit.result if saved is None else replace(commit.result, checkpoint_saved=saved)

    async def aclose(self, timeout_seconds: float) -> None:
        """Bounded teardown: no prepared task, commit, save or lease survives.

        Cancels and drains any in-flight prepare (public or lookahead) and
        any in-flight commit under one shared shutdown deadline (each drain
        waits at most the remaining budget plus a small cancellation-delivery
        grace; a cancellation-resistant task is logged and abandoned, never
        allowed to hang close), discards a prepared but uncommitted batch —
        lookahead included (its groups were never persisted and never
        advanced the durable cursor; a resume regenerates them) — and awaits
        the remaining deferred save within the budget left, cancelling it at
        the deadline. Cancelling a commit that is parked on the previous save
        shields that save, so close can still make the last commit durable.
        Mid-train cancellation keeps the inherited latch semantics. The
        budget is the runtime's existing shutdown budget, passed by the
        caller. Idempotent.
        """
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
            raise TypeError(f"timeout_seconds must be a number, got {timeout_seconds!r}")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError(
                f"timeout_seconds must be a positive finite number, got {timeout_seconds!r}"
            )
        if self._closed:
            return
        self._closed = True
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        # Cancel both in-flight operations up front so neither keeps making
        # transaction progress while the other drains, then drain each within
        # the shared shutdown budget: a cancellation-resistant task is logged
        # and abandoned at the deadline, never allowed to hang close.
        current = asyncio.current_task()
        inflight = [
            (task, what)
            for task, what in (
                (self._prepare_task, "prepare"),
                (self._commit_task, "commit"),
            )
            if task is not None and task is not current and not task.done()
        ]
        for task, _ in inflight:
            task.cancel()
        for task, what in inflight:
            await self._drain_at_close(task, deadline, what=what)
        self._prepare_task = None
        self._commit_task = None
        self._prepared = None
        self._prepared_include_groups = False
        # A commit abandoned at the deadline never ran its finally: clear the
        # detached batch, the serial pin and any pending lookahead request so
        # no slot lease or commit-in-flight marker survives close.
        self._committing_batch = None
        self._committing_include_groups = False
        self._committing_batch_serial = None
        self._lookahead_request = None
        pending = self._pending_save
        self._clear_pending_save()
        if pending is None:
            return
        if not pending.task.done():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining > 0:
                await asyncio.wait({pending.task}, timeout=remaining)
        if not pending.task.done():
            # The budget is spent: cancel the save and give the cancellation a
            # small bounded delivery window, then abandon it loudly rather
            # than letting a wedged save hang the close.
            pending.task.cancel()
            await asyncio.wait({pending.task}, timeout=_CANCEL_DRAIN_GRACE_SECONDS)
            self._failed = True
            if pending.task.done():
                logger.error(
                    "deferred checkpoint save for batch %d exceeded the close budget; cancelled",
                    pending.batch_serial,
                )
            else:
                logger.error(
                    "deferred checkpoint save for batch %d resisted cancellation past the "
                    "close budget; abandoning it",
                    pending.batch_serial,
                )
            return
        if pending.task.cancelled():
            self._failed = True
            logger.error(
                "deferred checkpoint save for batch %d was cancelled during close",
                pending.batch_serial,
            )
        elif (exc := pending.task.exception()) is not None:
            self._failed = True
            logger.error(
                "deferred checkpoint save for batch %d failed during close: %r",
                pending.batch_serial,
                exc,
            )

    # ------------------------------------------------------------------
    # Persistence seam and internal helpers
    # ------------------------------------------------------------------

    async def _persist_barrier(
        self, state: Mapping[str, Any], *, optimizer_updated: bool, force: bool = False
    ) -> bool | None:
        """Defer only real optimizer-update persistence; vacuous stays inline.

        ``state`` is the complete commit-time snapshot synchronously built by
        the base ``_save_barrier``; the deferred task reads only this mapping
        and the values captured here, never live controller state. State
        construction itself is never overridden. A closed controller refuses
        loudly: a pathological cancellation-resistant commit that reaches the
        barrier after close must never schedule a save task — or fire an
        inline RPC — that outlives the controller and its torn-down actors.
        """
        if self._closed:
            raise ControllerStateError(
                "pipelined controller is closed; refusing to schedule a new checkpoint save"
            )
        if not optimizer_updated:
            return await super()._persist_barrier(state, optimizer_updated=optimizer_updated)
        if self._pending_save is not None:
            raise RuntimeError(
                "a deferred checkpoint save is already in flight; "
                "commit_prepared awaits it before the next transaction"
            )
        save_started_ns = time.monotonic_ns()
        batch_serial = state["step_serial"]
        version = state["policy_version"]
        task = asyncio.create_task(
            self._persist_deferred(state, batch_serial=batch_serial, version=version, force=force)
        )
        self._pending_save = _DeferredSave(
            task=task, batch_serial=batch_serial, save_started_ns=save_started_ns
        )
        if self._log_events:
            _log_event("save_scheduled", batch=batch_serial, version=version, ts_ns=save_started_ns)

    async def _persist_deferred(
        self, state: Mapping[str, Any], *, batch_serial: int, version: int, force: bool
    ) -> tuple[int, bool | None]:
        saved = await super()._persist_barrier(state, optimizer_updated=True, force=force)
        finished_ns = time.monotonic_ns()
        if self._log_events:
            _log_event("save_done", batch=batch_serial, version=version, ts_ns=finished_ns)
        return finished_ns, saved

    async def _train_admitted(
        self, admitted: Sequence[RolloutGroup]
    ) -> tuple[int, dict[str, Any] | None, tuple[dict, ...] | None]:
        """Inherited trainer seam: train timing plus the age-1 lookahead window.

        The lookahead prepare (when the commit carried ``lookahead_samples``)
        starts immediately after the ``train_start`` log, rolls out under the
        current pre-publish version concurrently with the optimizer step, and
        is drained before this method returns — so the base transaction's
        pause phase never overlaps generation and nothing is ever generated
        under the newly published policy. A lookahead failure is captured as
        the commit's ``next_error`` evidence and never raised into the
        current independently valid transaction. Trainer failure or commit
        cancellation cancels and drains the lookahead before propagating, so
        no prepare task survives the train phase. A vacuous batch never
        reaches this seam, so it never starts a lookahead.
        """
        batch = self._committing_batch
        batch_serial = batch.batch_serial if batch is not None else -1
        version = self._version
        if self._log_events:
            _log_event("train_start", batch=batch_serial, version=version)
        lookahead_task = self._start_lookahead_if_requested()
        try:
            try:
                result = await super()._train_admitted(admitted)
            finally:
                if self._log_events:
                    _log_event("train_end", batch=batch_serial, version=version)
            if lookahead_task is not None:
                await self._drain_lookahead(lookahead_task)
            return result
        except BaseException:
            # The trainer failed or this commit was cancelled: the lookahead
            # can never be committed, so cancel and drain it before the
            # failure (or cancellation) propagates into the base transaction.
            # The LOCAL task reference is authoritative: the ``_prepare_task``
            # registration may already have been cleared (the drain's finally,
            # or the task's own) while the task still runs or its exception
            # was never consumed, so the registry alone could leave it
            # untracked.
            if lookahead_task is not None:
                await self._cancel_lookahead_task(lookahead_task)
            raise

    def _start_lookahead_if_requested(self) -> asyncio.Task | None:
        """Schedule the one admitted lookahead prepare at the train-start seam.

        The task is registered as ``_prepare_task`` immediately — before it
        first runs — so close or a trainer failure can always cancel and
        drain it; the admission gate stays closed to public prepares for the
        whole window.
        """
        request = self._lookahead_request
        if request is None:
            return None
        samples, include_groups = request
        task = asyncio.create_task(self._prepare_batch(samples, include_groups))
        self._prepare_task = task
        return task

    async def _drain_lookahead(self, task: asyncio.Task) -> None:
        """Await the lookahead before the weight swap; failure becomes evidence.

        The exception is stored as the commit's ``next_error`` (the run
        already latched inside the prepare, exactly like a failed public
        prepare) and never raised into the current commit. Cancellation — of
        the lookahead or of this commit — propagates unchanged.

        Awaiting the lookahead task delegates this commit's own cancellation
        to it: a lookahead that swallows the chained cancellation (a wedged
        rollout) completes or fails while this commit's cancellation request
        is consumed by the delegation. The post-await
        :meth:`_own_cancellation_pending` check honors that request — the
        commit dies as cancelled instead of continuing the transaction with
        a swallowed lookahead outcome.
        """
        try:
            await task
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._own_cancellation_pending():
                raise asyncio.CancelledError() from exc
            self._lookahead_error = exc
            logger.exception(
                "pipelined lookahead prepare failed; carrying it as the commit's next_error"
            )
        finally:
            if self._prepare_task is task:
                self._prepare_task = None
        if self._own_cancellation_pending():
            raise asyncio.CancelledError()

    @staticmethod
    def _own_cancellation_pending() -> bool:
        """Whether the current task carries an unconsumed cancellation request.

        ``Task.cancelling()`` exists on Python 3.11+; on 3.10 the drain's own
        ``CancelledError`` delivery stays the only cancellation signal, so the
        swallowed-delegation window is detected only where the API exists.
        """
        current = asyncio.current_task()
        if current is None:
            return False
        cancelling = getattr(current, "cancelling", None)
        return cancelling is not None and cancelling() > 0

    async def _cancel_lookahead_task(self, task: asyncio.Task) -> None:
        """Cancel and drain the lookahead through the authoritative reference.

        ``gather(..., return_exceptions=True)`` also retrieves a completed
        task's exception, so a lookahead that failed while this commit's
        cancellation pre-empted its consumption is never reported as an
        unretrieved task exception. The registration is cleared afterwards
        even when the task never entered ``_prepare_batch`` (cancelled before
        its first run) and its own ``finally`` never ran.
        """
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if self._prepare_task is task:
            self._prepare_task = None

    def _ensure_open(self) -> None:
        if self._closed:
            raise ControllerStateError(
                "pipelined controller is closed; refusing new work"
            )

    def _admit_consumption_age(self, batch: PreparedBatch, pre_commit_version: int) -> int:
        """Consumption-time age admission, computed before the trainer runs.

        ``age = pre_commit_version - batch.policy_version`` with every rollout
        required to carry the batch version. Ages 0 through ``max_policy_age``
        are admitted (0 on-policy, 1 the bounded lookahead); a stale batch, a
        batch from the future or a non-uniform batch is a loud ``ValueError``
        that latches the run — never a silent drop and never a silently
        admitted update.
        """
        age = pre_commit_version - batch.policy_version
        if age < 0 or age > self._max_policy_age:
            self._failed = True
            raise ValueError(
                f"prepared batch {batch.batch_serial} was rolled out under policy version "
                f"{batch.policy_version} but the committed version is {pre_commit_version}: "
                f"consumption-time age {age} is outside the admitted range "
                f"[0, {self._max_policy_age}]"
            )
        for group in batch.groups:
            for rollout in group.rollouts:
                if rollout.policy_version != batch.policy_version:
                    self._failed = True
                    raise ValueError(
                        f"rollout of group {group.group_id!r} carries policy version "
                        f"{rollout.policy_version}, expected the batch version "
                        f"{batch.policy_version}: every rollout in a batch must "
                        "carry the batch policy version"
                    )
        return age

    async def _await_pending_save(self) -> None:
        pending = self._pending_save
        if pending is None:
            return
        try:
            # The save belongs to the *previous* commit's durability, not to
            # this commit: shield it so cancelling this commit (e.g. during
            # close) never destroys a save that wait_checkpoint or aclose can
            # still make durable.
            await asyncio.shield(pending.task)
        except asyncio.CancelledError:
            # This commit was cancelled while waiting; the shielded save keeps
            # running. The commit path latches, exactly like a mid-train
            # cancellation.
            self._failed = True
            raise
        except Exception:
            self._failed = True
            logger.exception(
                "deferred checkpoint save for batch %d failed before the next commit",
                pending.batch_serial,
            )
            raise
        self._clear_pending_save()

    def _clear_pending_save(self) -> None:
        self._pending_save = None
        self._pending_commit = None

    async def _drain_at_close(self, task: asyncio.Task, deadline: float, *, what: str) -> None:
        """Bounded drain of one already-cancelled task at close.

        Waits at most the remaining shutdown budget plus the fixed
        cancellation-delivery grace; a task that still has not finished is
        logged and abandoned so close can never hang on it.
        """
        remaining = deadline - asyncio.get_running_loop().time()
        await asyncio.wait(
            {task}, timeout=max(remaining, 0.0) + _CANCEL_DRAIN_GRACE_SECONDS
        )
        if not task.done():
            logger.error(
                "pipelined %s resisted cancellation past the shutdown budget; "
                "abandoning it at close",
                what,
            )
            return
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.error("pipelined %s raised during close: %r", what, exc)

    async def _cancel_inflight_prepare(self) -> None:
        task = self._prepare_task
        if task is None or task is asyncio.current_task():
            return
        await self._cancel_lookahead_task(task)
