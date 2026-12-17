"""Synchronous RL controller state machine (P2 Task 3).

One strictly serial transaction per step: group rollouts under the committed
policy version, advantage/batch filtering, the optimizer update, generator
quiesce, the weight commit, verified resume, a born-fresh probe and finally a
committed checkpoint barrier. There is no async queue, partial rollout or
hidden retry. A generator pool may route sibling requests across replicas, but
every replica joins the same quiesce/publish/verify/probe transaction. Rollouts
are awaited in sample order, so sibling concurrency never changes transaction
order.

Infra failures never become policy reward: any service failure returns a
FAILED :class:`StepResult` whose ``committed_version`` stays at the last
fully verified version (never a fake commit), with the reason recorded in
``error`` and logged via ``logger.exception``. A failed controller latches
and refuses every later step with :class:`ControllerStateError` before
touching any service. Cancellation is never rewritten into a result; a
``asyncio.CancelledError`` that interrupts the commit path (from ``train``
onward) also latches FAILED, because the trainer/generator may be left with
a half-applied update — only cancellation during rollouts propagates without
latching, since no state has changed yet.

Contract violations are loud instead of becoming results: a rollout service
returning a non-``RolloutGroup`` or a group whose sibling count differs from
``algorithm.group_size`` raises ``TypeError``/``ValueError`` and latches, and
:meth:`commit_saved_groups` validates every input record up front the same
way.

The trainer seam is deliberately two calls: the optimizer step (preferring
``train_with_metrics``, which additionally returns the real per-step
training manifest carried on the StepResult, structurally validated; legacy
seams exposing only ``train`` keep the original int path with
``training_metrics=None``) and ``publish_weights`` (official ``send_weights``
transactions doing HTTP metadata and NCCL rendezvous/transfer in fixed
replica order). The controller never splits the two NCCL sides into separate
calls, and the generator is quiesced with ``pause(mode="wait",
clear_cache=True)`` before any weight bytes move.

The committed-batch weight swap is a pure phase table per schedule mode —
see :func:`weight_swap_phases`. ``ScheduleMode.STATIC_DISJOINT`` runs the
legacy train -> pause -> publish order. ``ScheduleMode.COLOCATED_SLEEP``
gains the co-located train/infer phase switches on the generator seam: after
the quiesce the generator ``hibernate()``s before the optimizer step runs,
the trainer then ``release_unused_memory()``s after the optimizer step and
before any wake, ``wake_for_publish()`` performs the partial wake that lets
the weight transfer through, and ``complete_wakeup()`` finishes the wake
after publish and before the verified resume — so no generation or
behavior-logprob read happens while the generator sleeps, publish only ever
sees a weights-partially-awake generator, and the released training memory
funds the wake. The phase interpreter executes the table verbatim; the
verify -> probe -> save_checkpoint tail, the empty-batch sidecar path and
every failure/cancellation/latch rule are shared by all modes.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from enum import Enum
from typing import Any

from titaninfra.rl.algorithms import advantages_for_groups
from titaninfra.rl.algorithms.grpo import GRPOConfig
from titaninfra.rl.config import PPOConfig, ScheduleMode
from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups
from titaninfra.rl.types import (
    Completion,
    RolloutGroup,
    Sample,
    TokenProvenance,
    WeightVerification,
)

__all__ = [
    "ControllerStateError",
    "RunState",
    "StepResult",
    "SyncController",
    "weight_swap_phases",
]

logger = logging.getLogger(__name__)


class RunState(str, Enum):
    """Terminal state of one controller step."""

    COMMITTED = "committed"
    FAILED = "failed"


class ControllerStateError(RuntimeError):
    """Raised when a step is requested on a controller whose run already failed."""


@dataclass(frozen=True, slots=True)
class StepResult:
    """The single terminal record of one controller step.

    On success ``pending`` is 0 and ``accepted + excluded + pending`` equals
    ``group_size * num_prompts_per_step``. On failure ``committed_version``
    stays at the last fully verified version — a half-updated or dead
    generator is never announced as committed — and ``error`` records why.
    ``optimizer_updated`` is True only when this step produced a committed
    optimizer update.

    ``rewards`` is observability only, never training signal: it maps each
    resolved group's ``group_id`` to that group's finite rollout rewards in
    original rollout order. Rollouts that carry no reward (infra failures,
    unresolved rubrics) are omitted from the sequence — never faked as 0.0 —
    so a shorter tuple marks missing entries; the accepted/excluded/pending
    counts remain the closure over every slot. It is empty when a step
    resolved no groups (e.g. an aborted rollout phase). A committed optimizer
    update also carries its server checksum comparison and born-fresh probe;
    vacuous and failed steps leave those fields as None.

    ``rollout_metrics`` is the
    :func:`titaninfra.rl.diagnostics.rollouts.summarize_rollout_groups` dict of the
    groups the rollout phase actually resolved — filled on every result that
    carries groups, including failed commits, and ``None`` when the rollout
    phase produced nothing (a failure before/within rollouts).
    ``rollout_groups`` additionally retains the raw frozen groups and is
    attached only when the caller opted in with ``include_groups=True`` (off
    by default: the raw records are heavy and the metrics alone are usually
    enough). Both fields are trailing backward-compatible defaults.

    ``training_metrics`` is the JSON-safe manifest of the optimizer step the
    trainer actually ran — filled on the COMMITTED result and, when the
    transaction dies after the optimizer update (pause/publish/verify/probe/
    checkpoint), still carried on the FAILED result, because the training
    really happened even though the version was never announced. It is the
    ``TrainStepResult.metrics`` mapping consumed structurally
    (``policy_version``/``metrics`` duck-typing: the controller never imports
    the trainer service module). Trainer seams exposing only the legacy
    ``train`` leave it ``None``, exactly like the pre-metrics path.

    ``weight_ulp_metrics`` is the publish-receipt monitoring manifest,
    extracted structurally (``receipt.ulp_metrics`` duck-typing, mapping or
    None): present on the COMMITTED result and kept on any FAILED result
    whose publish receipt was already produced (verify/probe/checkpoint
    deaths), because the publish really happened; ``None`` when the step
    died before any receipt existed. Trailing backward-compatible default.

    ``policy_age`` is the consumption-time policy age of the committed
    batch (``training_base_version - rollout_policy_version``): ``0`` for
    an on-policy commit, ``1`` for a bounded age-one commit. Producers that
    do not track age — the synchronous controller, and every result built
    before consumption — leave it ``None`` rather than fabricating a 0. The
    pipelined controller attaches the actual age at commit. Trailing
    backward-compatible default, validated as a strict nonnegative integer
    (booleans and floats are rejected) or None.
    """

    state: RunState
    committed_version: int
    accepted: int
    excluded: int
    pending: int
    optimizer_updated: bool
    error: str | None = None
    rewards: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    weight_verification: WeightVerification | None = None
    probe: Completion | tuple[Completion, ...] | None = None
    phase_seconds: dict[str, float] | None = field(default=None, compare=False, kw_only=True)
    rollout_metrics: dict | None = None
    rollout_groups: tuple[RolloutGroup, ...] | None = None
    training_metrics: dict | None = None
    weight_ulp_metrics: dict | None = None
    policy_age: int | None = None

    def __post_init__(self) -> None:
        if self.policy_age is None:
            return
        # bool first: True is an int subclass, never a policy age; floats and
        # strings are rejected instead of coerced, exactly like the config.
        if isinstance(self.policy_age, bool) or not isinstance(self.policy_age, int):
            raise TypeError(
                "policy_age must be a nonnegative integer or None, "
                f"got {self.policy_age!r}"
            )
        if self.policy_age < 0:
            raise ValueError(f"policy_age must be nonnegative, got {self.policy_age}")


@dataclass(frozen=True, slots=True)
class _BatchSelection:
    admitted: tuple[RolloutGroup, ...]
    accepted: int
    excluded: int


def _environment_seconds(intervals: Sequence[tuple[float, float]]) -> float:
    """Union of sibling waits on the single host's shared monotonic clock."""
    total = previous_end = 0.0
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, previous_end))
        previous_end = max(previous_end, end)
    return total


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _is_gae_arm(algorithm: Any) -> bool:
    """Whether the algorithm is the actor-critic (gae) PPO arm."""
    return (
        isinstance(algorithm, PPOConfig)
        and algorithm.advantage_estimator == "gae"
    )


def _has_behavior_tokens(rollout: Any) -> bool:
    """Whether any completion of the rollout carries BEHAVIOR provenance.

    Only BEHAVIOR completion tokens carry policy/value loss; a rollout whose
    completions are all RENDERED (or foreign) has no assistant position for
    the GAE recursion to target.
    """
    return any(
        turn.completion.provenance is TokenProvenance.BEHAVIOR
        for turn in rollout.turns
    )


def _initial_int(state: Mapping[str, Any], key: str) -> int:
    value = state.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"initial_state.{key} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"initial_state.{key} must be nonnegative, got {value}")
    return value


def _initial_totals(state: Mapping[str, Any]) -> dict[str, int]:
    raw = state.get("totals", {})
    if not isinstance(raw, Mapping):
        raise TypeError("initial_state.totals must be a mapping")
    return {key: _initial_int(raw, key) for key in ("accepted", "excluded", "pending")}


def _checkpoint_record(value: Any) -> Any:
    if value is None:
        return None
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return repr(value)


def _record_rewards(groups: Sequence[RolloutGroup]) -> dict[str, tuple[float, ...]]:
    """Per-group raw rewards in rollout order, for observability only.

    Only finite rewards actually carried by a rollout enter the sequence —
    RubricOutput already rejects non-finite values, and a rollout without a
    reward (an infra failure, an unresolved rubric) is omitted, never faked
    as 0.0. Training admission is unaffected: that decision stays with
    :meth:`SyncController._classify`.
    """
    rewards: dict[str, tuple[float, ...]] = {}
    for group in groups:
        rewards[group.group_id] = tuple(
            rollout.reward.reward
            for rollout in group.rollouts
            if rollout.reward is not None
        )
    return rewards


def _attach_rollout_evidence(
    result: StepResult,
    groups: Sequence[RolloutGroup],
    *,
    include_groups: bool,
) -> StepResult:
    """Attach the diagnostics evidence of already-resolved groups.

    The metrics always summarize the real groups via
    :func:`summarize_rollout_groups`; the raw frozen groups are carried only
    on opt-in (they are the heavy artifact). ``dataclasses.replace`` keeps
    every other field — version, counts, rewards, verification, probe —
    untouched.
    """
    metrics = summarize_rollout_groups(groups)
    return replace(
        result,
        rollout_metrics=metrics,
        rollout_groups=tuple(groups) if include_groups else None,
    )


def _extract_weight_ulp_metrics(receipt: Any) -> dict[str, Any] | None:
    """Structural (duck-typed) extraction of the publish receipt's ULP manifest.

    Mirrors the ``_train_admitted`` manifest handling: a missing seam (legacy
    receipts) yields ``None``; a present-but-malformed value is a loud
    contract violation, never a silently dropped evidence.
    """
    metrics = getattr(receipt, "ulp_metrics", None)
    if metrics is None:
        return None
    if not isinstance(metrics, Mapping):
        raise TypeError(
            "publish receipt ulp_metrics must be a mapping or None, "
            f"got {type(metrics).__name__}"
        )
    return dict(metrics)


#: The weight-swap phase table: which phases the phase interpreter executes,
#: in exact order, between batch admission and the shared verify/probe tail.
#: Phase names match the service-seam methods one to one (``train`` and
#: ``publish`` additionally produce/consume the version and receipt, and
#: ``release_train_memory`` maps to the trainer seam's
#: ``release_unused_memory()``).
_WEIGHT_SWAP_PHASES: Mapping[ScheduleMode, tuple[str, ...]] = {
    ScheduleMode.STATIC_DISJOINT: ("train", "pause", "publish"),
    ScheduleMode.COLOCATED_SLEEP: (
        "pause",
        "hibernate",
        "train",
        "release_train_memory",
        "wake_for_publish",
        "publish",
        "complete_wakeup",
    ),
}


def weight_swap_phases(schedule: ScheduleMode) -> tuple[str, ...]:
    """The immutable weight-swap phase tuple for one schedule mode.

    Pure and side-effect free: the same mode always yields the same tuple,
    and anything that is not a :class:`~titaninfra.rl.config.ScheduleMode`
    member (booleans, strings — even ones equal to a member's value — and
    ``None``) is a loud ``TypeError``, never a silently guessed table. A
    member without a registered table is a loud ``ValueError``, so a future
    schedule mode can never fall through to an implicit order.
    """
    if not isinstance(schedule, ScheduleMode):
        raise TypeError(f"schedule must be a ScheduleMode, got {schedule!r}")
    phases = _WEIGHT_SWAP_PHASES.get(schedule)
    if phases is None:
        raise ValueError(f"no weight-swap phases registered for schedule {schedule!r}")
    return phases


class SyncController:
    """Strictly synchronous RL controller over one generator pool.

    The controller owns the committed policy version (fresh runs start at 0,
    the server weight label ``default``; resumes restore the durable barrier)
    and drives the three service seams
    through one serial state machine. Within the rollout phase of one step,
    ``max_concurrent_rollout_groups`` bounds how many groups roll out at
    once (asyncio tasks plus a semaphore, results still returned in input
    order); the default ``1`` keeps the legacy strictly serial per-group
    rollout. Besides the production path
    :meth:`run_step`, it exposes the two diagnostic hooks used by
    ``titaninfra.rl.diagnostics.stability``: :meth:`freeze_step` (roll out and classify
    under the frozen policy, probe the unchanged version, never touch the
    optimizer or the weight-swap path) and :meth:`commit_saved_groups`
    (replay: commit pre-built groups verbatim, never rolling out).

    The committed-batch weight swap executes the pure phase table of
    :func:`weight_swap_phases` for ``schedule`` —
    ``ScheduleMode.STATIC_DISJOINT`` keeps the legacy train/pause/publish
    order, ``ScheduleMode.COLOCATED_SLEEP`` inserts the generator sleep/wake
    phases (``hibernate()`` after the quiesce and before training,
    ``release_unused_memory()`` on the trainer seam after the optimizer step
    and before any wake, ``wake_for_publish()`` (partial wake) before
    ``publish_weights``, ``complete_wakeup()`` after publish and before
    ``verify_and_resume``). The STATIC_DISJOINT schedule never calls the
    sleep/wake methods or the memory release; a co-located trainer seam
    without ``release_unused_memory`` skips that phase unchanged.

    The committed checkpoint barrier is split in two: ``_save_barrier``
    synchronously constructs the complete state snapshot at commit time and
    ``_persist_barrier`` performs the awaited trainer save RPC. The sync path
    awaits persistence inline; the seam exists so a pipelined subclass can
    defer the RPC without the snapshot ever being rebuilt from later
    controller state. The snapshot's ``step_serial`` comes from
    :meth:`_barrier_step_serial`: the live in-memory serial by default, or
    the pinned ``_committing_batch_serial`` while a bounded age-one commit
    is in flight, so a lookahead serial increment never leaks into the
    committing batch's durable barrier.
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
        schedule: ScheduleMode = ScheduleMode.STATIC_DISJOINT,
    ) -> None:
        if initial_state is not None and not isinstance(initial_state, Mapping):
            raise TypeError("initial_state must be a mapping")
        if (
            isinstance(max_concurrent_rollout_groups, bool)
            or not isinstance(max_concurrent_rollout_groups, int)
        ):
            raise TypeError(
                "max_concurrent_rollout_groups must be an integer, "
                f"got {max_concurrent_rollout_groups!r}"
            )
        if max_concurrent_rollout_groups < 1:
            raise ValueError(
                "max_concurrent_rollout_groups must be a positive integer, "
                f"got {max_concurrent_rollout_groups}"
            )
        if not isinstance(schedule, ScheduleMode):
            raise TypeError(
                "schedule must be a ScheduleMode, "
                f"got {schedule!r}"
            )
        state = (
            {
                "policy_version": 0,
                "data_cursor": 0,
                "step_serial": 0,
                "totals": {"accepted": 0, "excluded": 0, "pending": 0},
            }
            if initial_state is None
            else initial_state
        )
        for key in ("policy_version", "data_cursor", "step_serial"):
            if key not in state:
                raise ValueError(f"initial_state is missing {key!r}")
        self._rollout_service = rollout_service
        self._trainer_service = trainer_service
        self._generator_service = generator_service
        self._algorithm = algorithm
        self._version = _initial_int(state, "policy_version")
        self._data_cursor = _initial_int(state, "data_cursor")
        self._step_serial = _initial_int(state, "step_serial")
        self._diagnostic_serial = 0
        self._totals = _initial_totals(state)
        self._turn_ledger = state.get('turn_ledger')
        self._max_concurrent_rollout_groups = max_concurrent_rollout_groups
        self._schedule = schedule
        self._failed = False
        # Commit-in-flight serial pin read by _barrier_step_serial. The sync
        # path never sets it; the bounded age-one pipeline pins it to the
        # committing batch's serial for the duration of its transaction so a
        # lookahead rollout incrementing _step_serial cannot leak into the
        # committing batch's durable barrier.
        self._committing_batch_serial: int | None = None

    async def run_step(
        self, samples: Sequence[Sample], *, include_groups: bool = False, force_checkpoint: bool = False
    ) -> StepResult:
        """Run one synchronous step and return its terminal record.

        With ``include_groups=True`` the result additionally carries the raw
        resolved rollout groups; the lightweight ``rollout_metrics`` dict is
        always filled once the rollout phase resolved groups.
        """
        self._ensure_usable()
        sample_list = self._validate_samples(samples)
        total = self._algorithm.group_size * self._algorithm.num_prompts_per_step
        started = time.monotonic()
        try:
            groups = await self._rollout_groups(sample_list)
        except asyncio.CancelledError:
            raise
        except (TypeError, ValueError):
            # Contract violations from the rollout seam are loud: latch and
            # re-raise instead of becoming a FAILED result.
            self._failed = True
            raise
        except Exception as exc:
            logger.exception("sync step aborted during rollout; failing step")
            self._failed = True
            # Nothing resolved: every rollout slot stays pending, and there
            # are no groups to summarize — evidence fields stay None.
            return StepResult(RunState.FAILED, self._version, 0, 0, total, False, _describe(exc))
        return await self._commit_groups(
            groups,
            num_new_samples=len(sample_list),
            rollout_window=(started, time.monotonic()),
            force_checkpoint=force_checkpoint,
            include_groups=include_groups,
        )

    async def freeze_step(
        self, samples: Sequence[Sample], *, include_groups: bool = False, request_seed: int | None = None
    ) -> StepResult:
        """Diagnostic rollouts under the frozen policy with a born-fresh probe.

        Runs group rollouts and the usual batch classification, then probes
        the unchanged committed version. Diagnostic group ids have their own
        serial namespace and never advance the persistent training serial.
        Never calls ``train`` or ``publish_weights`` and never pauses/verifies:
        the optimizer and the whole weight-swap path stay untouched.
        ``include_groups`` mirrors :meth:`run_step`: the metrics dict is
        always filled once groups resolved; the raw groups ride along only
        on opt-in.
        """
        self._ensure_usable()
        sample_list = self._validate_samples(samples)
        total = self._algorithm.group_size * self._algorithm.num_prompts_per_step
        try:
            self._diagnostic_serial += 1
            groups = await self._rollout_groups(
                sample_list,
                serial=self._diagnostic_serial,
                group_prefix="diagnostic", request_seed=request_seed,
            )
        except asyncio.CancelledError:
            raise
        except (TypeError, ValueError):
            # Contract violations from the rollout seam are loud: latch and
            # re-raise instead of becoming a FAILED result.
            self._failed = True
            raise
        except Exception as exc:
            logger.exception("freeze-policy diagnostic aborted during rollout")
            self._failed = True
            return StepResult(RunState.FAILED, self._version, 0, 0, total, False, _describe(exc))
        selection = self._classify(groups)
        try:
            await self._generator_service.probe(self._version)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("freeze-policy probe failed; failing diagnostic")
            self._failed = True
            return _attach_rollout_evidence(
                StepResult(
                    RunState.FAILED,
                    self._version,
                    selection.accepted,
                    selection.excluded,
                    0,
                    False,
                    _describe(exc),
                    _record_rewards(groups),
                ),
                groups,
                include_groups=include_groups,
            )
        return _attach_rollout_evidence(
            StepResult(
                RunState.COMMITTED,
                self._version,
                selection.accepted,
                selection.excluded,
                0,
                False,
                None,
                _record_rewards(groups),
            ),
            groups,
            include_groups=include_groups,
        )

    async def commit_saved_groups(self, groups: Sequence[RolloutGroup]) -> StepResult:
        """Commit pre-built rollout groups without rolling out (replay).

        The saved records are reused verbatim — original sampled token ids
        and behavior logprobs — and never resampled; classification attaches
        the controller-computed advantages to each admitted group exactly
        like a rolled-out step. Every input is
        validated as a :class:`RolloutGroup` first; a violation raises
        ``TypeError`` and latches the run FAILED, just like a contract
        violation from the rollout seam. Used by the ``replay_rollout``
        stability diagnostic.
        """
        self._ensure_usable()
        saved = list(groups)
        for group in saved:
            if not isinstance(group, RolloutGroup):
                self._failed = True
                raise TypeError(
                    "saved groups must be RolloutGroup records, "
                    f"got {type(group).__name__}"
                )
        return await self._commit_groups(saved)

    def _ensure_usable(self) -> None:
        if self._failed:
            raise ControllerStateError(
                "sync controller already reached a FAILED terminal state; "
                "refusing further steps"
            )

    def _validate_samples(self, samples: Sequence[Sample]) -> list[Sample]:
        sample_list = list(samples)
        expected = self._algorithm.num_prompts_per_step
        if len(sample_list) != expected:
            raise ValueError(
                f"expected num_prompts_per_step={expected} samples, "
                f"got {len(sample_list)}"
            )
        return sample_list

    async def _rollout_one_group(
        self, sample: Sample, group_id: str, group_size: int, version: int,
        *, request_seed: int | None = None,
    ) -> RolloutGroup:
        # The group id is controller-generated and globally unique; the first
        # failure aborts the rollout phase immediately so no sample is
        # silently dropped or retried.
        options = {} if request_seed is None else {"request_seed": request_seed}
        group = await self._rollout_service.run_group(sample, group_id, group_size, version, **options)
        if not isinstance(group, RolloutGroup):
            raise TypeError(
                f"rollout service must return RolloutGroup, got {type(group).__name__}"
            )
        request_ids = [turn.completion.request_id for rollout in group.rollouts for turn in rollout.turns]
        if len(request_ids) != len(set(request_ids)):
            raise ControllerStateError(f"rollout group {group_id!r} contains duplicate request ids")
        if len(group.rollouts) != group_size:
            raise ValueError(
                f"rollout group {group.group_id!r} carries "
                f"{len(group.rollouts)} rollouts, expected group_size={group_size}"
            )
        return group

    async def _rollout_groups(
        self,
        sample_list: list[Sample],
        *,
        serial: int | None = None,
        group_prefix: str = "g",
        request_seed: int | None = None,
    ) -> list[RolloutGroup]:
        if serial is None:
            self._step_serial += 1
            serial = self._step_serial
        group_size = self._algorithm.group_size
        version = self._version
        if self._max_concurrent_rollout_groups == 1:
            # Legacy serial path, unchanged: groups are awaited in input
            # order, one at a time, and the first failure aborts immediately.
            groups: list[RolloutGroup] = []
            for index, sample in enumerate(sample_list):
                groups.append(
                    await self._rollout_one_group(
                        sample, f"{group_prefix}{serial}-{index}", group_size, version, request_seed=request_seed
                    )
                )
            return groups
        # Bounded group fan-out (freeze_step uses the identical path through
        # the same serial/prefix bookkeeping). Group ids are allocated up
        # front, in input order, before any task exists; the semaphore bounds
        # the inflight group count, and gather returns results in input
        # order, so classification, training admission and version handling
        # see exactly the serial-path order.
        group_ids = [f"{group_prefix}{serial}-{index}" for index in range(len(sample_list))]
        semaphore = asyncio.Semaphore(self._max_concurrent_rollout_groups)

        async def bounded_group(index: int) -> RolloutGroup:
            async with semaphore:
                return await self._rollout_one_group(
                    sample_list[index], group_ids[index], group_size, version, request_seed=request_seed
                )

        tasks = [asyncio.create_task(bounded_group(index)) for index in range(len(sample_list))]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            # Cancel and await every inflight group before letting the
            # original exception (rollout failure, contract violation or
            # external cancellation) propagate; cleanup never relies on
            # event-loop teardown, so no failed step ever leaks into a
            # partial training transaction.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    def _classify(self, groups: Sequence[RolloutGroup]) -> _BatchSelection:
        """Split resolved groups into training batch vs excluded.

        Admission runs in two passes. First, every group whose rollouts are
        not all trainable with rewards present is excluded whole; its rewards
        never reach the advantage estimator, so an untrainable group cannot
        pollute the PPO batch-level baseline. Then one
        :func:`advantages_for_groups` call over the trainable subset computes
        the algorithm's advantages — GRPO per group, PPO once over the whole
        pre-DP batch — and every group with an advantage tuple is admitted as
        ``dataclasses.replace(group, advantages=...)`` carrying those exact
        values (a PPO group-local zero variance stays trainable whenever the
        global batch has variance). A group without advantage signal (GRPO
        group zero variance, PPO global zero variance) never creates training
        data (fail closed); excluded groups count all of their rollouts as
        excluded so the step's counts stay closed.

        The actor-critic (``gae``) arm bypasses the batch estimator entirely:
        ``advantages_for_groups`` is never called (the Task 1
        ``NotImplementedError`` guard in that entry stays as
        defense-in-depth), admitted groups carry NO scalar advantages, and
        reward variance is not an admission requirement — token-level GAE
        against the learned values supplies the signal even for a flat
        reward batch. One extra exclusion applies: a rollout without any
        BEHAVIOR completion token carries no policy/value target, so its
        group is excluded whole and counted exactly like an untrainable
        group; when nothing is admitted the step takes the existing honest
        empty path (no fabricated reward, no update).
        """
        gae_arm = _is_gae_arm(self._algorithm)
        trainable: list[RolloutGroup] = []
        excluded = 0
        for group in groups:
            if all(
                rollout.status.is_trainable and rollout.reward is not None
                for rollout in group.rollouts
            ):
                if gae_arm and not all(
                    _has_behavior_tokens(rollout) for rollout in group.rollouts
                ):
                    # No BEHAVIOR completion token anywhere in the rollout:
                    # no policy/value target exists, so GAE would have no
                    # assistant position to estimate over. Excluded and
                    # counted, never trained on fabricated zeros.
                    excluded += len(group.rollouts)
                    continue
                trainable.append(group)
            else:
                excluded += len(group.rollouts)
        if gae_arm:
            return _BatchSelection(
                tuple(trainable),
                sum(len(group.rollouts) for group in trainable),
                excluded,
            )
        # An empty trainable subset is no batch to estimate over (the PPO
        # estimator is loud about empty input): every group is already
        # excluded and the step takes the existing empty-step path.
        advantages = (
            advantages_for_groups(trainable, self._algorithm) if trainable else ()
        )
        admitted: list[RolloutGroup] = []
        accepted = 0
        for group, group_advantages in zip(trainable, advantages, strict=True):
            if group_advantages is None:
                excluded += len(group.rollouts)
            else:
                admitted.append(replace(group, advantages=group_advantages))
                accepted += len(group.rollouts)
        return _BatchSelection(tuple(admitted), accepted, excluded)

    def _barrier_step_serial(self) -> int:
        """The step serial stamped into the committed-barrier snapshot.

        Defaults to the live in-memory serial, which is exactly the
        committing batch's serial on the strictly serial sync path and on
        the age-0 pipeline (its single admission slot never lets a next
        prepare advance the serial before the commit's barrier). A bounded
        age-one commit pins ``_committing_batch_serial`` for the duration of
        its transaction, so the lookahead prepare incrementing the live
        serial can never leak into the committing batch's durable barrier.
        """
        if self._committing_batch_serial is not None:
            return self._committing_batch_serial
        return self._step_serial

    async def _save_barrier(
        self,
        *,
        version: int,
        data_cursor: int,
        totals: Mapping[str, int],
        optimizer_updated: bool,
        force_checkpoint: bool = False,
        receipt: Any = None,
        verification: WeightVerification | None = None,
    ) -> None:
        # The complete committed-barrier snapshot is built synchronously here:
        # every controller-state read (the barrier serial through
        # _barrier_step_serial above all) happens at commit time, so a
        # deferred _persist_barrier never observes a later in-memory serial.
        state = {
            "schema_version": 1,
            "state": RunState.COMMITTED.value,
            "policy_version": version,
            "data_cursor": data_cursor,
            "step_serial": self._barrier_step_serial(),
            "totals": dict(totals),
            "weight_receipt": _checkpoint_record(receipt),
            "weight_verification": _checkpoint_record(verification),
        }
        if self._turn_ledger is not None:
            state['turn_ledger'] = self._turn_ledger
        if force_checkpoint:
            await self._persist_barrier(
                state, optimizer_updated=optimizer_updated, force=True
            )
        else:
            await self._persist_barrier(state, optimizer_updated=optimizer_updated)

    async def _persist_barrier(self, state: Mapping[str, Any], *, optimizer_updated: bool, force: bool = False) -> None:
        """Persist one committed-barrier snapshot built by ``_save_barrier``.

        The sync path awaits this inline. A pipelined subclass may defer the
        RPC, but ``state`` is always the commit-time snapshot constructed by
        ``_save_barrier`` — implementations must never rebuild it from later
        controller state.
        """
        await self._trainer_service.save_checkpoint(
            state, optimizer_updated=optimizer_updated, **({"force": True} if force else {})
        )

    async def _train_admitted(
        self, admitted: Sequence[RolloutGroup]
    ) -> tuple[int, dict[str, Any] | None]:
        """Run the admitted batch through the trainer seam, structurally.

        Prefers ``train_with_metrics`` and validates the returned record
        structurally (a ``policy_version`` int and a JSON-safe ``metrics``
        mapping) — the controller never imports the trainer service module,
        so the record crosses as a plain duck-typed shape. Trainer seams that
        only expose the legacy ``train`` keep the exact original path and
        report no metrics (``None``, never fabricated). A structurally
        invalid metrics-bearing record is a loud contract violation, not a
        silently dropped manifest.
        """
        train_with_metrics = getattr(self._trainer_service, "train_with_metrics", None)
        if not callable(train_with_metrics):
            new_version = await self._trainer_service.train(admitted, self._version)
            return new_version, None
        result = await train_with_metrics(admitted, self._version)
        policy_version = getattr(result, "policy_version", None)
        if isinstance(policy_version, bool) or not isinstance(policy_version, int):
            raise TypeError(
                "trainer train_with_metrics must return a record with an integer "
                f"policy_version, got {policy_version!r}"
            )
        manifest = getattr(result, "metrics", None)
        if manifest is not None and not isinstance(manifest, Mapping):
            raise TypeError(
                "trainer train_with_metrics metrics must be a mapping or None, "
                f"got {type(manifest).__name__}"
            )
        return policy_version, (dict(manifest) if manifest is not None else None)

    async def _commit_groups(
        self,
        groups: Sequence[RolloutGroup],
        *,
        num_new_samples: int = 0,
        force_checkpoint: bool = False,
        include_groups: bool = False,
        rollout_window: tuple[float, float] | None = None,
    ) -> StepResult:
        now = time.monotonic()
        started, rollout_end = rollout_window or (now, now)
        phases = {
            "rollout": rollout_end - started,
            "environment": _environment_seconds([i for group in groups for i in group.environment_intervals]),
            "train": 0.0,
            "weight_sync": 0.0,
        }

        def finish() -> dict[str, float]:
            end = time.monotonic()
            return dict(phases, checkpoint=end - save_start, total_step=end - started)

        selection = self._classify(groups)
        rewards = _record_rewards(groups)
        candidate_cursor = self._data_cursor + num_new_samples
        candidate_totals = {
            key: self._totals[key] + getattr(selection, key)
            for key in ("accepted", "excluded")
        }
        candidate_totals["pending"] = self._totals["pending"]
        if not selection.admitted:
            # A vacuous step has no optimizer/weight work, but its consumed
            # samples still advance the durable cursor. Existing checkpoints
            # update only the small sidecar instead of rewriting the model.
            save_start = time.monotonic()
            try:
                await self._save_barrier(
                    version=self._version,
                    data_cursor=candidate_cursor,
                    totals=candidate_totals,
                    optimizer_updated=False,
                )
            except asyncio.CancelledError:
                self._failed = True
                raise
            except Exception as exc:
                logger.exception("empty-step checkpoint failed; failing step")
                self._failed = True
                return _attach_rollout_evidence(
                    StepResult(
                        RunState.FAILED,
                        self._version,
                        selection.accepted,
                        selection.excluded,
                        0,
                        False,
                        _describe(exc),
                        rewards,
                    ),
                    groups,
                    include_groups=include_groups,
                )
            self._data_cursor = candidate_cursor
            self._totals = candidate_totals
            return _attach_rollout_evidence(
                StepResult(
                    RunState.COMMITTED,
                    self._version,
                    selection.accepted,
                    selection.excluded,
                    0,
                    False,
                    None,
                    rewards,
                    phase_seconds=finish(),
                ),
                groups,
                include_groups=include_groups,
            )
        # The manifest is captured by the first train call; every later
        # failure path (pause/publish/verify/probe/checkpoint, or a train
        # that never produced one) still carries whatever was produced —
        # None when the optimizer step never ran. The publish receipt's ULP
        # evidence is captured right after publish_weights: any later death
        # (verify/probe/checkpoint) still carries it; a death before the
        # receipt leaves it None.
        training_metrics: dict[str, Any] | None = None
        weight_ulp_metrics: dict[str, Any] | None = None
        try:
            # The phase interpreter executes this schedule's weight-swap
            # table verbatim (see weight_swap_phases): in COLOCATED_SLEEP the
            # generator is quiesced and hibernated before the optimizer step,
            # the trainer releases the training-memory block
            # (release_unused_memory) after the optimizer step and before
            # any wake, and the generator is woken in two phases around the
            # weight transfer — nothing generator-facing runs while it
            # sleeps, and publish only ever sees a weights-partially-awake
            # generator.
            new_version: int | None = None
            receipt: Any = None
            for phase in weight_swap_phases(self._schedule):
                phase_start = time.monotonic()
                if phase == "train":
                    new_version, training_metrics = await self._train_admitted(selection.admitted)
                elif phase == "pause":
                    await self._generator_service.pause(mode="wait", clear_cache=True)
                elif phase == "hibernate":
                    await self._generator_service.hibernate()
                elif phase == "release_train_memory":
                    # Trainer-side memory release: runs only after the
                    # optimizer step succeeded and before any generator wake,
                    # so vLLM gets its full GPU memory budget back for the
                    # wake. Legacy trainer seams without the method skip the
                    # phase, exactly like a missing train_with_metrics.
                    release_unused_memory = getattr(
                        self._trainer_service, "release_unused_memory", None
                    )
                    if callable(release_unused_memory):
                        await release_unused_memory()
                elif phase == "wake_for_publish":
                    await self._generator_service.wake_for_publish()
                elif phase == "publish":
                    receipt = await self._trainer_service.publish_weights(new_version)
                    weight_ulp_metrics = _extract_weight_ulp_metrics(receipt)
                elif phase == "complete_wakeup":
                    await self._generator_service.complete_wakeup()
                else:
                    raise RuntimeError(f"unknown weight-swap phase: {phase!r}")
                phases[phase] = time.monotonic() - phase_start
                if phase != "train":
                    phases["weight_sync"] += phases[phase]
            for key, seconds in (getattr(receipt, "timings", None) or {}).items():
                if key.endswith("_s"):
                    phases[f"publish/{key[:-2]}"] = seconds
            verify_start = time.monotonic()
            verification = await self._generator_service.verify_and_resume(new_version, receipt)
            phases["verify_and_resume"] = time.monotonic() - verify_start
            phases["weight_sync"] += phases["verify_and_resume"]
            if getattr(verification, "total_tensor_count", 0):
                training_metrics = {**(training_metrics or {}), **verification.verification_metrics()}
                for rpc in ("get_version_rpc", "checksum_rpc", "resume_rpc"):
                    phases[rpc] = training_metrics[f"weights/{rpc}_seconds"]
            probe = await self._generator_service.probe(new_version)
            if probe is None:
                raise RuntimeError("missing born-fresh probe")
            save_start = time.monotonic()
            await self._save_barrier(
                version=new_version,
                data_cursor=candidate_cursor,
                totals=candidate_totals,
                optimizer_updated=True,
                force_checkpoint=force_checkpoint,
                receipt=receipt,
                verification=verification,
            )
        except asyncio.CancelledError:
            # Cancellation after the optimizer update started leaves the
            # trainer/generator state unknowable: latch FAILED, re-raise,
            # and let the owner tear the run down.
            self._failed = True
            raise
        except Exception as exc:
            logger.exception("sync step failed mid-transaction; failing step")
            self._failed = True
            # Stay on the last fully verified version: a published-but-
            # unverified or unprobed version is never announced as committed.
            # The resolved groups — the training manifest the optimizer step
            # really produced, and the publish ULP evidence when a receipt
            # already existed — stay observable on the FAILED result.
            return _attach_rollout_evidence(
                StepResult(
                    RunState.FAILED,
                    self._version,
                    selection.accepted,
                    selection.excluded,
                    0,
                    False,
                    _describe(exc),
                    rewards,
                    training_metrics=training_metrics,
                    weight_ulp_metrics=weight_ulp_metrics,
                ),
                groups,
                include_groups=include_groups,
            )
        self._version = new_version
        self._data_cursor = candidate_cursor
        self._totals = candidate_totals
        return _attach_rollout_evidence(
            StepResult(
                RunState.COMMITTED,
                self._version,
                selection.accepted,
                selection.excluded,
                0,
                True,
                None,
                rewards,
                verification,
                probe,
                phase_seconds=finish(),
                training_metrics=training_metrics,
                weight_ulp_metrics=weight_ulp_metrics,
            ),
            groups,
            include_groups=include_groups,
        )
