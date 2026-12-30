"""Synchronous RL controller state machine (P2 Task 3).

One strictly serial transaction per step: group rollouts under the committed
policy version, advantage/batch filtering, the optimizer update, generator
quiesce, the weight commit, verified resume, a born-fresh probe and finally a
committed checkpoint barrier. There is no async queue, partial rollout or
hidden retry. A generator pool may route sibling requests across replicas, but
every replica joins the same quiesce/publish/verify/probe transaction. Rollouts
are awaited in sample order, so sibling concurrency never changes transaction
order.

Infrastructure failures carry no policy reward. A batch consisting solely
of explicit infrastructure failures returns a FAILED :class:`StepResult`
before classification or checkpointing. A failed result keeps the last
fully verified ``committed_version`` and records the reason in ``error``.
A failed controller latches and refuses every later step with
:class:`ControllerStateError` before touching any service. A
``asyncio.CancelledError`` that interrupts the commit path (from ``train``
onward) also latches FAILED, because the trainer/generator may be left with
a half-applied update. An interrupted training rollout can retry its serial
only after all local work has drained and no remote call is unaccounted for.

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
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from enum import Enum
from typing import Any

from titaninfra.config import GRPOConfig, PPOConfig, ScheduleMode, StreamTrainingConfig
from titaninfra.rl.algorithms import advantages_for_groups
from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.lineage import validate_stream_cursor
from titaninfra.rl.scheduling.adaptive_dispatch import AdaptiveDispatch, DispatchCost
from titaninfra.rl.scheduling.early_dispatch import EarlyDispatch
from titaninfra.rl.types import (
    Completion,
    RolloutGroup,
    RolloutStatus,
    Sample,
    TokenProvenance,
    WeightVerification,
)
from titaninfra.rl.vision import RenderedImage, placeholder_ranges, prepare_images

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
    ``group_size`` times the admitted prompt count. On failure ``committed_version``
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
    attached on request or when Lance recording needs the resolved rows.
    With Lance enabled, ``lance_admitted`` holds the final trainer selection
    (empty tuple for an empty selection, None before classification).
    ``lance_rejections`` follows raw group and sibling order, with None in
    admitted slots. Neither field implies the optimizer update committed.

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
    an on-policy commit, ``1`` for a bounded age-one commit. Synchronous
    live updates measure it after checking each returned policy version.
    Saved-group replay has no live request barrier and leaves it unset.
    The pipelined controller attaches the actual age at commit. Trailing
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
    checkpoint_saved: bool | None = field(default=None, kw_only=True)
    trained_version: int | None = field(default=None, kw_only=True)
    published_version: int | None = field(default=None, kw_only=True)
    lance_admitted: tuple[RolloutGroup, ...] | None = field(default=None, kw_only=True, repr=False)
    lance_columns: tuple[dict, ...] | None = field(default=None, kw_only=True, repr=False)
    lance_rejections: tuple[tuple[str | None, ...], ...] | None = field(default=None, kw_only=True, repr=False)
    rollout_metrics: dict | None = None
    rollout_groups: tuple[RolloutGroup, ...] | None = None
    training_metrics: dict | None = None
    weight_ulp_metrics: dict | None = None
    policy_age: int | None = None

    def __post_init__(self) -> None:
        if self.checkpoint_saved is not None and type(self.checkpoint_saved) is not bool:
            raise TypeError("checkpoint_saved must be a boolean or None")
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
    excluded_by_reason: dict[str, int]
    length_metrics: dict[str, int | float] = field(default_factory=dict)
    lance_rejections: tuple[tuple[str | None, ...], ...] | None = None

    def attach(self, result: StepResult, groups: Sequence[RolloutGroup], *, include_groups: bool) -> StepResult:
        return _attach_rollout_evidence(
            result, groups, include_groups=include_groups,
            excluded_by_reason=self.excluded_by_reason, length_metrics=self.length_metrics,
            lance_admitted=self.admitted if self.lance_rejections is not None else None,
            lance_rejections=self.lance_rejections,
        )


def _environment_seconds(intervals: Sequence[tuple[float, float]]) -> float:
    """Union of sibling waits on the single host's shared monotonic clock."""
    total = previous_end = 0.0
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, previous_end))
        previous_end = max(previous_end, end)
    return total


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


@contextmanager
def _preserve_step_failure(failure: BaseException | str | None, operation: str) -> Iterator[None]:
    """Keep cleanup failures visible without replacing the step's failure."""
    try:
        yield
    except Exception as cleanup_error:
        if failure is None:
            raise
        note = f"{operation} also failed: {_describe(cleanup_error)}"
        if isinstance(failure, BaseException):
            failure.add_note(note)
        logger.exception("%s", note)


def _is_gae_arm(algorithm: Any) -> bool:
    """Whether the algorithm is the actor-critic (gae) PPO arm."""
    return (
        isinstance(algorithm, PPOConfig)
        and algorithm.advantage_estimator == "gae"
    )


def _has_rollout_images(group: RolloutGroup) -> bool:
    return any(turn.images for rollout in group.rollouts for turn in rollout.turns)


def _validate_stream_images(group: RolloutGroup, source: tuple[RenderedImage, ...]) -> None:
    """Bind each single-turn image reply to the original prompt before dispatch."""
    if not source:
        if _has_rollout_images(group):
            raise ValueError("stream returned images without source images")
        return
    prompt = None
    for rollout in group.rollouts:
        if not rollout.turns and (rollout.is_truncated or not rollout.status.is_trainable):
            continue  # A rejected prompt or failed request can have no response.
        if len(rollout.turns) != 1:
            raise ValueError("streamed image replies require a single turn")
        (turn,) = rollout.turns
        if turn.images != source:
            raise ValueError("streamed reply differs from the source image bytes, grid or order")
        if turn.completion.routed_experts is not None:
            raise ValueError("Kimi image streaming does not support routed experts")
        if prompt is None:
            prompt = turn.prompt_token_ids
            try:
                placeholder_ranges(prompt, source)
            except ValueError as exc:
                raise ValueError(f"invalid image placeholders for streamed group {group.group_id!r}") from exc
        elif turn.prompt_token_ids != prompt:
            raise ValueError("streamed image sibling prompts differ")


def _validate_evaluation_samples(samples: Sequence[Sample], count: int) -> list[Sample]:
    if type(count) is not int or count < 1:
        raise ValueError("evaluation_prompts must be a positive integer")
    sample_list = list(samples)
    if len(sample_list) != count:
        raise ValueError(f"expected {count} global evaluation samples, got {len(sample_list)}")
    if not all(isinstance(sample, Sample) for sample in sample_list):
        raise TypeError("global evaluation samples must be Sample records")
    if len({sample.sample_id for sample in sample_list}) != count:
        raise ValueError("global evaluation sample IDs must be unique")
    return sample_list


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
    excluded_by_reason: dict[str, int],
    length_metrics: dict[str, int | float] | None = None,
    lance_admitted: tuple[RolloutGroup, ...] | None = None,
    lance_rejections: tuple[tuple[str | None, ...], ...] | None = None,
) -> StepResult:
    """Attach the diagnostics evidence of already-resolved groups.

    The metrics always summarize the real groups via
    :func:`summarize_rollout_groups`; the raw frozen groups are carried only
    on opt-in (they are the heavy artifact). ``dataclasses.replace`` keeps
    every other field — version, counts, rewards, verification, probe —
    untouched.
    """
    metrics = summarize_rollout_groups(groups, accepted_trajectories=result.accepted)
    metrics["excluded_by_reason"] = excluded_by_reason
    if length_metrics:
        metrics["length_penalty"] = length_metrics
    return replace(
        result,
        rollout_metrics=metrics,
        rollout_groups=tuple(groups) if include_groups or lance_rejections is not None else None,
        lance_admitted=lance_admitted,
        lance_rejections=lance_rejections,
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
    and anything that is not a :class:`~titaninfra.config.ScheduleMode`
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
        stream_training: StreamTrainingConfig | None = None,
        publication_check: Callable[[int, int, Any, Any, Any], None] | None = None,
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
        validate_stream_cursor(state)
        for key in ("policy_version", "data_cursor", "step_serial"):
            if key not in state:
                raise ValueError(f"initial_state is missing {key!r}")
        self._rollout_service = rollout_service
        self._trainer_service = trainer_service
        self._generator_service = generator_service
        self._algorithm = algorithm
        self._stream_training = stream_training
        self._publication_check = publication_check
        self._lance_admission = False
        self._version = _initial_int(state, "policy_version")
        self._dispatch_cost: DispatchCost | None = None
        self._early_dispatch = self._new_early_dispatch()
        self._data_cursor = _initial_int(state, "data_cursor")
        self._step_serial = _initial_int(state, "step_serial")
        self._diagnostic_serial = 0
        self._evaluation_active = False
        self._sync_step_active = False
        self._retry_sample_ids: tuple[str, ...] | None = None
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

    def enable_lance_admission(self) -> None:
        """Retain resolved groups and exact admission decisions from the first draw."""
        self._lance_admission = True

    def _new_early_dispatch(self) -> EarlyDispatch | None:
        config = self._stream_training
        if config is None or config.dispatch == "serial":
            return None
        if config.dispatch == "adaptive":
            return AdaptiveDispatch(
                self._trainer_service, self._version, config.groups_per_batch, config.ready_window,
                target=self._algorithm.num_prompts_per_step, cost=self._dispatch_cost,
            )
        return EarlyDispatch(self._trainer_service, self._version, config.groups_per_batch, config.ready_window)

    async def _abort_early_dispatch(self) -> None:
        dispatch = self._early_dispatch
        if dispatch is None or dispatch.task is None:
            self._early_dispatch = self._new_early_dispatch()
            return
        self._failed = True
        try:
            await dispatch.abort()
        except asyncio.CancelledError:
            # The shielded cleanup can still be running. Retain the dispatch
            # so the owner can join that same cleanup during shutdown.
            raise
        except BaseException:
            self._early_dispatch = None
            raise
        self._early_dispatch = None

    async def run_step(
        self, samples: Sequence[Sample], *, include_groups: bool = False, force_checkpoint: bool = False,
        refill: Callable[[int], Sequence[Sample]] | None = None,
    ) -> StepResult:
        """Run one synchronous step and return its terminal record.

        With ``include_groups=True`` the result additionally carries the raw
        resolved rollout groups; the lightweight ``rollout_metrics`` dict is
        always filled once the rollout phase resolved groups.
        """
        self._ensure_usable()
        limit = getattr(self._algorithm, "max_candidate_groups", None)
        if (limit is None) != (refill is None) or (refill is not None and not callable(refill)):
            raise ValueError("max_candidate_groups and a callable refill must be supplied together")
        sample_list = self._validate_draw_samples(samples)
        self._sync_step_active = True
        failure: BaseException | str | None = None
        try:
            result = await self._run_sync_draw(sample_list, include_groups, force_checkpoint, refill)
            if result.state is RunState.FAILED:
                failure = result.error
            return result
        except BaseException as exc:
            failure = exc
            raise
        finally:
            try:
                if self._early_dispatch is not None:
                    with _preserve_step_failure(failure, "Early stream abort"):
                        await self._abort_early_dispatch()
            finally:
                self._sync_step_active = False

    async def _run_sync_draw(
        self, sample_list: list[Sample], include_groups: bool, force_checkpoint: bool,
        refill: Callable[[int], Sequence[Sample]] | None,
    ) -> StepResult:
        target = len(sample_list)
        refill_started = False
        reading_refill = False
        started = time.monotonic()
        try:
            if refill is None:
                groups = await self._rollout_groups(sample_list)
            else:
                # Both waves share one serial and policy. Absolute stream
                # positions keep round-robin workers stable across resumes.
                groups = await self._rollout_groups(sample_list, start_index=self._data_cursor)
                failure = self._infra_failure(groups, include_groups=include_groups, abort_on_partial=True)
                if failure is not None:
                    return failure
                # Unshaped GRPO estimates each group independently. Keep
                # rejected groups in the final evidence and cursor count.
                missing = target - len(self._classify(groups).admitted)
                limit = getattr(self._algorithm, "max_candidate_groups", None)
                if limit is None:
                    raise ValueError("refill requires max_candidate_groups")
                count = min(missing, limit - target)
                if count:
                    refill_started = True
                    reading_refill = True
                    extra = list(refill(count))
                    reading_refill = False
                    if len(extra) > count:
                        raise ValueError(f"refill returned {len(extra)} samples for a limit of {count}")
                    if not all(isinstance(sample, Sample) for sample in extra):
                        raise TypeError("refill must return Sample records")
                    if extra:
                        sample_list.extend(extra)
                        replacements = await self._rollout_groups(
                            extra, serial=self._step_serial, start_index=self._data_cursor + target
                        )
                        groups.extend(replacements)
                        failure = self._infra_failure(groups, include_groups=include_groups, abort_on_partial=True)
                        if failure is not None:
                            return failure
        except asyncio.CancelledError:
            if refill_started:
                # The first wave already resolved. Only a barrier restore
                # can replay both the stream and the consumed request IDs.
                self._failed = True
            raise
        except (TypeError, ValueError):
            # Contract violations from the rollout seam are loud: latch and
            # re-raise instead of becoming a FAILED result.
            self._failed = True
            raise
        except BaseException as exc:
            if reading_refill:
                # The source may have yielded some samples before failing.
                # Only the caller knows those IDs. Keep the committed cursor
                # intact and let it record the original error and attempted IDs.
                self._failed = True
                raise
            if not isinstance(exc, Exception):
                raise
            logger.exception("sync step aborted during rollout; failing step")
            self._failed = True
            # No draw was committed, including any initial wave.
            total = self._algorithm.group_size * len(sample_list)
            return StepResult(RunState.FAILED, self._version, 0, 0, total, False, _describe(exc))
        # The live rollout seam validated every sibling against the requested
        # version. Capture age before the optimizer advances the policy.
        age = self._version - groups[0].rollouts[0].policy_version
        result = await self._commit_groups(
            groups,
            num_new_samples=len(sample_list),
            rollout_window=(started, time.monotonic()),
            force_checkpoint=force_checkpoint,
            include_groups=include_groups,
        )
        if result.state is RunState.COMMITTED and result.optimizer_updated:
            result = replace(result, policy_age=age)
        return result

    async def freeze_step(
        self,
        samples: Sequence[Sample],
        *,
        include_groups: bool = False,
        request_seed: int | None = None,
        evaluation_prompts: int | None = None,
    ) -> StepResult:
        """Diagnostic rollouts under the frozen policy with a born-fresh probe.

        Runs group rollouts and the usual batch classification, then probes
        the unchanged committed version. Diagnostic group ids have their own
        serial namespace and never advance the persistent training serial.
        Never calls ``train`` or ``publish_weights`` and never pauses/verifies:
        the optimizer and the whole weight-swap path stay untouched.
        ``include_groups`` mirrors :meth:`run_step`: the metrics dict is
        always filled once groups resolved; the raw groups ride along only
        on opt-in. An explicit evaluation prompt count admits one complete
        frozen evaluation without changing the training batch contract.
        """
        self._ensure_usable()
        if evaluation_prompts is None:
            sample_list = self._validate_samples(samples)
            return await self._freeze_samples(sample_list, include_groups, request_seed)
        sample_list = _validate_evaluation_samples(samples, evaluation_prompts)
        self._evaluation_active = True
        try:
            return await self._freeze_samples(sample_list, include_groups, request_seed)
        finally:
            self._evaluation_active = False

    async def _freeze_samples(
        self, sample_list: list[Sample], include_groups: bool, request_seed: int | None
    ) -> StepResult:
        total = self._algorithm.group_size * len(sample_list)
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
        return await self._finish_frozen_groups(groups, include_groups=include_groups)

    async def _finish_frozen_groups(
        self, groups: list[RolloutGroup], *, include_groups: bool, probe: bool = True
    ) -> StepResult:
        failure = self._infra_failure(groups, include_groups=include_groups)
        if failure is not None:
            return failure
        selection = self._classify(groups)
        try:
            if probe:
                await self._generator_service.probe(self._version)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("freeze-policy probe failed; failing diagnostic")
            self._failed = True
            return selection.attach(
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
        return selection.attach(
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
        if self._retry_sample_ids is not None:
            raise ControllerStateError("cannot commit saved groups while a cancelled draw awaits retry")
        saved = list(groups)
        for group in saved:
            if not isinstance(group, RolloutGroup):
                self._failed = True
                raise TypeError(
                    "saved groups must be RolloutGroup records, "
                    f"got {type(group).__name__}"
                )
            if self._stream_training is not None and _has_rollout_images(group):
                self._failed = True
                raise ValueError("streamed image replay requires source samples through run_step")
        self._sync_step_active = True
        try:
            return await self._commit_groups(saved)
        finally:
            self._sync_step_active = False

    def _ensure_usable(self) -> None:
        if self._failed:
            raise ControllerStateError(
                "sync controller already reached a FAILED terminal state; "
                "refusing further steps"
            )
        if self._evaluation_active:
            raise ControllerStateError("refusing other controller work during a frozen global evaluation")
        if self._sync_step_active:
            raise ControllerStateError("a synchronous training step is already in flight")

    def _validate_draw_samples(self, samples: Sequence[Sample]) -> list[Sample]:
        batch = self._validate_samples(samples)
        if self._retry_sample_ids is not None and tuple(s.sample_id for s in batch) != self._retry_sample_ids:
            raise ControllerStateError("cancelled draw must retry the same ordered sample ids")
        return batch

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
        source_images = None
        if self._stream_training is not None and not self._evaluation_active:
            # Snapshot before handing the sample's mutable message blocks to
            # the rollout service. Use the same normalization as KimiVLRenderer.
            source_images = prepare_images([dict(message) for message in sample.messages])
        try:
            group = await self._rollout_service.run_group(sample, group_id, group_size, version, **options)
        except RolloutPolicyError as exc:
            raise RolloutPolicyError(f"rollout group {group_id!r}, sample {sample.sample_id!r}: {exc}") from exc
        if not isinstance(group, RolloutGroup):
            raise TypeError(
                f"rollout group {group_id!r}, sample {sample.sample_id!r}: "
                f"rollout service must return RolloutGroup, got {type(group).__name__}"
            )
        if (group.group_id, group.sample_id) != (group_id, sample.sample_id):
            raise ValueError(
                f"rollout identity mismatch: requested group {group_id!r}, sample {sample.sample_id!r}; "
                f"received group {group.group_id!r}, sample {group.sample_id!r}"
            )
        for index, rollout in enumerate(group.rollouts):
            if rollout.sample_id != sample.sample_id:
                raise ValueError(
                    f"rollout group {group_id!r} sibling {index} has sample_id {rollout.sample_id!r}, "
                    f"expected {sample.sample_id!r}"
                )
            if rollout.policy_version != version:
                raise RolloutPolicyError(
                    f"rollout group {group_id!r}, sample {sample.sample_id!r}, sibling {index}: "
                    f"policy_version mismatch: requested {version}, rollout has {rollout.policy_version}"
                )
        request_ids = [turn.completion.request_id for rollout in group.rollouts for turn in rollout.turns]
        if len(request_ids) != len(set(request_ids)):
            raise ControllerStateError(
                f"rollout group {group_id!r}, sample {sample.sample_id!r} contains duplicate request ids"
            )
        if len(group.rollouts) != group_size:
            raise ValueError(
                f"rollout group {group.group_id!r}, sample {sample.sample_id!r}: "
                f"received {len(group.rollouts)}, expected group_size={group_size}"
            )
        if source_images is not None:
            _validate_stream_images(group, source_images)
        return group

    async def _rollout_groups(
        self,
        sample_list: list[Sample],
        *,
        serial: int | None = None,
        group_prefix: str = "g",
        start_index: int = 0,
        request_seed: int | None = None,
    ) -> list[RolloutGroup]:
        # Explicit serials belong to diagnostics or the async FIFO. Their
        # owners, not this synchronous draw, control those lifetimes.
        owns_serial = serial is None
        if serial is None:
            self._step_serial += 1
            serial = self._step_serial
            self._retry_sample_ids = None
        group_size = self._algorithm.group_size
        version = self._version

        early = self._early_dispatch if owns_serial else None
        completed: set[int] = set()
        ready: dict[int, RolloutGroup] = {}
        offered: list[RolloutGroup] = []
        next_index = 0

        def offer_ready(index: int, group: RolloutGroup) -> None:
            nonlocal next_index
            if early is None:
                return
            completed.add(index)
            while next_index in completed:
                next_index += 1
            if next_index == len(sample_list):
                if isinstance(early, AdaptiveDispatch):
                    early.offer(offered, progress=len(completed))
                return  # The final selection flushes all remaining groups in source order.
            for admitted in self._classify((group,)).admitted:
                ready[index] = admitted
            limit = next_index + (early.ready_window or 1)
            eligible = sorted(i for i in ready if i < limit)
            if isinstance(early, AdaptiveDispatch):
                offered.extend(ready.pop(i) for i in eligible)
                early.offer(offered, progress=len(completed))
                return
            count = len(eligible) - len(eligible) % early.groups_per_batch
            if count:
                offered.extend(ready.pop(i) for i in eligible[:count])
                early.offer(offered)

        async def rollout(index: int) -> RolloutGroup:
            group_id = f"{group_prefix}{serial}-{start_index + index}"
            group = await self._rollout_one_group(
                sample_list[index], group_id, group_size, version, request_seed=request_seed,
            )
            if early is not None:
                offer_ready(index, group)
            return group

        tasks = []
        try:
            if self._max_concurrent_rollout_groups == 1:
                return [await rollout(index) for index in range(len(sample_list))]
            # One limiter across the frozen backlog. Gather restores input order.
            semaphore = asyncio.Semaphore(self._max_concurrent_rollout_groups)

            async def bounded_group(index: int) -> RolloutGroup:
                async with semaphore:
                    return await rollout(index)

            for index in range(len(sample_list)):
                tasks.append(asyncio.create_task(bounded_group(index)))
            return list(await asyncio.gather(*tasks))
        except BaseException as exc:
            # Cancel and await every inflight group before letting the
            # original exception (rollout failure, contract violation or
            # external cancellation) propagate; cleanup never relies on
            # event-loop teardown, so no failed step ever leaks into a
            # partial training transaction.
            for task in tasks:
                task.cancel()
            try:
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
            except BaseException:
                if owns_serial:
                    self._failed = True
                raise
            if owns_serial and isinstance(exc, asyncio.CancelledError):
                # A chained cancellation can hide a sibling failure. Never
                # reuse its IDs, or those of an unacknowledged actor RPC.
                if (
                    self._failed
                    or self._committing_batch_serial is not None
                    or self._step_serial != serial
                    or any(not task.done() or (not task.cancelled() and task.exception() is not None) for task in tasks)
                    or getattr(self._rollout_service, "active_groups", ())
                    or getattr(self._rollout_service, "cancellation_confirms_drain", True) is not True
                ):
                    self._failed = True
                else:
                    self._retry_sample_ids = tuple(sample.sample_id for sample in sample_list)
                    self._step_serial -= 1
            raise

    def _infra_failure(
        self, groups: Sequence[RolloutGroup], *, include_groups: bool, abort_on_partial: bool = False,
    ) -> StepResult | None:
        if not abort_on_partial and any(
            rollout.status is not RolloutStatus.ERROR_INFRA for group in groups for rollout in group.rollouts
        ):
            return None

        failed = sum(
            rollout.status is RolloutStatus.ERROR_INFRA for group in groups for rollout in group.rollouts
        )
        if not failed:
            return None
        total = sum(len(group.rollouts) for group in groups)
        affected = ", ".join(f"{group.group_id!r} (sample {group.sample_id!r})" for group in groups)
        # Keep the first available concrete cause in stable sample and sibling order.
        cause = next(
            (
                f"{rollout.infra_error} in {group.group_id!r} sibling {index}"
                for group in groups
                for index, rollout in enumerate(group.rollouts)
                if rollout.infra_error
            ),
            "the rollout service reported ERROR_INFRA without further detail",
        )
        error = (
            f"Rollout infrastructure failure affected {failed}/{total} slots across {affected}. First cause: {cause}"
        )
        self._failed = True
        logger.error("%s", error)
        reason = "all_infra_failure" if failed == total else "infra_abort"
        return _attach_rollout_evidence(
            StepResult(
                RunState.FAILED, self._version, 0, total, 0, False, error,
                _record_rewards(groups),
            ),
            groups,
            include_groups=include_groups,
            excluded_by_reason={reason: total},
            lance_rejections=tuple((reason,) * len(g.rollouts) for g in groups) if self._lance_admission else None,
        )

    def _classify(self, groups: Sequence[RolloutGroup]) -> _BatchSelection:
        """Estimate on complete trajectories and retain original sibling identities.

        Infrastructure failures still invalidate a whole group. A length
        finish removes only that trajectory, even if it has a rubric score.
        GRPO needs group-local signal, PPO batch_mean uses one pre-DP pool,
        and GAE only needs behavior targets and episode rewards.
        """
        gae_arm = _is_gae_arm(self._algorithm)
        slots = sum(len(group.rollouts) for group in groups)
        # Attribute each excluded slot to its first failed admission gate.
        # A single failed sibling can disqualify its remaining candidates.
        reasons = {
            "length": 0,
            "budget_cutoff": 0,
            "group_status": 0,
            "group_missing_reward": 0,
            "group_missing_behavior": 0,
            "zero_variance": 0,
            "no_advantage": 0,
        }
        trainable: list[RolloutGroup] = []
        views: list[RolloutGroup] = []
        # Record decisions at their actual gates. Replaying the estimator on a
        # subset would lose PPO batch context and can change its decision.
        rows: list[list[str | None]] | None = [] if self._lance_admission else None
        estimator_rows: list[list[str | None]] | None = [] if self._lance_admission else None
        for group in groups:
            indices = group.candidate_indices
            candidate_set = set(indices)
            row: list[str | None] | None = None
            if rows is not None:
                row = [None] * len(group.rollouts)
                rows.append(row)
            for index, rollout in enumerate(group.rollouts):
                if rollout.has_length_finish:
                    reason = "length"
                elif rollout.status.is_truncated or rollout.status is RolloutStatus.FIRST_PROMPT_TOO_LONG:
                    reason = "budget_cutoff"
                elif index not in candidate_set:
                    reason = "group_status"
                else:
                    continue
                reasons[reason] += 1
                if row is not None:
                    row[index] = reason
            has_group_fault = any(
                not rollout.status.is_trainable
                and rollout.status
                not in {
                    RolloutStatus.TRUNCATED_PROMPT_TOO_LONG,
                    RolloutStatus.FIRST_PROMPT_TOO_LONG,
                }
                for rollout in group.rollouts
            )
            candidates = () if has_group_fault else tuple(group.rollouts[i] for i in indices)
            group_reason = None
            if not candidates:
                group_reason = "group_status"
            elif any(r.reward is None for r in candidates):
                group_reason = "group_missing_reward"
            elif gae_arm and not all(_has_behavior_tokens(r) for r in candidates):
                group_reason = "group_missing_behavior"
            if group_reason is not None:
                reasons[group_reason] += len(indices)
                if row is not None:
                    for index in indices:
                        row[index] = group_reason
                continue
            trainable.append(group)
            if not gae_arm:
                if estimator_rows is not None and row is not None:
                    estimator_rows.append(row)
                # This compact view never crosses the trainer boundary.
                views.append(
                    group if len(indices) == len(group.rollouts)
                    else replace(group, rollouts=candidates, advantages=None)
                )

        length_metrics: dict[str, int | float] = {}
        if gae_arm:
            admitted = trainable
        else:
            admitted = []
            estimates = advantages_for_groups(views, self._algorithm, length_metrics=length_metrics) if views else ()
            for position, (group, values) in enumerate(zip(trainable, estimates, strict=True)):
                if values is None:
                    # PPO may use batch-wide centering. Attribute a flat group
                    # only if the estimator really excluded it.
                    scores = {group.rollouts[i].reward.reward for i in group.candidate_indices}
                    reason = "zero_variance" if len(scores) == 1 else "no_advantage"
                    reasons[reason] += len(group.candidate_indices)
                    if estimator_rows is not None:
                        for index in group.candidate_indices:
                            estimator_rows[position][index] = reason
                    continue
                aligned: list[float | None] = [None] * len(group.rollouts)
                for index, advantage in zip(group.candidate_indices, values, strict=True):
                    aligned[index] = advantage
                admitted.append(replace(group, advantages=tuple(aligned)))

        accepted = sum(len(group.candidate_indices) for group in admitted)
        return _BatchSelection(
            tuple(admitted), accepted, slots - accepted, reasons, length_metrics,
            lance_rejections=tuple(map(tuple, rows)) if rows is not None else None,
        )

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
    ) -> bool | None:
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
            return await self._persist_barrier(
                state, optimizer_updated=optimizer_updated, force=True
            )
        return await self._persist_barrier(state, optimizer_updated=optimizer_updated)

    async def _persist_barrier(
        self, state: Mapping[str, Any], *, optimizer_updated: bool, force: bool = False
    ) -> bool | None:
        """Persist one committed-barrier snapshot built by ``_save_barrier``.

        The sync path awaits this inline. A pipelined subclass may defer the
        RPC, but ``state`` is always the commit-time snapshot constructed by
        ``_save_barrier`` — implementations must never rebuild it from later
        controller state.
        """
        return await self._trainer_service.save_checkpoint(
            state, optimizer_updated=optimizer_updated, **({"force": True} if force else {})
        )

    async def _train_admitted(
        self, admitted: Sequence[RolloutGroup]
    ) -> tuple[int, dict[str, Any] | None, tuple[dict, ...] | None]:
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
        batches: Sequence[Any] = admitted
        dispatch = self._early_dispatch
        if dispatch is not None and dispatch.task is not None:
            try:
                result = await dispatch.finish(admitted, self._version)
            except BaseException as exc:
                with _preserve_step_failure(exc, "Early stream abort"):
                    await self._abort_early_dispatch()
                raise
            self._early_dispatch = None
            return self._training_receipt(result, "finalize_stream")
        if isinstance(dispatch, AdaptiveDispatch):
            dispatch.whole(admitted)
        if self._stream_training is None or dispatch is not None:
            train_with_metrics = getattr(self._trainer_service, "train_with_metrics", None)
        else:
            # Preserve sibling and source order across dispatches. Only the
            # optimizer boundary produces a version and publication receipt.
            size = self._stream_training.groups_per_batch
            batches = tuple(tuple(admitted[i:i + size]) for i in range(0, len(admitted), size))
            train_with_metrics = self._trainer_service.train_stream_with_metrics
            if not callable(train_with_metrics):
                raise RuntimeError("stream_training requires train_stream_with_metrics")
        if callable(train_with_metrics):
            result = await train_with_metrics(batches, self._version)
            return self._training_receipt(result, "train_with_metrics")
        policy_version = await self._trainer_service.train(admitted, self._version)
        expected = self._version + 1
        if type(policy_version) is not int or policy_version != expected:
            raise RuntimeError(f"trainer train expected policy_version {expected}, got {policy_version!r}")
        return policy_version, None, None

    def _training_receipt(self, result: Any, method: str) -> tuple[int, dict[str, Any] | None, tuple[dict, ...] | None]:
        policy_version = getattr(result, "policy_version", None)
        manifest = getattr(result, "metrics", None)
        expected = self._version + 1
        if type(policy_version) is not int or policy_version != expected:
            raise RuntimeError(f"trainer {method} expected policy_version {expected}, got {policy_version!r}")
        if manifest is not None and not isinstance(manifest, Mapping):
            raise TypeError(
                "trainer train_with_metrics metrics must be a mapping or None, "
                f"got {type(manifest).__name__}"
            )
        columns = getattr(result, "lance_columns", None) if self._lance_admission else None
        return policy_version, (dict(manifest) if manifest is not None else None), columns

    async def _commit_groups(
        self,
        groups: Sequence[RolloutGroup],
        *,
        num_new_samples: int = 0,
        force_checkpoint: bool = False,
        include_groups: bool = False,
        rollout_window: tuple[float, float] | None = None,
    ) -> StepResult:
        failure = self._infra_failure(groups, include_groups=include_groups)
        if failure is not None:
            return failure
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
                saved = await self._save_barrier(
                    version=self._version,
                    data_cursor=candidate_cursor,
                    totals=candidate_totals,
                    optimizer_updated=False,
                    force_checkpoint=force_checkpoint,
                )
            except asyncio.CancelledError:
                self._failed = True
                raise
            except Exception as exc:
                logger.exception("empty-step checkpoint failed; failing step")
                self._failed = True
                return selection.attach(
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
            if isinstance(self._early_dispatch, AdaptiveDispatch) and not self._early_dispatch.task:
                # Empty draws have no timing sample. Clear their readiness progress.
                self._early_dispatch = self._new_early_dispatch()
            return selection.attach(
                StepResult(
                    RunState.COMMITTED,
                    self._version,
                    selection.accepted,
                    selection.excluded,
                    0,
                    False,
                    None,
                    rewards,
                    checkpoint_saved=saved,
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
        columns = None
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
            published_version = None
            receipt: Any = None
            for phase in weight_swap_phases(self._schedule):
                phase_start = time.monotonic()
                if phase == "train":
                    dispatch = self._early_dispatch
                    new_version, training_metrics, columns = await self._train_admitted(selection.admitted)
                    if isinstance(dispatch, AdaptiveDispatch):
                        training_metrics = {
                            **(training_metrics or {}),
                            "stream/adaptive_decisions": dispatch.decisions,
                            "stream/progress_interval_s": dispatch.progress_interval,
                        }
                    if dispatch is not None and dispatch.task is not None:
                        intervals = dispatch.backward_intervals
                        phases["early_backward"] = sum(end - start for start, end in intervals)
                        phases["early_overlap"] = sum(
                            max(0.0, min(rollout_end, end) - max(started, start)) for start, end in intervals
                        )
                        training_metrics = {
                            **(training_metrics or {}),
                            "stream/early_backward_intervals": [list(interval) for interval in intervals],
                            "stream/early_group_ids": dispatch.batch_ids,
                        }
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
            if verification is not None:
                published_version = new_version
            phases["verify_and_resume"] = time.monotonic() - verify_start
            phases["weight_sync"] += phases["verify_and_resume"]
            if getattr(verification, "total_tensor_count", 0):
                training_metrics = {**(training_metrics or {}), **verification.verification_metrics()}
                for rpc in ("get_version_rpc", "checksum_rpc", "resume_rpc"):
                    phases[rpc] = training_metrics[f"weights/{rpc}_seconds"]
            probe = await self._generator_service.probe(new_version)
            if probe is None:
                raise RuntimeError("missing born-fresh probe")
            if self._publication_check is not None:
                self._publication_check(self._version, new_version, receipt, verification, probe)
            save_start = time.monotonic()
            saved = await self._save_barrier(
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
            return selection.attach(
                StepResult(
                    RunState.FAILED,
                    self._version,
                    selection.accepted,
                    selection.excluded,
                    0,
                    False,
                    _describe(exc),
                    rewards,
                    trained_version=new_version,
                    published_version=published_version,
                    training_metrics=training_metrics,
                    weight_ulp_metrics=weight_ulp_metrics,
                ),
                groups,
                include_groups=include_groups,
            )
        self._version = new_version
        if self._stream_training is not None and self._stream_training.dispatch == "adaptive":
            # Timers are scheduling hints. A failed publication or save never trains the predictor.
            self._dispatch_cost = DispatchCost.from_metrics(training_metrics) or self._dispatch_cost
        if self._stream_training is not None:
            self._early_dispatch = self._new_early_dispatch()
        self._data_cursor = candidate_cursor
        self._totals = candidate_totals
        return selection.attach(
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
                trained_version=new_version,
                published_version=published_version,
                checkpoint_saved=saved,
                training_metrics=training_metrics,
                lance_columns=columns,
                weight_ulp_metrics=weight_ulp_metrics,
            ),
            groups,
            include_groups=include_groups,
        )
