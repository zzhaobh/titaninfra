"""Contract tests for the on-policy pipelined controller (pipeline Task 2).

Expected production interface (``titaninfra.rl.scheduling.pipelined``):

* ``PipelinedController(rollout_service, trainer_service, generator_service,
  algorithm, *, schedule=ScheduleMode.STATIC_DISJOINT, ...)`` uses the
  selected synchronous phase table. Its public surface is
  ``prepare_step(samples, *, include_groups=False) -> PreparedBatch``,
  ``commit_prepared(batch) -> PipelineCommit``,
  ``wait_checkpoint(commit) -> StepResult`` and
  ``aclose(timeout_seconds)``. The inherited synchronous entry points
  (``run_step``, ``commit_saved_groups``) refuse loudly with
  :class:`~titaninfra.rl.scheduling.controller.ControllerStateError`.
* ``PreparedBatch`` / ``PipelineCommit`` are frozen, slotted dataclasses.
  ``PreparedBatch`` carries ``samples``, ``groups``, ``policy_version``,
  ``batch_serial``, ``started_ns`` and ``finished_ns``; ``PipelineCommit``
  carries ``result``, ``pre_commit_version``, ``batch_serial`` and
  ``save_started_ns`` (``None`` when no deferred save was scheduled).
* Admission: one prepared batch maximum. The batch's slots are held from the
  start of its rollout until its commit's install/verify/probe completes;
  only then is the next prepare admitted (the real overlap is the next
  prepare against the current DCP save, never training against a save).
* On-policy age 0: ``commit_prepared`` asserts every rollout's policy version
  equals the batch version equals the committed in-memory version, and a
  stale batch fails before the trainer is invoked.
* Durability: ``commit_prepared`` internally awaits the previous deferred
  save before any training (never relying on facade ordering);
  ``_persist_barrier`` defers only ``optimizer_updated=True`` persistence
  (vacuous sidecar saves stay inline) and the deferred RPC reads only the
  commit-time snapshot built by the base ``_save_barrier`` — never live
  controller state. ``wait_checkpoint`` returns the commit's ``StepResult``
  only after the deferred save succeeded; a failed save is reconstructed as
  FAILED with the pre-commit version, keeps the real training/rollout
  evidence, drops the verification/probe claims that never reached
  durability, cancels and drains the in-flight next prepare and latches the
  controller. A commit whose transaction failed before any save returns its
  FAILED result unchanged.
* Lifecycle: a failed prepare never clears the previous commit's pending
  durability; external cancellation, generator failure and ``aclose`` leave
  no prepared task, in-flight save or slot lease behind. A second concurrent
  ``commit_prepared`` is refused with a ``RuntimeError`` before the trainer
  (one commit in flight at a time; the serial facade flow is unchanged), and
  ``wait_checkpoint`` accepts only the exact commit object the controller
  issued for the pending save — a forged ``PipelineCommit`` reusing the same
  ``batch_serial`` is rejected. ``aclose`` cancels and drains an in-flight
  prepare *and* commit under one shared shutdown deadline (a
  cancellation-resistant task is abandoned at the deadline, never allowed to
  hang close), then bounded-awaits or cancels the remaining save; cancelling
  a commit that is parked on the previous save never destroys that save's
  durability.
* Structured timing logs on the ``titaninfra.rl.scheduling.pipelined`` logger:
  ``rl_pipeline event=<name> batch=<serial> version=<version> ts_ns=<monotonic
  ns>`` for ``prepare_start``/``prepare_done``/``train_start``/``train_end``/
  ``save_scheduled``/``save_done``/``gate_open`` (Task 3's overlap verifier
  consumes these).

Bounded age one (age-1 Task 2) adds, on top of the unchanged age-0 contract:

* ``PipelinedController(..., max_policy_age=0|1)`` — a strict integer
  (booleans/floats/strings/None rejected, anything outside {0, 1} rejected);
  the default 0 keeps the P3a behavior byte-identical.
* ``commit_prepared(batch, *, lookahead_samples=None)``: age 0 rejects
  ``lookahead_samples`` loudly before the transaction. Age 1 starts exactly
  one lookahead prepare at the train-start seam under the pre-publish
  version, drains it before the pause phase (no generation crosses into the
  weight swap), and carries it on the commit as ``next_prepared`` (or its
  failure as ``next_error``, never failing the current valid commit).
* Consumption-time age ``pre_commit_version - batch.policy_version`` is
  validated before the trainer — 0 or 1 admitted, anything else a loud
  ``ValueError`` + latch — every rollout must carry the batch version, and
  the actual age is attached to the ``StepResult`` as ``policy_age`` and, for
  an age-1 recipe, logged as ``rl_pipeline event=commit ... age=<n>``.
* At most one committing batch plus one lookahead (2P group slots): the
  committing batch is detached from the admission registry for its
  transaction but keeps its slots through the probe, the lookahead stays
  admitted until its own commit, and the committing batch's durable barrier
  keeps its own serial even after the lookahead increments the live serial.
* Vacuous steps start no lookahead and do not advance the age; generator
  death, save failure, cancellation and close cancel/drain/discard both
  batches under the same bounded budget without a durable false point.

These tests are fake-service only: no Monarch, no vLLM, no torch.
"""

import asyncio
import dataclasses
import logging
import re
from types import SimpleNamespace

import pytest

from titaninfra.config import GRPOConfig, ScheduleMode
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.scheduling.controller import (
    ControllerStateError,
    RunState,
    StepResult,
)
from titaninfra.rl.scheduling.pipelined import (
    PipelineCommit,
    PipelinedController,
    PreparedBatch,
)
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    Sample,
    Turn,
)

_GROUP_SIZE = 2
_NUM_PROMPTS = 2
_SAMPLES = (
    Sample(sample_id="s1", messages=({"role": "user", "content": "1+1?"},), metadata={"answer": "2"}),
    Sample(sample_id="s2", messages=({"role": "user", "content": "2+2?"},), metadata={"answer": "4"}),
)
_ADMITTED_REWARDS = {"s1": (1.0, 0.0), "s2": (1.0, 0.0)}
_ZERO_VARIANCE_REWARDS = {"s1": (1.0, 1.0), "s2": (0.5, 0.5)}


def _completion(request_id: str, policy_version: int) -> Completion:
    return Completion(
        token_ids=(91, 17),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason="stop",
        policy_version=policy_version,
        request_id=request_id,
        message={"role": "assistant", "content": "ok"},
    )


def _group(sample_id, group_id, rewards, policy_version) -> RolloutGroup:
    return RolloutGroup(
        group_id=group_id,
        sample_id=sample_id,
        rollouts=tuple(
            Rollout(
                sample_id=sample_id,
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(Turn(completion=_completion(f"{group_id}-{index}", policy_version)),),
                reward=RubricOutput(reward=reward),
            )
            for index, reward in enumerate(rewards)
        ),
    )


class _FakeRolloutService:
    """Rollout seam; ``version_override`` stamps groups with a wrong version."""

    def __init__(self, events, rewards_by_sample):
        self._events = events
        self._rewards = rewards_by_sample
        self.fail = None
        self.entered = None  # asyncio.Event set on the first rollout call
        self.gate = None  # asyncio.Event awaited before answering
        self.version_override = None
        self.cancel_swallow_budget = 0  # swallow this many cancellations, then re-raise
        self.swallowed_cancels = 0

    async def run_group(self, sample, group_id, group_size, policy_version):
        self._events.append(("rollout", sample.sample_id, group_id, group_size, policy_version))
        if self.entered is not None:
            self.entered.set()
        if self.cancel_swallow_budget:
            await _resist_cancellation(self)
        if self.gate is not None:
            await self.gate.wait()
        if self.fail is not None:
            raise self.fail
        version = self.version_override if self.version_override is not None else policy_version
        return _group(sample.sample_id, group_id, self._rewards[sample.sample_id], version)


async def _resist_cancellation(fake):
    """Park until cancelled more than ``cancel_swallow_budget`` times.

    Simulates a wedged service call that ignores cancellation: each
    CancelledError is swallowed until the budget is exhausted, so a teardown
    that drains without a bound would hang forever.
    """
    while True:
        try:
            await asyncio.sleep(3600)
            return
        except asyncio.CancelledError:
            fake.swallowed_cancels += 1
            if fake.swallowed_cancels > fake.cancel_swallow_budget:
                raise


class _FakeTrainerService:
    def __init__(self, events):
        self._events = events
        self.received_groups = []
        self.saved_states = []
        self.save_calls = 0
        self.save_forces = []
        self.fail_train = None
        self.fail_save = None
        self.save_entered = None  # asyncio.Event set when a save RPC starts
        self.save_gate = None  # asyncio.Event awaited before the save completes
        self.train_entered = None  # asyncio.Event set when a train RPC starts
        self.train_gate = None  # asyncio.Event awaited before the train completes
        self.cancel_swallow_budget = 0  # swallow this many cancellations, then re-raise
        self.swallowed_cancels = 0

    async def train(self, groups, expected_version):
        groups = list(groups)
        self.received_groups.append(groups)
        self._events.append(("train", tuple(group.group_id for group in groups), expected_version))
        if self.fail_train is not None:
            raise self.fail_train
        return expected_version + 1

    async def train_with_metrics(self, groups, expected_version):
        groups = list(groups)
        self.received_groups.append(groups)
        self._events.append(
            ("train_with_metrics", tuple(group.group_id for group in groups), expected_version)
        )
        if self.cancel_swallow_budget:
            if self.train_entered is not None:
                self.train_entered.set()
            await _resist_cancellation(self)
        if self.train_entered is not None:
            self.train_entered.set()
        if self.train_gate is not None:
            await self.train_gate.wait()
        if self.fail_train is not None:
            raise self.fail_train
        return SimpleNamespace(policy_version=expected_version + 1, metrics={"loss": 1.5})

    async def release_unused_memory(self):
        self._events.append(("release_unused_memory",))

    async def publish_weights(self, version):
        self._events.append(("publish", version))
        return f"receipt-v{version}"

    async def save_checkpoint(self, state, *, optimizer_updated=True, force=False):
        self.save_calls += 1
        self.save_forces.append(force)
        self._events.append(
            ("save_checkpoint_start", state["step_serial"], state["policy_version"], optimizer_updated)
        )
        if self.save_entered is not None:
            self.save_entered.set()
        if self.save_gate is not None:
            await self.save_gate.wait()
        if self.fail_save is not None:
            raise self.fail_save
        self.saved_states.append(state)
        self._events.append(("save_checkpoint_done", state["step_serial"]))


class _FakeGeneratorService:
    def __init__(self, events):
        self._events = events
        self.fail_probe = None
        self.probe_entered = None  # asyncio.Event set when a probe starts
        self.probe_gate = None  # asyncio.Event awaited before the probe answers

    async def pause(self, mode="wait", clear_cache=True):
        self._events.append(("pause", mode, clear_cache))

    async def hibernate(self):
        self._events.append(("hibernate",))

    async def wake_for_publish(self):
        self._events.append(("wake_for_publish",))

    async def complete_wakeup(self):
        self._events.append(("complete_wakeup",))

    async def verify_and_resume(self, version, receipt):
        self._events.append(("verify", version, receipt))

    async def probe(self, version):
        self._events.append(("probe", version))
        if self.probe_entered is not None:
            self.probe_entered.set()
        if self.probe_gate is not None:
            await self.probe_gate.wait()
        if self.fail_probe is not None:
            raise self.fail_probe
        return _completion(f"rl-probe-v{version}-1", version)


def _services(rewards_by_sample=_ADMITTED_REWARDS):
    events = []
    return SimpleNamespace(
        events=events,
        rollout=_FakeRolloutService(events, rewards_by_sample),
        trainer=_FakeTrainerService(events),
        generator=_FakeGeneratorService(events),
    )


@pytest.fixture(params=[ScheduleMode.STATIC_DISJOINT, ScheduleMode.COLOCATED_SLEEP])
def physical_schedule(request):
    return request.param


def _controller(services, initial_state=None, max_policy_age=0, schedule=ScheduleMode.STATIC_DISJOINT):
    algorithm = GRPOConfig(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
    )
    kwargs = {"initial_state": initial_state, "schedule": schedule}
    if max_policy_age:
        # Passed only when set so the age-0 tests below also run against a
        # controller whose constructor predates the age-1 parameter (RED).
        kwargs["max_policy_age"] = max_policy_age
    return PipelinedController(
        services.rollout,
        services.trainer,
        services.generator,
        algorithm,
        **kwargs,
    )


def _run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=10)

    return asyncio.run(guarded())


async def _yield_loop(times=10):
    for _ in range(times):
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Records and constructor
# ---------------------------------------------------------------------------


def test_prepared_batch_and_pipeline_commit_are_frozen_slot_records():
    batch = PreparedBatch(
        samples=_SAMPLES,
        groups=(),
        policy_version=0,
        batch_serial=1,
        started_ns=10,
        finished_ns=20,
    )
    assert batch.samples == _SAMPLES
    assert batch.policy_version == 0
    assert batch.batch_serial == 1
    assert (batch.started_ns, batch.finished_ns) == (10, 20)
    with pytest.raises(dataclasses.FrozenInstanceError):
        batch.policy_version = 1
    assert not hasattr(batch, "__dict__")

    result = StepResult(RunState.COMMITTED, 1, 4, 0, 0, True)
    commit = PipelineCommit(result=result, pre_commit_version=0, batch_serial=1, save_started_ns=30)
    assert commit.result is result
    assert commit.pre_commit_version == 0
    assert commit.batch_serial == 1
    assert commit.save_started_ns == 30
    with pytest.raises(dataclasses.FrozenInstanceError):
        commit.batch_serial = 2
    assert not hasattr(commit, "__dict__")


def test_constructor_requires_physical_schedule_and_disjoint_lookahead():
    services = _services()
    assert _controller(services)._schedule is ScheduleMode.STATIC_DISJOINT
    with pytest.raises(ValueError, match="max_policy_age"):
        _controller(services, max_policy_age=1, schedule=ScheduleMode.COLOCATED_SLEEP)
    with pytest.raises(ValueError, match="weight-swap"):
        _controller(services, schedule=ScheduleMode.PIPELINED)


def test_freeze_step_rejects_prepared_or_pending_pipeline_state():
    services = _services()
    controller = _controller(services)
    controller._prepared = object()
    with pytest.raises(ControllerStateError, match="prepared"):
        _run(controller.freeze_step(_SAMPLES))
    controller._prepared = None
    controller._prepare_task = object()
    with pytest.raises(ControllerStateError, match="in-flight"):
        _run(controller.freeze_step(_SAMPLES))


def test_inherited_sync_entry_points_fail_loudly_and_leave_the_controller_usable():
    services = _services()
    controller = _controller(services)
    with pytest.raises(ControllerStateError, match="prepare_step"):
        controller.run_step(_SAMPLES)
    frozen = _run(controller.freeze_step(_SAMPLES, include_groups=True))
    assert frozen.rollout_groups and not frozen.optimizer_updated
    with pytest.raises(ControllerStateError, match="prepare_step"):
        controller.commit_saved_groups(())
    # The loud refusal touches no state: the pipeline path still works.
    batch = _run(controller.prepare_step(_SAMPLES))
    commit = _run(controller.commit_prepared(batch))
    assert commit.result.state is RunState.COMMITTED
    assert _run(controller.wait_checkpoint(commit)).state is RunState.COMMITTED


def test_prepare_validates_the_sample_count_without_latching():
    services = _services()
    controller = _controller(services)
    with pytest.raises(ValueError, match="num_prompts_per_step"):
        _run(controller.prepare_step(_SAMPLES[:1]))
    batch = _run(controller.prepare_step(_SAMPLES))
    assert batch.batch_serial == 1


# ---------------------------------------------------------------------------
# Happy path, admission and slot lifecycle
# ---------------------------------------------------------------------------


def test_prepare_commit_wait_round_trip_commits_and_defers_the_save():
    services = _services()
    controller = _controller(services)

    batch = _run(controller.prepare_step(_SAMPLES, include_groups=True))
    assert isinstance(batch, PreparedBatch)
    assert batch.samples == _SAMPLES
    assert tuple(group.group_id for group in batch.groups) == ("g1-0", "g1-1")
    assert batch.policy_version == 0
    assert batch.batch_serial == 1
    assert isinstance(batch.started_ns, int) and isinstance(batch.finished_ns, int)
    assert 0 < batch.started_ns <= batch.finished_ns

    commit = _run(controller.commit_prepared(batch))
    assert isinstance(commit, PipelineCommit)
    assert commit.pre_commit_version == 0
    assert commit.batch_serial == 1
    assert isinstance(commit.save_started_ns, int)
    assert commit.save_started_ns >= batch.finished_ns
    result = commit.result
    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert result.optimizer_updated is True
    assert result.training_metrics == {"loss": 1.5}
    # include_groups=True flowed from prepare to the commit's StepResult.
    assert result.rollout_groups == batch.groups
    assert result.rollout_metrics is not None
    # The new policy is installed and the in-memory version advanced.
    assert controller._version == 1

    durable = _run(controller.wait_checkpoint(commit))
    assert durable is result
    assert [state["step_serial"] for state in services.trainer.saved_states] == [1]

    # The full transaction order is the STATIC_DISJOINT table; the deferred
    # save RPC runs only when the checkpoint is awaited.
    assert services.events == [
        ("rollout", "s1", "g1-0", 2, 0),
        ("rollout", "s2", "g1-1", 2, 0),
        ("train_with_metrics", ("g1-0", "g1-1"), 0),
        ("pause", "wait", True),
        ("publish", 1),
        ("verify", 1, "receipt-v1"),
        ("probe", 1),
        ("save_checkpoint_start", 1, 1, True),
        ("save_checkpoint_done", 1),
    ]


def test_one_prepared_batch_maximum_and_one_policy_version_per_batch():
    services = _services()
    controller = _controller(services)
    first = _run(controller.prepare_step(_SAMPLES))
    with pytest.raises(ControllerStateError, match="one prepared batch"):
        _run(controller.prepare_step(_SAMPLES))
    first_commit = _run(controller.commit_prepared(first))
    assert first_commit.result.committed_version == 1
    _run(controller.wait_checkpoint(first_commit))

    second = _run(controller.prepare_step(_SAMPLES))
    assert second.policy_version == 1
    assert second.batch_serial == 2
    assert tuple(group.group_id for group in second.groups) == ("g2-0", "g2-1")
    second_commit = _run(controller.commit_prepared(second))
    assert second_commit.pre_commit_version == 1
    assert second_commit.result.committed_version == 2
    _run(controller.wait_checkpoint(second_commit))
    assert [state["policy_version"] for state in services.trainer.saved_states] == [1, 2]


def test_prepare_is_refused_while_another_prepare_is_in_flight():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.rollout.entered = asyncio.Event()
        services.rollout.gate = asyncio.Event()
        prepare_task = asyncio.create_task(controller.prepare_step(_SAMPLES))
        await services.rollout.entered.wait()
        with pytest.raises(ControllerStateError, match="one prepared batch"):
            await controller.prepare_step(_SAMPLES)
        services.rollout.gate.set()
        batch = await prepare_task
        assert batch.batch_serial == 1

    _run(scenario())


def test_prepared_slots_are_held_through_probe_and_released_after_commit():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.generator.probe_entered = asyncio.Event()
        services.generator.probe_gate = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(controller.commit_prepared(batch))
        await services.generator.probe_entered.wait()
        # Train/install/verify are done but the probe is still in flight: the
        # batch's slots are still held and the admission gate stays closed.
        with pytest.raises(ControllerStateError, match="one prepared batch"):
            await controller.prepare_step(_SAMPLES)
        services.generator.probe_gate.set()
        commit = await commit_task
        assert commit.result.state is RunState.COMMITTED
        # Probe finished: the slots are released and the next prepare is admitted.
        next_batch = await controller.prepare_step(_SAMPLES)
        assert next_batch.policy_version == 1
        await controller.aclose(5)

    _run(scenario())


def test_commit_requires_the_prepared_batch_identity():
    services = _services()
    controller = _controller(services)
    batch = _run(controller.prepare_step(_SAMPLES))
    with pytest.raises(TypeError, match="PreparedBatch"):
        _run(controller.commit_prepared("not-a-batch"))
    foreign = dataclasses.replace(batch)
    with pytest.raises(ControllerStateError, match="prepared batch"):
        _run(controller.commit_prepared(foreign))
    commit = _run(controller.commit_prepared(batch))
    assert commit.result.state is RunState.COMMITTED
    _run(controller.wait_checkpoint(commit))
    # The batch is consumed: committing it again is a loud contract error.
    with pytest.raises(ControllerStateError, match="prepared batch"):
        _run(controller.commit_prepared(batch))


# ---------------------------------------------------------------------------
# On-policy age 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_age", [0, 1])
def test_stale_group_versions_fail_during_prepare(max_age):
    services = _services()
    services.rollout.version_override = 5
    controller = _controller(services, max_policy_age=max_age)
    with pytest.raises(RolloutPolicyError, match="sibling 0.*policy_version mismatch"):
        _run(controller.prepare_step(_SAMPLES))
    # The trainer was never invoked for the stale batch.
    assert services.trainer.received_groups == []
    assert not [event for event in services.events if event[0] == "train_with_metrics"]
    with pytest.raises(ControllerStateError):
        _run(controller.prepare_step(_SAMPLES))


def test_a_batch_from_an_older_policy_version_fails_before_the_trainer():
    services = _services()
    controller = _controller(services)
    batch = _run(controller.prepare_step(_SAMPLES))
    controller._version = 7  # white-box: simulate a version the batch no longer matches
    with pytest.raises(ValueError, match="policy version"):
        _run(controller.commit_prepared(batch))
    assert services.trainer.received_groups == []
    with pytest.raises(ControllerStateError):
        _run(controller.prepare_step(_SAMPLES))


# ---------------------------------------------------------------------------
# Durability: deferred save, ordering, snapshot, overlap
# ---------------------------------------------------------------------------


def test_commit_waits_for_the_previous_save_before_training(physical_schedule):
    async def scenario():
        services = _services()
        controller = _controller(services, schedule=physical_schedule)
        services.trainer.save_entered = asyncio.Event()
        services.trainer.save_gate = asyncio.Event()
        first = await controller.prepare_step(_SAMPLES)
        first_commit = await controller.commit_prepared(first)
        assert first_commit.save_started_ns is not None
        await services.trainer.save_entered.wait()

        second = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(controller.commit_prepared(second))
        await _yield_loop()
        # The second batch must not train while the first save is in flight.
        assert not commit_task.done()
        assert [event for event in services.events if event == ("train_with_metrics", ("g2-0", "g2-1"), 1)] == []

        services.trainer.save_gate.set()
        second_commit = await commit_task
        assert second_commit.result.committed_version == 2
        events = services.events
        save_done = events.index(("save_checkpoint_done", 1))
        second_train = events.index(("train_with_metrics", ("g2-0", "g2-1"), 1))
        assert save_done < second_train
        await controller.wait_checkpoint(second_commit)

    _run(scenario())


def test_commit_surfaces_a_failed_previous_save_before_training(physical_schedule):
    async def scenario():
        services = _services()
        controller = _controller(services, schedule=physical_schedule)
        services.trainer.fail_save = RuntimeError("dcp boom")
        first = await controller.prepare_step(_SAMPLES)
        first_commit = await controller.commit_prepared(first)
        assert first_commit.result.state is RunState.COMMITTED
        second = await controller.prepare_step(_SAMPLES)
        with pytest.raises(RuntimeError, match="dcp boom"):
            await controller.commit_prepared(second)
        # Only the first batch ever trained; the failure latched the run.
        assert len(services.trainer.received_groups) == 1
        if physical_schedule is ScheduleMode.COLOCATED_SLEEP:
            assert services.events.count(("hibernate",)) == 1
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)
        await controller.aclose(5)

    _run(scenario())


def test_deferred_save_overlaps_the_next_prepare(physical_schedule):
    async def scenario():
        services = _services()
        controller = _controller(services, schedule=physical_schedule)
        services.trainer.save_entered = asyncio.Event()
        services.trainer.save_gate = asyncio.Event()
        first = await controller.prepare_step(_SAMPLES)
        first_commit = await controller.commit_prepared(first)
        await services.trainer.save_entered.wait()

        if physical_schedule is ScheduleMode.COLOCATED_SLEEP:
            assert [event[0] for event in services.events] == [
                "rollout", "rollout", "pause", "hibernate", "train_with_metrics",
                "release_unused_memory", "wake_for_publish", "publish", "complete_wakeup",
                "verify", "probe", "save_checkpoint_start",
            ]

        # The next batch rolls out to completion while the DCP save of the
        # committed batch is still in flight — the real pipeline overlap.
        second = await controller.prepare_step(_SAMPLES)
        assert second.batch_serial == 2
        rollout_two = [event for event in services.events if event[0] == "rollout" and event[2].startswith("g2-")]
        assert len(rollout_two) == 2
        assert ("save_checkpoint_done", 1) not in services.events

        services.trainer.save_gate.set()
        durable = await controller.wait_checkpoint(first_commit)
        assert durable.state is RunState.COMMITTED
        events = services.events
        assert events.index(("rollout", "s1", "g2-0", 2, 1)) < events.index(("save_checkpoint_done", 1))
        if physical_schedule is ScheduleMode.COLOCATED_SLEEP:
            next_commit = await controller.commit_prepared(second)
            await controller.wait_checkpoint(next_commit)
            phases = [event[0] for event in services.events]
            rollout = phases.index("rollout", phases.index("verify"))
            done = phases.index("save_checkpoint_done")
            sleep = phases.index("hibernate", phases.index("hibernate") + 1)
            train = phases.index("train_with_metrics", phases.index("train_with_metrics") + 1)
            assert phases.index("complete_wakeup") < phases.index("verify") < rollout
            assert phases.index("save_checkpoint_start") < rollout < done < sleep < train
        await controller.aclose(5)

    _run(scenario())


def test_deferred_save_persists_the_commit_time_snapshot_never_a_late_read():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.trainer.save_entered = asyncio.Event()
        services.trainer.save_gate = asyncio.Event()
        first = await controller.prepare_step(_SAMPLES)
        first_commit = await controller.commit_prepared(first)
        await services.trainer.save_entered.wait()

        # The next prepare advances the in-memory step serial before the
        # deferred RPC runs; the persisted snapshot must stay at commit time.
        second = await controller.prepare_step(_SAMPLES)
        assert second.batch_serial == 2
        assert controller._step_serial == 2
        services.trainer.save_gate.set()
        await controller.wait_checkpoint(first_commit)

        (state,) = services.trainer.saved_states
        assert state["step_serial"] == 1
        assert state["policy_version"] == 1
        assert state["data_cursor"] == 2
        assert state["totals"] == {"accepted": 4, "excluded": 0, "pending": 0}
        await controller.aclose(5)

    _run(scenario())


def test_wait_checkpoint_returns_the_result_only_after_the_save_completes():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.trainer.save_entered = asyncio.Event()
        services.trainer.save_gate = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        commit = await controller.commit_prepared(batch)
        await services.trainer.save_entered.wait()

        wait_task = asyncio.create_task(controller.wait_checkpoint(commit))
        await _yield_loop()
        assert not wait_task.done()
        assert services.trainer.saved_states == []

        services.trainer.save_gate.set()
        result = await wait_task
        assert result is commit.result
        assert [state["step_serial"] for state in services.trainer.saved_states] == [1]

    _run(scenario())


def test_wait_checkpoint_rejects_foreign_and_replayed_commits():
    async def scenario():
        services = _services()
        controller = _controller(services)
        with pytest.raises(TypeError, match="PipelineCommit"):
            await controller.wait_checkpoint("not-a-commit")
        batch = await controller.prepare_step(_SAMPLES)
        commit = await controller.commit_prepared(batch)
        foreign = PipelineCommit(
            result=commit.result,
            pre_commit_version=0,
            batch_serial=99,
            save_started_ns=commit.save_started_ns,
        )
        with pytest.raises(ControllerStateError, match="no deferred checkpoint save"):
            await controller.wait_checkpoint(foreign)
        await controller.wait_checkpoint(commit)
        with pytest.raises(ControllerStateError, match="no deferred checkpoint save"):
            await controller.wait_checkpoint(commit)

    _run(scenario())


def test_vacuous_commit_saves_inline_without_deferral_or_generation(physical_schedule):
    services = _services(_ZERO_VARIANCE_REWARDS)
    controller = _controller(services, schedule=physical_schedule)
    batch = _run(controller.prepare_step(_SAMPLES))
    commit = _run(controller.commit_prepared(batch))
    result = commit.result
    assert result.state is RunState.COMMITTED
    assert result.optimizer_updated is False
    assert result.committed_version == 0
    assert result.excluded == 4
    # The sidecar save ran inline: nothing was deferred and nothing durable
    # is pending for this commit.
    assert commit.save_started_ns is None
    assert controller._pending_save is None
    (state,) = services.trainer.saved_states
    assert state["step_serial"] == 1
    assert state["policy_version"] == 0
    assert state["data_cursor"] == 2
    assert state["totals"] == {"accepted": 0, "excluded": 4, "pending": 0}
    # A vacuous step performs no optimizer update and no weight-swap or
    # probe generation at all.
    event_names = [event[0] for event in services.events]
    for name in ("train_with_metrics", "pause", "publish", "verify", "probe"):
        assert name not in event_names
    assert _run(controller.wait_checkpoint(commit)) is result
    # The gate opened: the next prepare is admitted under the same version.
    next_batch = _run(controller.prepare_step(_SAMPLES))
    assert next_batch.policy_version == 0
    assert next_batch.batch_serial == 2


def test_a_failed_transaction_without_a_save_is_returned_unchanged():
    services = _services()
    services.generator.fail_probe = RuntimeError("probe boom")
    controller = _controller(services)
    batch = _run(controller.prepare_step(_SAMPLES))
    commit = _run(controller.commit_prepared(batch))
    assert commit.result.state is RunState.FAILED
    assert commit.result.committed_version == 0
    assert "probe boom" in commit.result.error
    # The transaction died before the barrier: no save was ever scheduled.
    assert commit.save_started_ns is None
    assert services.trainer.save_calls == 0
    assert _run(controller.wait_checkpoint(commit)) is commit.result
    with pytest.raises(ControllerStateError):
        _run(controller.prepare_step(_SAMPLES))


def test_save_failure_reconstructs_failed_pre_commit_and_latches(physical_schedule):
    async def scenario():
        services = _services()
        controller = _controller(services, schedule=physical_schedule)
        services.trainer.fail_save = RuntimeError("dcp boom")
        batch = await controller.prepare_step(_SAMPLES)
        commit = await controller.commit_prepared(batch)
        assert commit.result.state is RunState.COMMITTED
        assert commit.pre_commit_version == 0

        # The next prepare is in flight when the durable wait discovers the
        # failed save.
        services.rollout.entered = asyncio.Event()
        services.rollout.gate = asyncio.Event()
        prepare_task = asyncio.create_task(controller.prepare_step(_SAMPLES))
        await services.rollout.entered.wait()
        result = await controller.wait_checkpoint(commit)

        assert result.state is RunState.FAILED
        # The announced version is the pre-commit (last durable) one: the
        # failed save never produced a resumable new point.
        assert result.committed_version == 0
        assert result.optimizer_updated is False
        assert "dcp boom" in result.error
        # Real training/rollout evidence is preserved; the install claims
        # that never reached durability are dropped.
        assert result.training_metrics == {"loss": 1.5}
        assert result.rollout_metrics is not None
        assert result.rewards == {"g1-0": (1.0, 0.0), "g1-1": (1.0, 0.0)}
        assert result.weight_verification is None
        assert result.probe is None
        assert result.accepted == 4
        assert result.excluded == 0
        assert result.pending == 0
        # Nothing became durable.
        assert services.trainer.saved_states == []
        # The in-flight next prepare was cancelled and drained.
        assert prepare_task.cancelled()
        assert controller._prepare_task is None
        assert controller._pending_save is None
        # The controller latched: every later step is refused.
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)
        with pytest.raises(ControllerStateError):
            await controller.commit_prepared(batch)
        await controller.aclose(5)

    _run(scenario())


def test_a_failed_prepare_keeps_the_previous_commit_durable():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.trainer.save_entered = asyncio.Event()
        services.trainer.save_gate = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        commit = await controller.commit_prepared(batch)
        await services.trainer.save_entered.wait()

        services.rollout.fail = RuntimeError("rollout boom")
        with pytest.raises(RuntimeError, match="rollout boom"):
            await controller.prepare_step(_SAMPLES)
        # The prepare failure latched the run but never touched the previous
        # commit's pending durability: the facade can still wait for it.
        assert controller._pending_save is not None
        services.trainer.save_gate.set()
        durable = await controller.wait_checkpoint(commit)
        assert durable.state is RunState.COMMITTED
        assert [state["step_serial"] for state in services.trainer.saved_states] == [1]
        await controller.aclose(5)

    _run(scenario())


# ---------------------------------------------------------------------------
# Cancellation and lifecycle
# ---------------------------------------------------------------------------


def test_cancellation_during_prepare_leaves_no_task_and_no_latch():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.rollout.entered = asyncio.Event()
        services.rollout.gate = asyncio.Event()
        prepare_task = asyncio.create_task(controller.prepare_step(_SAMPLES))
        await services.rollout.entered.wait()
        prepare_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prepare_task
        assert controller._prepare_task is None
        assert controller._prepared is None
        # Cancellation during rollouts changed no state: the controller is
        # still usable and the batch is simply re-prepared.
        services.rollout.entered = None
        services.rollout.gate = None
        batch = await controller.prepare_step(_SAMPLES)
        commit = await controller.commit_prepared(batch)
        assert commit.result.state is RunState.COMMITTED
        await controller.wait_checkpoint(commit)

    _run(scenario())


def test_cancellation_during_commit_latches_and_releases_the_lease():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.generator.probe_entered = asyncio.Event()
        services.generator.probe_gate = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(controller.commit_prepared(batch))
        await services.generator.probe_entered.wait()
        commit_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await commit_task
        # Commit-path cancellation leaves the trainer/generator state
        # unknowable: the controller latches and the batch lease is released.
        assert controller._prepared is None
        assert controller._pending_save is None
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)
        await controller.aclose(5)

    _run(scenario())


def test_aclose_cancels_a_blocked_prepare_and_a_pending_save():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.trainer.save_entered = asyncio.Event()
        services.trainer.save_gate = asyncio.Event()  # never released
        batch = await controller.prepare_step(_SAMPLES)
        await controller.commit_prepared(batch)
        await services.trainer.save_entered.wait()

        services.rollout.entered = asyncio.Event()
        services.rollout.gate = asyncio.Event()  # never released
        prepare_task = asyncio.create_task(controller.prepare_step(_SAMPLES))
        await services.rollout.entered.wait()

        await controller.aclose(0.2)
        assert prepare_task.cancelled()
        assert controller._prepare_task is None
        assert controller._pending_save is None
        assert controller._prepared is None
        with pytest.raises(ControllerStateError, match="closed"):
            await controller.prepare_step(_SAMPLES)
        with pytest.raises(ControllerStateError, match="closed"):
            await controller.commit_prepared(batch)
        # Idempotent: a second close is a no-op.
        await controller.aclose(0.2)

    _run(scenario())


def test_aclose_awaits_a_completing_save_within_the_budget(physical_schedule):
    async def scenario():
        services = _services()
        controller = _controller(services, schedule=physical_schedule)
        services.trainer.save_entered = asyncio.Event()
        services.trainer.save_gate = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        await controller.commit_prepared(batch)
        await services.trainer.save_entered.wait()
        close_task = asyncio.create_task(controller.aclose(5))
        await _yield_loop()
        assert not close_task.done()
        services.trainer.save_gate.set()
        await close_task
        # The save completed inside the budget instead of being cancelled.
        assert [state["step_serial"] for state in services.trainer.saved_states] == [1]

    _run(scenario())


def test_aclose_validates_the_budget_and_releases_a_prepared_lease():
    async def scenario():
        services = _services()
        controller = _controller(services)
        for bad in (0, -1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                await controller.aclose(bad)
        for wrong_type in (True, "5", None):
            with pytest.raises(TypeError):
                await controller.aclose(wrong_type)
        batch = await controller.prepare_step(_SAMPLES)
        await controller.aclose(5)
        # The prepared-but-uncommitted batch was discarded, never persisted.
        assert controller._prepared is None
        assert services.trainer.save_calls == 0
        with pytest.raises(ControllerStateError, match="closed"):
            await controller.commit_prepared(batch)

    _run(scenario())


# ---------------------------------------------------------------------------
# Resume and structured timing logs
# ---------------------------------------------------------------------------


def test_resume_prepares_under_the_restored_version_and_cursor():
    services = _services()
    controller = _controller(
        services,
        initial_state={
            "policy_version": 3,
            "data_cursor": 6,
            "step_serial": 3,
            "totals": {"accepted": 12, "excluded": 0, "pending": 0},
        },
    )
    batch = _run(controller.prepare_step(_SAMPLES))
    assert batch.policy_version == 3
    assert batch.batch_serial == 4
    commit = _run(controller.commit_prepared(batch))
    assert commit.pre_commit_version == 3
    assert commit.result.committed_version == 4
    _run(controller.wait_checkpoint(commit))
    (state,) = services.trainer.saved_states
    assert state["step_serial"] == 4
    assert state["policy_version"] == 4
    assert state["data_cursor"] == 8
    assert state["totals"] == {"accepted": 16, "excluded": 0, "pending": 0}


_LOG_PATTERN = re.compile(r"rl_pipeline event=(\w+) batch=(-?\d+) version=(\d+) ts_ns=(\d+)")


def test_pipeline_events_are_logged_with_monotonic_timestamps(caplog):
    async def scenario():
        services = _services()
        controller = _controller(services)
        for _ in range(2):
            batch = await controller.prepare_step(_SAMPLES)
            commit = await controller.commit_prepared(batch)
            await controller.wait_checkpoint(commit)

    with caplog.at_level(logging.INFO, logger="titaninfra.rl.scheduling.pipelined"):
        _run(scenario())

    records = []
    for record in caplog.records:
        if record.name != "titaninfra.rl.scheduling.pipelined":
            continue
        match = _LOG_PATTERN.fullmatch(record.getMessage())
        assert match is not None, record.getMessage()
        event, batch, version, ts_ns = match.group(1), int(match.group(2)), int(match.group(3)), int(match.group(4))
        records.append((event, batch, version, ts_ns))

    assert [(event, batch, version) for event, batch, version, _ in records] == [
        ("prepare_start", 1, 0),
        ("prepare_done", 1, 0),
        ("train_start", 1, 0),
        ("train_end", 1, 0),
        ("save_scheduled", 1, 1),
        ("gate_open", 1, 1),
        ("save_done", 1, 1),
        ("prepare_start", 2, 1),
        ("prepare_done", 2, 1),
        ("train_start", 2, 1),
        ("train_end", 2, 1),
        ("save_scheduled", 2, 2),
        ("gate_open", 2, 2),
        ("save_done", 2, 2),
    ]
    timestamps = [ts_ns for _, _, _, ts_ns in records]
    assert all(isinstance(ts_ns, int) and ts_ns > 0 for ts_ns in timestamps)
    assert timestamps == sorted(timestamps)


# ---------------------------------------------------------------------------
# Review hardening: commit re-entry, close vs in-flight commit, forgery
# ---------------------------------------------------------------------------


def test_concurrent_commit_reentry_fails_before_the_trainer():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.generator.probe_entered = asyncio.Event()
        services.generator.probe_gate = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(controller.commit_prepared(batch))
        await services.generator.probe_entered.wait()
        # A second concurrent commit of the same batch must be refused as a
        # RuntimeError before it can train again.
        with pytest.raises(RuntimeError, match="commit is already in flight"):
            await controller.commit_prepared(batch)
        services.generator.probe_gate.set()
        commit = await commit_task
        assert commit.result.state is RunState.COMMITTED
        # Exactly one training call: the re-entrant commit never trained.
        assert len(services.trainer.received_groups) == 1
        assert [event[0] for event in services.events].count("train_with_metrics") == 1
        assert controller._commit_task is None
        await controller.wait_checkpoint(commit)

    _run(scenario())


def test_wait_checkpoint_rejects_a_forged_commit_with_the_same_serial():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.trainer.save_entered = asyncio.Event()
        services.trainer.save_gate = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        commit = await controller.commit_prepared(batch)
        await services.trainer.save_entered.wait()
        services.trainer.save_gate.set()
        # A caller-forged commit reusing the real batch serial (and a fake
        # result / pre-commit version) is not the commit the controller
        # issued: the deferred save is bound to the issued object.
        forged = PipelineCommit(
            result=dataclasses.replace(commit.result, committed_version=99),
            pre_commit_version=9,
            batch_serial=commit.batch_serial,
            save_started_ns=commit.save_started_ns,
        )
        with pytest.raises(ControllerStateError, match="no deferred checkpoint save"):
            await controller.wait_checkpoint(forged)
        # The forgery consumed nothing: the issued commit still becomes durable.
        result = await controller.wait_checkpoint(commit)
        assert result is commit.result
        assert [state["step_serial"] for state in services.trainer.saved_states] == [1]

    _run(scenario())


def test_aclose_cancels_and_drains_an_in_flight_commit():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.generator.probe_entered = asyncio.Event()
        services.generator.probe_gate = asyncio.Event()  # never released
        batch = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(controller.commit_prepared(batch))
        await services.generator.probe_entered.wait()
        await controller.aclose(1)
        assert commit_task.cancelled()
        assert controller._commit_task is None
        assert controller._prepared is None
        assert controller._pending_save is None
        # Mid-commit cancellation keeps the latch semantics.
        assert controller._failed
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)

    _run(scenario())


def test_aclose_cancels_the_waiting_commit_but_still_awaits_the_save():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.trainer.save_entered = asyncio.Event()
        services.trainer.save_gate = asyncio.Event()
        first = await controller.prepare_step(_SAMPLES)
        await controller.commit_prepared(first)
        await services.trainer.save_entered.wait()
        second = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(controller.commit_prepared(second))
        await _yield_loop()
        # The second commit is parked on the first commit's deferred save.
        assert not commit_task.done()
        close_task = asyncio.create_task(controller.aclose(5))
        await _yield_loop()
        # Close cancels the waiting commit without destroying the first
        # commit's durability: the save is still awaited within the budget.
        assert commit_task.cancelled()
        assert not close_task.done()
        services.trainer.save_gate.set()
        await close_task
        assert [state["step_serial"] for state in services.trainer.saved_states] == [1]

    _run(scenario())


def test_aclose_bounds_the_drain_of_a_cancellation_resistant_commit():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.trainer.cancel_swallow_budget = 1
        services.trainer.train_entered = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(controller.commit_prepared(batch))
        try:
            await services.trainer.train_entered.wait()
            # The commit swallows one cancellation; close must still return
            # within its budget instead of draining forever.
            await controller.aclose(0.2)
            assert services.trainer.swallowed_cancels == 1
            assert not commit_task.done()
            assert controller._commit_task is None
        finally:
            while not commit_task.done():
                commit_task.cancel()
                await asyncio.gather(commit_task, return_exceptions=True)
        # Mid-train cancellation latched the controller.
        assert controller._failed

    _run(scenario())


def test_aclose_bounds_the_drain_of_a_cancellation_resistant_prepare():
    async def scenario():
        services = _services()
        controller = _controller(services)
        services.rollout.cancel_swallow_budget = 1
        services.rollout.entered = asyncio.Event()
        prepare_task = asyncio.create_task(controller.prepare_step(_SAMPLES))
        try:
            await services.rollout.entered.wait()
            await controller.aclose(0.2)
            assert services.rollout.swallowed_cancels == 1
            assert not prepare_task.done()
            assert controller._prepare_task is None
        finally:
            while not prepare_task.done():
                prepare_task.cancel()
                await asyncio.gather(prepare_task, return_exceptions=True)

    _run(scenario())


# ---------------------------------------------------------------------------
# Close boundary: a closed controller never schedules a new save
# ---------------------------------------------------------------------------


def test_a_closed_controller_refuses_to_schedule_a_new_save():
    async def scenario():
        services = _services()
        controller = _controller(services)
        await controller.aclose(5)
        state = {
            "schema_version": 1,
            "state": RunState.COMMITTED.value,
            "policy_version": 1,
            "data_cursor": 2,
            "step_serial": 1,
            "totals": {"accepted": 4, "excluded": 0, "pending": 0},
        }
        # A pathological cancellation-resistant commit that reaches the
        # persistence seam after close must fail loudly instead of scheduling
        # a deferred save task — or firing an inline RPC — that outlives the
        # controller and its torn-down actors.
        with pytest.raises(ControllerStateError, match="closed"):
            await controller._persist_barrier(state, optimizer_updated=True)
        with pytest.raises(ControllerStateError, match="closed"):
            await controller._persist_barrier(state, optimizer_updated=False)
        assert controller._pending_save is None
        assert services.trainer.save_calls == 0

    _run(scenario())


def test_a_commit_surviving_close_cannot_schedule_a_save_afterwards():
    """The exact pathology the close boundary guards: a commit whose trainer
    call resisted cancellation at close later un-wedges and reaches the
    persistence barrier. The closed controller refuses the deferred save, so
    the commit ends FAILED with no save task and no trainer RPC after close.
    """

    class _UndyingTrainer(_FakeTrainerService):
        release = False

        async def train_with_metrics(self, groups, expected_version):
            self.received_groups.append(list(groups))
            self._events.append(
                ("train_with_metrics", tuple(group.group_id for group in groups), expected_version)
            )
            while not self.release:
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    self.swallowed_cancels += 1
            return SimpleNamespace(policy_version=expected_version + 1, metrics={"loss": 1.5})

    async def scenario():
        services = _services()
        services.trainer = _UndyingTrainer(services.events)
        controller = _controller(services)
        batch = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(controller.commit_prepared(batch))
        while not services.trainer.received_groups:
            await asyncio.sleep(0)
        await controller.aclose(0.2)
        # Close cancelled and abandoned the resistant commit; it is still parked.
        assert not commit_task.done()
        assert services.trainer.swallowed_cancels >= 1
        # The wedged commit now un-wedges (the release flag lets the next
        # swallowed cancellation end the park) and reaches the barrier: the
        # closed controller refuses to schedule the deferred save.
        services.trainer.release = True
        commit_task.cancel()
        commit = await commit_task
        assert commit.result.state is RunState.FAILED
        assert "closed" in commit.result.error
        assert controller._pending_save is None
        assert services.trainer.save_calls == 0

    _run(scenario())


# ---------------------------------------------------------------------------
# Driver-console logging: the rl_pipeline evidence channel (Task 3 review C1)
# ---------------------------------------------------------------------------


def test_controller_construction_configures_worker_logging(monkeypatch):
    """The constructor routes the module logger through the shared helper —
    the same handler discipline as the router/environment/generator services."""
    import titaninfra.rl.scheduling.pipelined as pipelined_module

    calls = []
    monkeypatch.setattr(pipelined_module, "configure_worker_logging", calls.append)
    _controller(_services())
    assert calls == [pipelined_module.logger]


_EMISSION_SCRIPT = """
import asyncio
import logging
import sys

from titaninfra.config import GRPOConfig
from titaninfra.rl.scheduling.pipelined import PipelinedController
from titaninfra.rl.types import Rollout, RolloutGroup, RolloutStatus, RubricOutput, Sample

if sys.argv[1] == "root-handler":
    logging.getLogger().addHandler(logging.StreamHandler())
    logging.getLogger().setLevel(logging.INFO)


class _Rollout:
    async def run_group(self, sample, group_id, group_size, version):
        return RolloutGroup(
            group_id=group_id,
            sample_id=sample.sample_id,
            rollouts=tuple(
                Rollout(
                    sample_id=sample.sample_id,
                    policy_version=version,
                    status=RolloutStatus.COMPLETED,
                    turns=(),
                    reward=RubricOutput(reward=1.0),
                )
                for _ in range(group_size)
            ),
        )


async def main():
    controller = PipelinedController(
        _Rollout(),
        None,
        None,
        GRPOConfig(
            group_size=2,
            num_prompts_per_step=2,
            clip_epsilon=0.2,
            kl_coef=0.0,
            normalize_advantage=True,
            advantage_epsilon=1e-6,
        ),
    )
    await controller.prepare_step(
        [
            Sample(sample_id="s1", messages=({"role": "user", "content": "1+1?"},), metadata={}),
            Sample(sample_id="s2", messages=({"role": "user", "content": "2+2?"},), metadata={}),
        ]
    )


asyncio.run(main())
"""


@pytest.mark.parametrize("mode", ["clean", "root-handler"])
def test_rl_pipeline_events_reach_a_fresh_process_console_exactly_once(mode):
    """A clean subprocess (no pytest logging): the real driver-console path.

    ``clean`` proves the helper attaches exactly one stderr handler when no
    logging is configured (the real driver shape); ``root-handler`` proves an
    existing root setup is left untouched — the line is emitted exactly once,
    never doubled through module handler + propagation.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    completed = subprocess.run(
        [sys.executable, "-c", _EMISSION_SCRIPT, mode],
        capture_output=True,
        text=True,
        env=env,
        cwd=repo_root,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr.count("rl_pipeline event=prepare_start") == 1, completed.stderr
    assert completed.stderr.count("rl_pipeline event=prepare_done") == 1, completed.stderr


# ---------------------------------------------------------------------------
# Bounded age one: current + lookahead lifecycle (age-1 Task 2)
# ---------------------------------------------------------------------------


def test_age1_constructor_takes_a_strict_max_policy_age():
    services = _services()
    algorithm = GRPOConfig(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
    )

    def make(**kwargs):
        return PipelinedController(
            services.rollout,
            services.trainer,
            services.generator,
            algorithm,
            **kwargs,
        )

    assert make()._max_policy_age == 0
    assert make(max_policy_age=0)._max_policy_age == 0
    assert make(max_policy_age=1)._max_policy_age == 1
    # bool first: True is an int subclass, never an age; floats/strings/None
    # are configuration errors, exactly like the typed config.
    for bad in (True, False, 1.0, 0.0, "1", "0", None):
        with pytest.raises(TypeError):
            make(max_policy_age=bad)
    for bad in (2, -1):
        with pytest.raises(ValueError):
            make(max_policy_age=bad)


def test_age0_commit_rejects_lookahead_samples_loudly_and_stays_p3a():
    services = _services()
    controller = _controller(services)
    batch = _run(controller.prepare_step(_SAMPLES))
    with pytest.raises(ValueError, match="lookahead"):
        _run(controller.commit_prepared(batch, lookahead_samples=_SAMPLES))
    # The loud refusal happened before the transaction: no latch, no extra
    # rollout, and the batch still commits through the unchanged P3a path.
    assert services.trainer.received_groups == []
    rollout_groups = [event[2] for event in services.events if event[0] == "rollout"]
    assert rollout_groups == ["g1-0", "g1-1"]
    commit = _run(controller.commit_prepared(batch))
    assert commit.result.state is RunState.COMMITTED
    assert commit.result.policy_age == 0
    assert commit.next_prepared is None
    assert commit.next_error is None
    _run(controller.wait_checkpoint(commit))


def test_age1_lookahead_samples_are_validated_before_the_transaction():
    services = _services()
    controller = _controller(services, max_policy_age=1)
    batch = _run(controller.prepare_step(_SAMPLES))
    with pytest.raises(ValueError, match="num_prompts_per_step"):
        _run(controller.commit_prepared(batch, lookahead_samples=_SAMPLES[:1]))
    # A caller contract error: no latch, no transaction, the batch still
    # commits through the ordinary path afterwards.
    assert services.trainer.received_groups == []
    commit = _run(controller.commit_prepared(batch))
    assert commit.result.state is RunState.COMMITTED
    _run(controller.wait_checkpoint(commit))


def test_age1_first_commit_is_age_zero_and_the_lookahead_commit_is_age_one():
    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        first = await controller.prepare_step(_SAMPLES)
        assert first.policy_version == 0
        assert first.batch_serial == 1

        first_commit = await controller.commit_prepared(first, lookahead_samples=_SAMPLES)
        assert first_commit.result.state is RunState.COMMITTED
        assert first_commit.result.committed_version == 1
        assert first_commit.result.policy_age == 0
        assert first_commit.pre_commit_version == 0
        assert first_commit.next_error is None
        lookahead = first_commit.next_prepared
        assert lookahead is not None
        assert lookahead.policy_version == 0
        assert lookahead.batch_serial == 2
        assert lookahead.samples == _SAMPLES
        # Every completion in the lookahead carries the pre-commit version,
        # never the newly published one.
        for group in lookahead.groups:
            for rollout in group.rollouts:
                assert rollout.policy_version == 0
                for turn in rollout.turns:
                    assert turn.completion.policy_version == 0
        await controller.wait_checkpoint(first_commit)

        # The lookahead is the admitted next batch: the public gate stays
        # closed until its own commit.
        with pytest.raises(ControllerStateError, match="one prepared batch"):
            await controller.prepare_step(_SAMPLES)
        second_commit = await controller.commit_prepared(lookahead)
        assert second_commit.result.state is RunState.COMMITTED
        assert second_commit.pre_commit_version == 1
        assert second_commit.result.committed_version == 2
        assert second_commit.result.policy_age == 1
        assert second_commit.next_prepared is None
        assert second_commit.next_error is None
        await controller.wait_checkpoint(second_commit)
        # The age-1 batch trained under the new base version; both barriers
        # kept their own serials.
        assert ("train_with_metrics", ("g2-0", "g2-1"), 1) in services.events
        assert [state["policy_version"] for state in services.trainer.saved_states] == [1, 2]
        assert [state["step_serial"] for state in services.trainer.saved_states] == [1, 2]

    _run(scenario())


def test_age1_lookahead_starts_at_train_start_and_drains_before_pause():
    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        batch = await controller.prepare_step(_SAMPLES)
        services.trainer.train_entered = asyncio.Event()
        services.trainer.train_gate = asyncio.Event()
        services.rollout.entered = asyncio.Event()
        services.rollout.gate = asyncio.Event()
        commit_task = asyncio.create_task(
            controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        )
        await services.trainer.train_entered.wait()
        # The lookahead rollout started inside the train window.
        await services.rollout.entered.wait()
        services.trainer.train_gate.set()
        await _yield_loop()
        # The trainer is done but the lookahead is still parked: the commit
        # must drain it before the pause phase begins.
        assert not commit_task.done()
        assert not [event for event in services.events if event[0] == "pause"]
        services.rollout.gate.set()
        commit = await commit_task
        assert commit.result.state is RunState.COMMITTED
        events = services.events
        train_index = events.index(("train_with_metrics", ("g1-0", "g1-1"), 0))
        pause_index = events.index(("pause", "wait", True))
        lookahead_rollouts = [
            index
            for index, event in enumerate(events)
            if event[0] == "rollout" and event[2].startswith("g2-")
        ]
        assert len(lookahead_rollouts) == 2
        # The lookahead started after the trainer call and every lookahead
        # generation completed before the pause: nothing crosses the swap.
        assert train_index < min(lookahead_rollouts)
        assert max(lookahead_rollouts) < pause_index
        await controller.wait_checkpoint(commit)

    _run(scenario())


def test_age1_lookahead_slots_stay_owned_until_its_own_commit():
    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        services.generator.probe_entered = asyncio.Event()
        services.generator.probe_gate = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(
            controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        )
        await services.generator.probe_entered.wait()
        # Train and the lookahead drain are done, the probe is in flight: the
        # committing batch's slots are still held and no prepare is admitted.
        with pytest.raises(ControllerStateError, match="one prepared batch"):
            await controller.prepare_step(_SAMPLES)
        services.generator.probe_gate.set()
        commit = await commit_task
        assert commit.result.state is RunState.COMMITTED
        # The committing batch released its slots after the probe, but the
        # lookahead keeps its own slots until its own commit.
        assert controller._committing_batch is None
        assert controller._prepared is commit.next_prepared
        with pytest.raises(ControllerStateError, match="one prepared batch"):
            await controller.prepare_step(_SAMPLES)
        second = await controller.commit_prepared(commit.next_prepared)
        assert second.result.committed_version == 2
        # Only after the lookahead's own commit does the gate reopen.
        third = await controller.prepare_step(_SAMPLES)
        assert third.policy_version == 2
        assert third.batch_serial == 3
        await controller.aclose(5)

    _run(scenario())


def test_age1_committing_barrier_serial_survives_the_lookahead_serial_increment():
    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        services.generator.probe_entered = asyncio.Event()
        services.generator.probe_gate = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(
            controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        )
        await services.generator.probe_entered.wait()
        # The lookahead already incremented the live in-memory serial, but
        # the committing batch's barrier stays pinned to its own serial.
        assert controller._step_serial == 2
        assert controller._committing_batch_serial == 1
        services.generator.probe_gate.set()
        commit = await commit_task
        assert commit.save_started_ns is not None
        await controller.wait_checkpoint(commit)
        (state,) = services.trainer.saved_states
        assert state["step_serial"] == 1
        assert state["policy_version"] == 1
        assert state["data_cursor"] == 2
        await controller.aclose(5)

    _run(scenario())


def test_age1_age_above_one_or_negative_fails_before_the_trainer_and_latches():
    services = _services()
    controller = _controller(services, max_policy_age=1)
    batch = _run(controller.prepare_step(_SAMPLES))
    controller._version = 2  # white-box: two versions past the batch
    with pytest.raises(ValueError, match="age"):
        _run(controller.commit_prepared(batch))
    assert services.trainer.received_groups == []
    with pytest.raises(ControllerStateError):
        _run(controller.prepare_step(_SAMPLES))

    # A batch from the future (negative age) is just as loud.
    services = _services()
    controller = _controller(services, max_policy_age=1)
    first = _run(controller.prepare_step(_SAMPLES))
    first_commit = _run(controller.commit_prepared(first))
    _run(controller.wait_checkpoint(first_commit))
    second = _run(controller.prepare_step(_SAMPLES))
    assert second.policy_version == 1
    controller._version = 0  # white-box: the batch is newer than the commit base
    with pytest.raises(ValueError, match="age"):
        _run(controller.commit_prepared(second))
    assert len(services.trainer.received_groups) == 1
    with pytest.raises(ControllerStateError):
        _run(controller.prepare_step(_SAMPLES))


@pytest.mark.parametrize("max_age", [0, 1])
def test_every_prepared_rollout_must_still_carry_the_batch_version_at_commit(max_age):
    services = _services()
    controller = _controller(services, max_policy_age=max_age)
    batch = _run(controller.prepare_step(_SAMPLES))
    assert batch.policy_version == 0
    # Simulate a single corrupted sibling after the worker checks have passed.
    object.__setattr__(batch.groups[-1].rollouts[-1], "policy_version", 5)
    with pytest.raises(ValueError, match="policy version"):
        _run(controller.commit_prepared(batch))
    # The trainer was never invoked for the non-uniform batch.
    assert services.trainer.received_groups == []
    with pytest.raises(ControllerStateError):
        _run(controller.prepare_step(_SAMPLES))


def test_age1_third_batch_and_reentrant_commit_are_refused_before_the_trainer():
    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        services.trainer.train_entered = asyncio.Event()
        services.trainer.train_gate = asyncio.Event()
        batch = await controller.prepare_step(_SAMPLES)
        commit_task = asyncio.create_task(
            controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        )
        await services.trainer.train_entered.wait()
        # The lookahead completed during the parked train window: current +
        # lookahead already hold the maximum 2P group slots.
        while controller._prepared is None:
            await asyncio.sleep(0)
        lookahead = controller._prepared
        with pytest.raises(ControllerStateError, match="one prepared batch"):
            await controller.prepare_step(_SAMPLES)  # a third batch
        with pytest.raises(RuntimeError, match="commit is already in flight"):
            await controller.commit_prepared(lookahead)  # a re-entrant commit
        services.trainer.train_gate.set()
        commit = await commit_task
        assert commit.result.state is RunState.COMMITTED
        # Exactly one training call ran: both refusals preceded the trainer.
        assert len(services.trainer.received_groups) == 1
        assert [event[0] for event in services.events].count("train_with_metrics") == 1
        await controller.wait_checkpoint(commit)

    _run(scenario())


def test_age1_lookahead_failure_is_carried_as_next_error_without_failing_the_commit():
    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        batch = await controller.prepare_step(_SAMPLES)
        services.rollout.fail = RuntimeError("lookahead boom")
        commit = await controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        # The current independently valid commit is unaffected: no FAILED
        # rewrite, no negative reward, its DCP is still scheduled.
        assert commit.result.state is RunState.COMMITTED
        assert commit.result.committed_version == 1
        assert commit.result.policy_age == 0
        assert commit.result.optimizer_updated is True
        assert commit.result.rewards == {"g1-0": (1.0, 0.0), "g1-1": (1.0, 0.0)}
        assert commit.save_started_ns is not None
        # The lookahead failure rides along as evidence.
        assert commit.next_prepared is None
        assert isinstance(commit.next_error, RuntimeError)
        assert "lookahead boom" in str(commit.next_error)
        durable = await controller.wait_checkpoint(commit)
        assert durable.state is RunState.COMMITTED
        assert [state["step_serial"] for state in services.trainer.saved_states] == [1]
        # A failed prepare latches the run, exactly like the public path.
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)
        await controller.aclose(5)

    _run(scenario())


def test_age1_generator_death_discards_the_lookahead_and_latches():
    services = _services()
    services.generator.fail_probe = RuntimeError("probe boom")
    controller = _controller(services, max_policy_age=1)
    batch = _run(controller.prepare_step(_SAMPLES))
    commit = _run(controller.commit_prepared(batch, lookahead_samples=_SAMPLES))
    assert commit.result.state is RunState.FAILED
    assert commit.result.committed_version == 0
    assert "probe boom" in commit.result.error
    # The consumption-time age was already validated before the trainer.
    assert commit.result.policy_age == 0
    # The drained lookahead was discarded with the failed commit: no durable
    # false point and no committable batch survives.
    assert commit.next_prepared is None
    assert commit.next_error is None
    assert controller._prepared is None
    assert commit.save_started_ns is None
    assert services.trainer.save_calls == 0
    assert _run(controller.wait_checkpoint(commit)) is commit.result
    with pytest.raises(ControllerStateError):
        _run(controller.prepare_step(_SAMPLES))


def test_age1_save_failure_discards_the_prepared_lookahead():
    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        services.trainer.fail_save = RuntimeError("dcp boom")
        batch = await controller.prepare_step(_SAMPLES)
        commit = await controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        assert commit.result.state is RunState.COMMITTED
        assert commit.next_prepared is not None
        result = await controller.wait_checkpoint(commit)
        assert result.state is RunState.FAILED
        assert result.committed_version == 0
        assert "dcp boom" in result.error
        # The undurable commit latches the run and the uncommittable lookahead
        # is discarded — never announced, never trained, never persisted.
        assert controller._prepared is None
        assert services.trainer.saved_states == []
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)
        await controller.aclose(5)

    _run(scenario())


def test_age1_close_cancels_and_drains_the_commit_and_the_lookahead():
    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        services.trainer.train_entered = asyncio.Event()
        services.trainer.train_gate = asyncio.Event()  # never released
        batch = await controller.prepare_step(_SAMPLES)
        services.rollout.entered = asyncio.Event()
        services.rollout.gate = asyncio.Event()  # never released
        commit_task = asyncio.create_task(
            controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        )
        await services.trainer.train_entered.wait()
        await services.rollout.entered.wait()  # the lookahead is in flight
        await controller.aclose(1)
        assert commit_task.cancelled()
        assert controller._commit_task is None
        assert controller._prepare_task is None
        assert controller._prepared is None
        assert controller._committing_batch is None
        assert controller._pending_save is None
        # Mid-train cancellation keeps the latch semantics.
        assert controller._failed
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)

    _run(scenario())


def test_age1_vacuous_commit_starts_no_lookahead_and_the_next_prepare_is_age_zero():
    services = _services(_ZERO_VARIANCE_REWARDS)
    controller = _controller(services, max_policy_age=1)
    batch = _run(controller.prepare_step(_SAMPLES))
    commit = _run(controller.commit_prepared(batch, lookahead_samples=_SAMPLES))
    result = commit.result
    assert result.state is RunState.COMMITTED
    assert result.optimizer_updated is False
    assert result.committed_version == 0
    assert result.policy_age == 0
    # No lookahead was started: only the current batch's groups rolled out.
    assert commit.next_prepared is None
    assert commit.next_error is None
    rollout_groups = [event[2] for event in services.events if event[0] == "rollout"]
    assert rollout_groups == ["g1-0", "g1-1"]
    # The sidecar save ran inline; nothing is pending.
    assert commit.save_started_ns is None
    (state,) = services.trainer.saved_states
    assert state["step_serial"] == 1
    assert state["policy_version"] == 0
    assert state["data_cursor"] == 2
    # The gate opened: the next prepare is public again under the unchanged
    # version — age zero, with no age advancement from the vacuous step.
    next_batch = _run(controller.prepare_step(_SAMPLES))
    assert next_batch.policy_version == 0
    assert next_batch.batch_serial == 2
    next_commit = _run(controller.commit_prepared(next_batch))
    assert next_commit.result.policy_age == 0
    _run(controller.wait_checkpoint(next_commit))


_AGE_LOG_PATTERN = re.compile(
    r"rl_pipeline event=(\w+) batch=(-?\d+) version=(\d+) ts_ns=(\d+)(?: age=(\d+))?"
)


def test_age1_commit_log_records_the_consumption_age(caplog):
    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        first = await controller.prepare_step(_SAMPLES)
        first_commit = await controller.commit_prepared(first, lookahead_samples=_SAMPLES)
        await controller.wait_checkpoint(first_commit)
        second_commit = await controller.commit_prepared(first_commit.next_prepared)
        await controller.wait_checkpoint(second_commit)

    with caplog.at_level(logging.INFO, logger="titaninfra.rl.scheduling.pipelined"):
        _run(scenario())

    commits = []
    for record in caplog.records:
        if record.name != "titaninfra.rl.scheduling.pipelined":
            continue
        match = _AGE_LOG_PATTERN.fullmatch(record.getMessage())
        assert match is not None, record.getMessage()
        if match.group(1) == "commit":
            commits.append((int(match.group(2)), int(match.group(3)), int(match.group(5))))
    # event=commit batch=<serial> version=<pre-commit base> age=<consumption age>
    assert commits == [(1, 0, 0), (2, 1, 1)]


def test_age1_cancellation_after_the_lookahead_drained_discards_it_immediately():
    """Cancel the commit during the probe — strictly after the lookahead
    drained into the registry: the uncommittable lookahead is discarded on
    the cancellation path itself, never left as residue until aclose."""

    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        batch = await controller.prepare_step(_SAMPLES)
        services.generator.probe_entered = asyncio.Event()
        services.generator.probe_gate = asyncio.Event()  # never released
        commit_task = asyncio.create_task(
            controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        )
        # The lookahead drains before the pause phase, so by the probe the
        # drained batch sits in the admission registry.
        await services.generator.probe_entered.wait()
        assert controller._prepared is not None
        commit_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await commit_task
        # Cancellation latches the run (inherited semantics) and the drained
        # lookahead is discarded immediately: it was never persisted and
        # never advanced the durable cursor, and no residue survives until
        # aclose.
        assert controller._prepared is None
        assert controller._prepared_include_groups is False
        assert controller._pending_save is None
        assert services.trainer.save_calls == 0
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)
        await controller.aclose(5)

    _run(scenario())


def test_age1_cancellation_at_the_lookahead_drain_still_cancels_the_lookahead():
    """Cancel the commit while it is parked draining the lookahead: the
    drain's finally has already cleared the ``_prepare_task`` registration,
    so the cleanup must cancel the local task reference — the lookahead can
    never be left running untracked."""

    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        batch = await controller.prepare_step(_SAMPLES)
        services.rollout.entered = asyncio.Event()
        services.rollout.gate = asyncio.Event()  # never released
        commit_task = asyncio.create_task(
            controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        )
        # The lookahead starts inside the train window and parks on its
        # rollout gate; the ungated trainer completes, so the commit parks at
        # the drain await with the lookahead still in flight.
        await services.rollout.entered.wait()
        await _yield_loop()
        lookahead_task = controller._prepare_task
        assert lookahead_task is not None and not lookahead_task.done()
        commit_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await commit_task
        # The lookahead was cancelled and drained through the local
        # reference: no untracked task and no unretrieved exception survive.
        assert lookahead_task.done()
        assert controller._prepare_task is None
        assert controller._prepared is None
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)
        await controller.aclose(5)

    _run(scenario())


def test_age1_commit_cancelled_at_the_drain_never_continues_the_transaction():
    """The commit's cancellation is consumed by the drain's task-await
    delegation when the lookahead swallows the chained cancellation and then
    fails: the commit must still die as cancelled — never continue the
    transaction, never commit."""

    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        batch = await controller.prepare_step(_SAMPLES)
        original_run_group = services.rollout.run_group
        lookahead_parked = asyncio.Event()

        async def swallowing_run_group(sample, group_id, group_size, policy_version):
            if group_id.startswith("g2-"):
                # Swallow the chained cancellation from the commit's cancel,
                # then fail late — the commit's own cancellation request is
                # lost inside the await delegation unless the drain honors it.
                lookahead_parked.set()
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    raise ValueError("late boom") from None
            return await original_run_group(sample, group_id, group_size, policy_version)

        services.rollout.run_group = swallowing_run_group
        services.trainer.train_entered = asyncio.Event()
        services.trainer.train_gate = asyncio.Event()
        commit_task = asyncio.create_task(
            controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        )
        await services.trainer.train_entered.wait()
        services.trainer.train_gate.set()
        # The commit parks at the drain await behind the parked lookahead.
        await lookahead_parked.wait()
        await _yield_loop()
        commit_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await commit_task
        assert commit_task.cancelled()
        assert controller._prepare_task is None
        assert controller._prepared is None
        assert controller._pending_save is None
        assert services.trainer.save_calls == 0
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)
        await controller.aclose(5)

    _run(scenario())


def test_age1_commit_cancelled_at_the_drain_never_commits_a_swallowed_lookahead():
    """Same delegation window, but the lookahead swallows the chained
    cancellation and then COMPLETES: the drained batch must not let the
    cancelled commit continue — the commit dies as cancelled and the drained
    lookahead is discarded immediately."""

    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=1)
        batch = await controller.prepare_step(_SAMPLES)
        original_run_group = services.rollout.run_group
        lookahead_parked = asyncio.Event()

        async def swallowing_run_group(sample, group_id, group_size, policy_version):
            if group_id.startswith("g2-") and lookahead_parked.is_set() is False:
                # Swallow the chained cancellation from the commit's cancel,
                # then complete normally — the commit's own cancellation
                # request is lost inside the await delegation unless the
                # drain honors it. Only the first lookahead group swallows;
                # the serial rollout path runs the rest normally.
                lookahead_parked.set()
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    pass  # swallowed: complete normally below
                return _group(
                    sample.sample_id,
                    group_id,
                    services.rollout._rewards[sample.sample_id],
                    policy_version,
                )
            return await original_run_group(sample, group_id, group_size, policy_version)

        services.rollout.run_group = swallowing_run_group
        services.trainer.train_entered = asyncio.Event()
        services.trainer.train_gate = asyncio.Event()
        commit_task = asyncio.create_task(
            controller.commit_prepared(batch, lookahead_samples=_SAMPLES)
        )
        await services.trainer.train_entered.wait()
        services.trainer.train_gate.set()
        await lookahead_parked.wait()
        await _yield_loop()
        commit_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await commit_task
        assert commit_task.cancelled()
        # The drained lookahead was discarded on the cancellation path, never
        # announced as next_prepared and never persisted.
        assert controller._prepare_task is None
        assert controller._prepared is None
        assert controller._pending_save is None
        assert services.trainer.save_calls == 0
        with pytest.raises(ControllerStateError):
            await controller.prepare_step(_SAMPLES)
        await controller.aclose(5)

    _run(scenario())


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("empty", [True, False])
def test_checkpoint_receipt_after_wait(saved, empty):
    from unittest.mock import AsyncMock

    async def scenario():
        services = _services(_ZERO_VARIANCE_REWARDS if empty else _ADMITTED_REWARDS)
        services.trainer.save_checkpoint = AsyncMock(return_value=saved)
        controller = _controller(services)
        commit = await controller.commit_prepared(await controller.prepare_step(_SAMPLES))
        if not empty:
            assert commit.result.checkpoint_saved is None
        result = await controller.wait_checkpoint(commit)
        assert result.checkpoint_saved is saved
        assert result.trained_version == (None if empty else 1)
        assert result.optimizer_updated is (not empty)
        assert result.state is RunState.COMMITTED

    _run(scenario())
