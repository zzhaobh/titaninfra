"""Contract tests for the synchronous controller state machine (P2 Task 3).

Expected production interface (``titaninfra.rl.scheduling.controller``):

* ``SyncController(rollout_service, trainer_service, generator_service,
  algorithm)`` where ``algorithm`` is the existing ``GRPOConfig``;
* async ``run_step(samples) -> StepResult`` executing one strictly
  synchronous transaction in exactly this order: group rollouts under the
  committed version, advantage/batch filtering, ``trainer.train``,
  ``generator.pause(mode="wait", clear_cache=True)``,
  ``trainer.publish_weights``, ``generator.verify_and_resume`` and a
  born-fresh ``generator.probe``; after a FAILED step the controller
  refuses further steps (``ControllerStateError``);
* ``StepResult`` is a frozen record with ``state`` (``RunState.COMMITTED``
  or ``RunState.FAILED``), ``committed_version``, ``accepted``,
  ``excluded``, ``pending``, ``optimizer_updated``, ``error`` and
  ``rewards`` plus optional checksum/probe evidence — a ``group_id`` → tuple mapping of each resolved group's
  finite rollout rewards in original rollout order; rollouts without a
  reward (infra failures, unresolved rubrics) are omitted from the tuple,
  never faked as 0.0, and a step that resolved no groups records ``{}``.
  On success ``pending`` is 0 and ``accepted + excluded + pending`` equals
  ``group_size * num_prompts_per_step``. On any infra failure the step
  returns a FAILED result whose ``committed_version`` stays at the last
  fully verified version (never a fake commit) and ``error`` records why.
  A ``asyncio.CancelledError`` is never rewritten into a result; one that
  interrupts the commit path (from ``train`` onward) latches the controller
  FAILED so later steps are refused with zero service calls, while
  cancellation during rollouts propagates without latching. Contract
  violations — a rollout service returning a non-``RolloutGroup`` or a
  group whose sibling count differs from ``algorithm.group_size``, or
  non-``RolloutGroup`` input to ``commit_saved_groups`` — raise
  ``TypeError``/``ValueError`` and latch instead of returning a result.
  When every group is filtered out (all zero-variance) the step is a
  vacuous COMMITTED: the version stays unchanged and no commit-path
  service is called.

* Rollout diagnostics evidence: ``run_step``/``freeze_step`` take a
  keyword-only ``include_groups=False``. Every result whose rollout phase
  resolved groups carries ``rollout_metrics`` (the
  ``titaninfra.rl.diagnostics.rollouts.summarize_rollout_groups`` dict, built from
  the real groups); ``rollout_groups`` (the raw
  :class:`~titaninfra.rl.types.RolloutGroup` tuple) is attached only when
  ``include_groups=True``. A failure before/within the rollout phase
  leaves both fields ``None``; a commit-path failure keeps the evidence of
  the groups it already resolved. Both fields are trailing
  backward-compatible defaults on the frozen ``StepResult``.

Agreed service seams (faked below, real ones land in ``services/``):

* rollout service: async ``run_group(sample, group_id, group_size,
  policy_version) -> RolloutGroup``; the controller generates a unique
  ``group_id`` per group and passes it through.
* trainer service: async ``train(groups, expected_version) -> int`` (the
  new policy version) and async ``publish_weights(version) -> receipt``.
  The real ``RLTrainerService`` performs the official ``send_weights`` —
  HTTP metadata plus the NCCL rendezvous/transfer — inside
  ``publish_weights`` as a single step; the controller must not split the
  two NCCL sides into separate calls. The controller prefers
  ``train_with_metrics(groups, expected_version)`` when the seam exposes it
  and validates the record structurally (integer ``policy_version``,
  mapping-or-None ``metrics`` — no trainer module import); legacy seams with
  only ``train`` keep the exact original int path and report
  ``training_metrics=None``. The manifest — filled on the COMMITTED result
  and still carried on a FAILED result when the transaction dies after the
  optimizer update — is observability: version/count/weight evidence and
  the FAILED/COMMITTED semantics stay exactly as before. The controller
  likewise prefers ``release_unused_memory()`` when the seam exposes it and
  the schedule's phase table reaches ``release_train_memory``; legacy seams
  without the method skip the phase and keep working unchanged.
* generator service: async ``pause(mode="wait", clear_cache=True)``,
  async ``verify_and_resume(version, receipt)`` and async
  ``probe(version)`` (born-fresh generation under the committed version).
* co-located train/infer mode (``schedule=ScheduleMode.COLOCATED_SLEEP``,
  trailing keyword-only, strictly a
  :class:`titaninfra.config.ScheduleMode`): the generator additionally
  exposes async ``hibernate()`` (deep sleep between the quiesce and the
  optimizer step), ``wake_for_publish()`` (partial wake for the weight
  transfer only) and ``complete_wakeup()`` (full wake after publish, before
  ``verify_and_resume``). The committed batch then runs strictly as
  pause -> hibernate -> train -> release_train_memory -> wake_for_publish
  -> publish -> complete_wakeup -> verify_and_resume -> probe ->
  save_checkpoint. The ``release_train_memory`` phase is the trainer-side
  ``release_unused_memory()``: it runs only after the optimizer step
  succeeded and before any generator wake, so vLLM gets its full GPU
  memory budget back; a trainer seam without the method silently skips it.
  With the default ``ScheduleMode.STATIC_DISJOINT`` the controller never
  touches the sleep/wake seam or the memory release and keeps the legacy
  per-call order exactly. The per-mode weight-swap phase table is the pure,
  immutable ``titaninfra.rl.scheduling.controller.weight_swap_phases(schedule)`` tuple.

These tests are fake-service only: no Monarch, no vLLM, no torch.
"""

import asyncio
import dataclasses
import json
from types import SimpleNamespace

import pytest

from titaninfra.config import GRPOConfig, MessageEnvironmentConfig, PPOConfig, ScheduleMode
from titaninfra.rl.backends.vllm.errors import VLLMHTTPError
from titaninfra.rl.environments.message import EnvInit, EnvStep
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.scheduling.controller import (
    ControllerStateError,
    RunState,
    StepResult,
    SyncController,
    weight_swap_phases,
)
from titaninfra.rl.services.rollout import RolloutService
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    Sample,
    TokenProvenance,
    Turn,
)

_GROUP_SIZE = 2
_NUM_PROMPTS = 2
_SAMPLES = (
    Sample(sample_id="s1", messages=({"role": "user", "content": "1+1?"},), metadata={"answer": "2"}),
    Sample(sample_id="s2", messages=({"role": "user", "content": "2+2?"},), metadata={"answer": "4"}),
)


def _completion(request_id: str, policy_version: int) -> Completion:
    return Completion(
        token_ids=(91, 17),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason="stop",
        policy_version=policy_version,
        request_id=request_id,
        message={"role": "assistant", "content": "ok"},
    )


def _completed_rollout(sample_id, request_id, reward, policy_version) -> Rollout:
    return Rollout(
        sample_id=sample_id,
        policy_version=policy_version,
        status=RolloutStatus.COMPLETED,
        turns=(Turn(completion=_completion(request_id, policy_version)),),
        reward=RubricOutput(reward=reward),
    )


def _group(sample_id, group_id, rewards, policy_version, count=None) -> RolloutGroup:
    count = len(rewards) if count is None else count
    return RolloutGroup(
        group_id=group_id,
        sample_id=sample_id,
        rollouts=tuple(
            _completed_rollout(
                sample_id,
                f"{group_id}-{index}",
                rewards[index % len(rewards)],
                policy_version,
            )
            for index in range(count)
        ),
    )


def _rollout(sample_id, request_id, reward, policy_version, status) -> Rollout:
    return Rollout(
        sample_id=sample_id,
        policy_version=policy_version,
        status=status,
        turns=(Turn(completion=_completion(request_id, policy_version)),),
        reward=RubricOutput(reward=reward) if reward is not None else None,
    )


def _mixed_group(sample_id, group_id, plan, policy_version) -> RolloutGroup:
    """Build a group from a ``(reward, RolloutStatus)`` plan (reward may be None)."""
    return RolloutGroup(
        group_id=group_id,
        sample_id=sample_id,
        rollouts=tuple(
            _rollout(sample_id, f"{group_id}-{index}", reward, policy_version, status)
            for index, (reward, status) in enumerate(plan)
        ),
    )


class _FakePlannedRolloutService:
    """Rollout seam returning caller-built groups from mixed status/reward plans."""

    def __init__(self, events, plans_by_sample):
        self._events = events
        self._plans = plans_by_sample

    async def run_group(self, sample, group_id, group_size, policy_version):
        self._events.append(("rollout", sample.sample_id, group_id, group_size, policy_version))
        return _mixed_group(sample.sample_id, group_id, self._plans[sample.sample_id], policy_version)


async def _block_until_cancelled(entered):
    if entered is not None:
        entered.set()
    await asyncio.Event().wait()  # released only by external cancellation


class _FakeRolloutService:
    """Implements the agreed rollout seam; builds groups from reward plans."""

    def __init__(self, events, rewards_by_sample):
        self._events = events
        self._rewards = rewards_by_sample
        self.fail = None
        self.sibling_count = None  # contract-violation knob: wrong group size

    async def run_group(self, sample, group_id, group_size, policy_version):
        self._events.append(("rollout", sample.sample_id, group_id, group_size, policy_version))
        if self.fail is not None:
            raise self.fail
        rewards = self._rewards[sample.sample_id]
        count = self.sibling_count if self.sibling_count is not None else len(rewards)
        return _group(sample.sample_id, group_id, rewards, policy_version, count=count)


class _FakeTrainerService:
    """Facade seam; the real service runs official send_weights (HTTP + NCCL
    rendezvous in one call) inside ``publish_weights`` — never split."""

    def __init__(self, events):
        self._events = events
        self.received_groups = []
        self.fail_train = None
        self.fail_publish = None
        self.fail_save = None
        self.fail_release = None
        self.saved_states = []
        self.block_train = False
        self.train_entered = None
        self.block_publish = False
        self.publish_entered = None
        self.block_release = False
        self.release_entered = None
        self.release_calls = 0
        self.train_metrics_result = None  # None -> default fake manifest
        self.publish_receipt = None  # None -> legacy string receipt
        self.metrics_train_calls = 0
        self.legacy_train_calls = 0

    async def train(self, groups, expected_version):
        groups = list(groups)
        self.legacy_train_calls += 1
        self.received_groups.append(groups)
        self._events.append(("train", tuple(group.group_id for group in groups), expected_version))
        if self.block_train:
            await _block_until_cancelled(self.train_entered)
        if self.fail_train is not None:
            raise self.fail_train
        return expected_version + 1

    async def train_with_metrics(self, groups, expected_version):
        groups = list(groups)
        self.metrics_train_calls += 1
        self.received_groups.append(groups)
        self._events.append(
            ("train_with_metrics", tuple(group.group_id for group in groups), expected_version)
        )
        if self.block_train:
            await _block_until_cancelled(self.train_entered)
        if self.fail_train is not None:
            raise self.fail_train
        if self.train_metrics_result is not None:
            return self.train_metrics_result
        return SimpleNamespace(
            policy_version=expected_version + 1,
            metrics={"loss": 1.5, "grad_norm": 0.5},
        )

    async def publish_weights(self, version):
        self._events.append(("publish", version))
        if self.block_publish:
            await _block_until_cancelled(self.publish_entered)
        if self.fail_publish is not None:
            raise self.fail_publish
        if self.publish_receipt is not None:
            return self.publish_receipt
        return f"receipt-v{version}"

    async def release_unused_memory(self):
        self.release_calls += 1
        self._events.append(("release_train_memory",))
        if self.block_release:
            await _block_until_cancelled(self.release_entered)
        if self.fail_release is not None:
            raise self.fail_release

    async def save_checkpoint(self, state, *, optimizer_updated=True):
        self._events.append(("save_checkpoint", state, optimizer_updated))
        self.saved_states.append(state)
        if self.fail_save is not None:
            raise self.fail_save


class _FakeGeneratorService:
    def __init__(self, events):
        self._events = events
        self.fail_pause = None
        self.fail_verify = None
        self.fail_probe = None
        self.block_pause = False
        self.pause_entered = None
        self.block_verify = False
        self.verify_entered = None
        self.block_probe = False
        self.probe_entered = None

    async def pause(self, mode="wait", clear_cache=True):
        self._events.append(("pause", mode, clear_cache))
        if self.block_pause:
            await _block_until_cancelled(self.pause_entered)
        if self.fail_pause is not None:
            raise self.fail_pause

    async def verify_and_resume(self, version, receipt):
        self._events.append(("verify", version, receipt))
        if self.block_verify:
            await _block_until_cancelled(self.verify_entered)
        if self.fail_verify is not None:
            raise self.fail_verify

    async def probe(self, version):
        self._events.append(("probe", version))
        if self.block_probe:
            await _block_until_cancelled(self.probe_entered)
        if self.fail_probe is not None:
            raise self.fail_probe
        return _completion(f"rl-probe-v{version}-1", version)


class _FakeColocatedGeneratorService(_FakeGeneratorService):
    """Co-located generator seam: layers the sleep/wake phase methods on top.

    The legacy ``_FakeGeneratorService`` deliberately keeps the pre-colocated
    interface (no hibernate/wake methods), so the default-path tests prove the
    controller never touches the new seam unless the schedule is
    ``ScheduleMode.COLOCATED_SLEEP``;
    this subclass exists only for the colocated tests.
    """

    def __init__(self, events):
        super().__init__(events)
        self.fail_hibernate = None
        self.fail_wake_for_publish = None
        self.fail_complete_wakeup = None
        self.block_hibernate = False
        self.hibernate_entered = None
        self.block_wake_for_publish = False
        self.wake_for_publish_entered = None
        self.block_complete_wakeup = False
        self.complete_wakeup_entered = None

    async def hibernate(self):
        self._events.append(("hibernate",))
        if self.block_hibernate:
            await _block_until_cancelled(self.hibernate_entered)
        if self.fail_hibernate is not None:
            raise self.fail_hibernate

    async def wake_for_publish(self):
        self._events.append(("wake_for_publish",))
        if self.block_wake_for_publish:
            await _block_until_cancelled(self.wake_for_publish_entered)
        if self.fail_wake_for_publish is not None:
            raise self.fail_wake_for_publish

    async def complete_wakeup(self):
        self._events.append(("complete_wakeup",))
        if self.block_complete_wakeup:
            await _block_until_cancelled(self.complete_wakeup_entered)
        if self.fail_complete_wakeup is not None:
            raise self.fail_complete_wakeup


def _services(rewards_by_sample):
    events = []
    return SimpleNamespace(
        events=events,
        rollout=_FakeRolloutService(events, rewards_by_sample),
        trainer=_FakeTrainerService(events),
        generator=_FakeGeneratorService(events),
    )


def _colocated_services(rewards_by_sample):
    events = []
    return SimpleNamespace(
        events=events,
        rollout=_FakeRolloutService(events, rewards_by_sample),
        trainer=_FakeTrainerService(events),
        generator=_FakeColocatedGeneratorService(events),
    )


def _ppo_algorithm(**overrides):
    kwargs = dict(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
    )
    kwargs.update(overrides)
    return PPOConfig(**kwargs)


def _controller(
    services,
    initial_state=None,
    *,
    num_prompts_per_step=_NUM_PROMPTS,
    max_concurrent_rollout_groups=1,
    schedule=ScheduleMode.STATIC_DISJOINT,
    algorithm=None,
):
    if algorithm is None:
        algorithm = GRPOConfig(
            group_size=_GROUP_SIZE,
            num_prompts_per_step=num_prompts_per_step,
            clip_epsilon=0.2,
            kl_coef=0.0,
            normalize_advantage=True,
            advantage_epsilon=1e-6,
        )
    kwargs = {
        "max_concurrent_rollout_groups": max_concurrent_rollout_groups,
        "schedule": schedule,
    }
    if initial_state is not None:
        kwargs["initial_state"] = initial_state
    return SyncController(
        rollout_service=services.rollout,
        trainer_service=services.trainer,
        generator_service=services.generator,
        algorithm=algorithm,
        **kwargs,
    )


def _run(coro):
    async def guarded():
        return await asyncio.wait_for(coro, timeout=10)

    return asyncio.run(guarded())


def test_two_run_steps_strict_order_version_progression_and_count_closure():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)

    first = _run(controller.run_step(_SAMPLES))
    second = _run(controller.run_step(_SAMPLES))

    for result, version in ((first, 1), (second, 2)):
        assert result.state is RunState.COMMITTED
        assert result.committed_version == version
        assert result.optimizer_updated is True
        assert result.error is None
        # Count closure: every rollout slot reached exactly one terminal bucket.
        assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
        assert result.accepted + result.excluded + result.pending == _GROUP_SIZE * _NUM_PROMPTS
        assert result.probe is not None
        assert result.probe.request_id == f"rl-probe-v{version}-1"
        assert result.probe.policy_version == version
        assert result.probe.token_ids == (91, 17)

    events = services.events
    rollout_events = [event for event in events if event[0] == "rollout"]
    assert len(rollout_events) == 2 * _NUM_PROMPTS
    # group_id uniqueness across both steps.
    group_ids = [event[2] for event in rollout_events]
    assert all(isinstance(group_id, str) and group_id for group_id in group_ids)
    assert len(set(group_ids)) == len(group_ids)
    # group_size and per-step policy version forwarded verbatim.
    for event in rollout_events:
        assert event[3] == _GROUP_SIZE
    assert sorted(event[4] for event in rollout_events) == [0, 0, 1, 1]
    for version in (0, 1):
        step_samples = {e[1] for e in rollout_events if e[4] == version}
        assert step_samples == {sample.sample_id for sample in _SAMPLES}

    # Strict cross-service order, identical for both steps:
    # train(train_with_metrics) -> pause -> publish -> verify_and_resume -> probe.
    critical = [event for event in events if event[0] != "rollout"]
    ids_step1 = {e[2] for e in rollout_events if e[4] == 0}
    ids_step2 = {e[2] for e in rollout_events if e[4] == 1}
    assert critical[0][0] == "train_with_metrics"
    assert set(critical[0][1]) == ids_step1
    assert critical[0][2] == 0  # expected_version is the committed version
    assert critical[1] == ("pause", "wait", True)
    assert critical[2] == ("publish", 1)
    assert critical[3] == ("verify", 1, "receipt-v1")
    assert critical[4] == ("probe", 1)  # every verify is followed by one probe
    assert critical[5][0] == "save_checkpoint"
    assert critical[5][2] is True
    assert critical[5][1]["policy_version"] == 1
    assert critical[6][0] == "train_with_metrics"
    assert set(critical[6][1]) == ids_step2
    assert critical[6][2] == 1
    assert critical[7] == ("pause", "wait", True)
    assert critical[8] == ("publish", 2)
    assert critical[9] == ("verify", 2, "receipt-v2")
    assert critical[10] == ("probe", 2)
    assert critical[11][0] == "save_checkpoint"
    assert critical[11][1]["policy_version"] == 2
    assert len(critical) == 12

    # The whole of step 1 — rollouts, commit path, probe and durable barrier —
    # strictly precedes every step-2 call.
    train_indexes = [i for i, e in enumerate(events) if e[0] == "train_with_metrics"]
    rollout_v0 = [i for i, e in enumerate(events) if e[0] == "rollout" and e[4] == 0]
    assert all(index < train_indexes[0] for index in rollout_v0)
    rollout_v1 = [i for i, e in enumerate(events) if e[0] == "rollout" and e[4] == 1]
    barrier1 = events.index(critical[5])
    assert all(barrier1 < index < train_indexes[1] for index in rollout_v1)

    assert len(events) == 2 * _NUM_PROMPTS + 12  # no hidden extra calls


def test_zero_variance_group_is_excluded_from_training_and_step_does_not_hang():
    rewards = {"s1": (1.0, 0.0), "s2": (3.0, 3.0)}  # s2: zero group variance
    services = _services(rewards)
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))  # wait_for proves no hang

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert result.optimizer_updated is True
    assert (result.accepted, result.excluded, result.pending) == (2, 2, 0)
    assert result.accepted + result.excluded + result.pending == _GROUP_SIZE * _NUM_PROMPTS

    train_events = [e for e in services.events if e[0] == "train_with_metrics"]
    assert len(train_events) == 1
    variable_group_ids = {e[2] for e in services.events if e[0] == "rollout" and e[1] == "s1"}
    frozen_group_ids = {e[2] for e in services.events if e[0] == "rollout" and e[1] == "s2"}
    assert set(train_events[0][1]) == variable_group_ids
    assert set(train_events[0][1]).isdisjoint(frozen_group_ids)  # never trained
    reasons = result.rollout_metrics["excluded_by_reason"]
    assert reasons["zero_variance"] == sum(reasons.values()) == result.excluded == 2
    assert result.policy_age == 0
    assert ("verify", 1, "receipt-v1") in services.events
    assert services.events[-1][0] == "save_checkpoint"
    assert services.events[-1][1]["policy_version"] == 1
    assert services.events[-1][2] is True


def test_legacy_selection_cannot_be_reinterpreted_as_a_raw_cursor():
    state = {"policy_version": 0, "data_cursor": 2, "step_serial": 1, "prompt_filter": {"selected_ids": ["s1", "s3"]}}
    with pytest.raises(ValueError, match="prompt_filter"):
        _controller(_services({}), initial_state=state)


def test_resume_state_drives_versions_cursor_serial_and_cumulative_counts():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(
        services,
        initial_state={
            "policy_version": 1,
            "data_cursor": 3,
            "step_serial": 3,
            "totals": {"accepted": 4, "excluded": 2, "pending": 0},
        },
    )

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 2
    rollout = [event for event in services.events if event[0] == "rollout"]
    assert {event[4] for event in rollout} == {1}
    assert {event[2] for event in rollout} == {"g4-0", "g4-1"}
    state = services.trainer.saved_states[-1]
    assert state["state"] == "committed"
    assert state["schema_version"] == 1
    assert state["policy_version"] == 2
    assert state["data_cursor"] == 5
    assert state["step_serial"] == 4
    assert state["totals"] == {"accepted": 8, "excluded": 2, "pending": 0}


def test_empty_step_advances_only_cursor_and_sidecar():
    services = _services({"s1": (1.0, 1.0), "s2": (2.0, 2.0)})
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 0
    assert result.optimizer_updated is False
    assert len(services.trainer.saved_states) == 1
    state = services.trainer.saved_states[0]
    assert state["policy_version"] == 0
    assert state["data_cursor"] == 2
    assert state["step_serial"] == 1
    assert state["totals"] == {"accepted": 0, "excluded": 4, "pending": 0}
    event = next(event for event in services.events if event[0] == "save_checkpoint")
    assert event[2] is False


def test_final_empty_draw_forwards_force_without_updating_the_version():
    services = _services({"s1": (1.0, 1.0), "s2": (2.0, 2.0)})
    controller = _controller(services)
    calls = []

    async def save(state, *, optimizer_updated, force):
        calls.append((state["policy_version"], state["data_cursor"], optimizer_updated, force))
        return False

    services.trainer.save_checkpoint = save
    result = _run(controller.run_step(_SAMPLES, force_checkpoint=True))
    assert result.state is RunState.COMMITTED and not result.optimizer_updated
    assert calls == [(0, 2, False, True)]


def test_exited_generator_keeps_the_previous_update_and_durable_cursor():
    async def exercise():
        services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
        controller = _controller(services)
        first = await controller.run_step(_SAMPLES)
        assert first.optimizer_updated and first.committed_version == 1
        services.rollout.fail = RolloutPolicyError("owned vLLM server pid=42 exited with code 0")
        with pytest.raises(RolloutPolicyError, match="g2-0.*s1.*exited with code 0"):
            await controller.run_step(_SAMPLES)
        assert controller._data_cursor == 2
        assert services.trainer.metrics_train_calls == 1
        saved, = services.trainer.saved_states
        assert (saved["policy_version"], saved["data_cursor"], saved["step_serial"]) == (1, 2, 1)
        with pytest.raises(ControllerStateError):
            await controller.run_step(_SAMPLES)

    _run(exercise())


def test_checkpoint_failure_does_not_commit_version_or_allow_another_step():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.fail_save = RuntimeError("checkpoint storage failed")
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.committed_version == 0
    assert result.optimizer_updated is False
    assert "checkpoint storage failed" in result.error
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))


@pytest.mark.parametrize(
    ("slot", "critical_prefix"),
    [
        ("train", 1),
        ("pause", 2),  # generator quiesce refused: publish never runs
        ("publish", 3),
        ("verify", 4),  # half-update: weights published but verification refused
        ("probe", 5),  # generator died right after verification
    ],
)
def test_slot_failure_reaches_failed_terminal_state_without_fake_commit(slot, critical_prefix):
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    exc = RuntimeError(f"{slot} exploded")
    if slot == "pause":
        services.generator.fail_pause = exc
    elif slot == "train":
        services.trainer.fail_train = exc
    elif slot == "publish":
        services.trainer.fail_publish = exc
    elif slot == "verify":
        services.generator.fail_verify = exc
    else:
        services.generator.fail_probe = exc
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    # Never a fake commit: the run stays on the previously verified version,
    # even when publish/verify already happened (half-update, dead generator).
    assert result.committed_version == 0
    assert result.optimizer_updated is False
    assert result.error  # failure reason is recorded on the result
    assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
    assert result.accepted + result.excluded + result.pending == _GROUP_SIZE * _NUM_PROMPTS

    critical = [e for e in services.events if e[0] != "rollout"]
    assert critical[0][0] == "train_with_metrics"  # train always precedes the quiesce
    assert len(critical) == critical_prefix
    # The train slot rides the metrics seam; every other slot keeps its name.
    assert critical[-1][0] == ("train_with_metrics" if slot == "train" else slot)
    if slot == "pause":  # weights computed but the swap never started
        assert ("publish", 1) not in critical
    if slot == "verify":  # half-update: published, but never verified/resumed
        assert ("publish", 1) in critical
        assert ("probe", 1) not in critical
    if slot == "probe":  # weights verified, but born-fresh generation died
        assert ("verify", 1, "receipt-v1") in critical

    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))  # a failed run accepts no next step


def test_rubric_exception_reaches_failed_terminal_state_with_unresolved_slots():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    # Rubric bugs never become reward; they fail the whole step.
    services.rollout.fail = RuntimeError("rubric exploded")
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.committed_version == 0
    assert result.optimizer_updated is False
    # The aborted step resolves nothing; all rollout slots stay pending.
    assert (result.accepted, result.excluded, result.pending) == (0, 0, 4)
    assert [e for e in services.events if e[0] != "rollout"] == []
    assert len([e for e in services.events if e[0] == "rollout"]) == 1


def test_nonfinite_logprob_rejected_by_trainer_fails_step():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.fail_train = ValueError("nonfinite behavior logprob in training batch")
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.committed_version == 0
    assert result.optimizer_updated is False
    assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
    critical = [e for e in services.events if e[0] != "rollout"]
    assert critical[-1][0] == "train_with_metrics"
    assert ("publish", 1) not in critical


@pytest.mark.parametrize("slot", ["train", "pause", "publish", "verify", "probe"])
def test_cancellation_mid_transaction_propagates_and_latches_failed(slot):
    """A CancelledError anywhere from ``train`` onward must propagate, latch
    the controller FAILED, and leave every later step with zero service
    calls — uniformly for the whole commit path, not just inside train."""

    async def exercise():
        services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
        service = (
            services.trainer if slot in ("train", "publish") else services.generator
        )
        entered = asyncio.Event()
        setattr(service, f"block_{slot}", True)
        setattr(service, f"{slot}_entered", entered)
        controller = _controller(services)

        task = asyncio.create_task(controller.run_step(_SAMPLES))
        await entered.wait()
        events_before = list(services.events)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
        # Nothing may run past the cancelled call.
        assert services.events == events_before

        with pytest.raises(ControllerStateError):
            await controller.run_step(_SAMPLES)  # latched: step refused ...
        assert services.events == events_before  # ... with zero service calls

    asyncio.run(exercise())


def test_failed_run_refuses_every_later_step():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.fail_publish = RuntimeError("nccl rendezvous timeout")
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))
    assert result.state is RunState.FAILED
    assert result.committed_version == 0

    # The refused step must not add any service calls to the failed first step.
    events_after_failure = list(services.events)
    with pytest.raises(ControllerStateError, match="FAILED"):
        _run(controller.run_step(_SAMPLES))

    assert services.events == events_after_failure
    assert len([e for e in services.events if e[0] == "rollout"]) == _NUM_PROMPTS


def test_all_groups_zero_variance_commits_nothing_and_does_not_hang():
    rewards = {"s1": (3.0, 3.0), "s2": (3.0, 3.0)}  # every group zero-variance
    services = _services(rewards)
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))  # wait_for proves no hang

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 0  # nothing to commit: version unchanged
    assert result.optimizer_updated is False
    assert result.error is None
    assert (result.accepted, result.excluded, result.pending) == (0, 4, 0)
    # Exclusion never erases observability: the zero-variance rewards are
    # still recorded per group_id, in rollout order.
    group_id_by_sample = {e[1]: e[2] for e in services.events if e[0] == "rollout"}
    assert result.rewards == {
        group_id_by_sample["s1"]: (3.0, 3.0),
        group_id_by_sample["s2"]: (3.0, 3.0),
    }
    # Rollouts resolved; the entire commit path stayed untouched.
    assert len([e for e in services.events if e[0] == "rollout"]) == _NUM_PROMPTS
    for untouched in ("train", "release_train_memory", "pause", "publish", "verify", "probe"):
        assert [e for e in services.events if e[0] == untouched] == []

    # A vacuous step is not a failure: the next normal step still commits.
    rewards["s1"] = (1.0, 0.0)
    rewards["s2"] = (1.0, 0.0)
    second = _run(controller.run_step(_SAMPLES))
    assert second.state is RunState.COMMITTED
    assert second.committed_version == 1


# ---------------------------------------------------------------------------
# Critic-free PPO admission (batch-level baseline, attached advantages)
# ---------------------------------------------------------------------------


def test_ppo_admits_group_local_zero_variance_when_the_batch_has_variance():
    # s1 is group-locally flat (excluded under GRPO) but the global batch
    # baseline still yields a learning signal, so BOTH groups are admitted.
    services = _services({"s1": (1.0, 1.0), "s2": (0.0, 3.0)})
    controller = _controller(services, algorithm=_ppo_algorithm())

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert result.optimizer_updated is True
    assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
    assert result.rollout_metrics["signals"]["accepted_trajectories"] == result.accepted
    assert len(services.trainer.received_groups) == 1
    assert len(services.trainer.received_groups[0]) == 2


def test_ppo_admitted_groups_carry_the_exact_batch_advantages():
    # Unnormalized batch baseline over [1, 1, 0, 3]: global mean 1.25 (exact
    # in binary), so the attached tuples pin exactly, in sibling order.
    services = _services({"s1": (1.0, 1.0), "s2": (0.0, 3.0)})
    controller = _controller(
        services, algorithm=_ppo_algorithm(normalize_advantage=False)
    )

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    admitted = services.trainer.received_groups[0]
    assert [group.advantages for group in admitted] == [
        (-0.25, -0.25),
        (-1.25, 1.75),
    ]
    # The attachment rides the admitted records; rollouts stay identical.
    for group in admitted:
        assert len(group.advantages) == len(group.rollouts)


def test_ppo_globally_equal_rewards_take_the_existing_empty_step_path():
    services = _services({"s1": (0.5, 0.5), "s2": (0.5, 0.5)})
    controller = _controller(services, algorithm=_ppo_algorithm())

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 0  # vacuous step: no fake commit
    assert result.optimizer_updated is False
    assert (result.accepted, result.excluded, result.pending) == (0, 4, 0)
    # The whole commit path stayed untouched, exactly like GRPO zero variance.
    for untouched in ("train", "release_train_memory", "pause", "publish", "verify", "probe"):
        assert [e for e in services.events if e[0] == untouched] == []


def test_ppo_all_untrainable_groups_take_the_empty_step_without_estimating():
    # No trainable group at all: there is no batch to estimate over (the PPO
    # estimator is loud about empty input), so classification must not call
    # it and every slot is excluded through the existing empty-step path.
    plans = {
        "s1": ((None, RolloutStatus.ERROR_UNKNOWN), (None, RolloutStatus.ERROR_UNKNOWN)),
        "s2": ((None, RolloutStatus.ERROR_UNKNOWN), (None, RolloutStatus.ERROR_UNKNOWN)),
    }
    events = []
    services = SimpleNamespace(
        events=events,
        rollout=_FakePlannedRolloutService(events, plans),
        trainer=_FakeTrainerService(events),
        generator=_FakeGeneratorService(events),
    )
    controller = _controller(services, algorithm=_ppo_algorithm())

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.optimizer_updated is False
    assert (result.accepted, result.excluded, result.pending) == (0, 4, 0)
    assert services.trainer.received_groups == []


class _FaultInjectionEnvironment:
    async def init(self, sample):
        return EnvInit(sample.messages)

    async def close(self):
        pass


@pytest.mark.parametrize("message_environment", [False, True], ids=["function", "message"])
def test_all_infra_rollouts_fail_without_committing_step(message_environment, caplog):
    services = _services({})
    attempts = []
    reward_calls = []
    private_detail = "raw prompt/image/authorization data"

    async def generate(request_id, token_ids):
        attempts.append(request_id)
        status = 503 if len(attempts) == 1 else 502
        raise VLLMHTTPError(private_detail, status_code=status, body=private_detail.encode())

    def reward_fn(*args):
        reward_calls.append(args)
        return 1.0

    options = {}
    if message_environment:
        options = {
            "config": MessageEnvironmentConfig(
                factory="test_sync_controller:_FaultInjectionEnvironment", max_context_tokens=8
            ),
            "environment_factory": _FaultInjectionEnvironment,
        }
    services.rollout = RolloutService(
        renderer=SimpleNamespace(render=lambda messages: SimpleNamespace(token_ids=(4, 2))),
        generator=SimpleNamespace(generate=generate),
        reward_fn=reward_fn,
        **options,
    )
    controller = _controller(
        services,
        initial_state={
            "policy_version": 3,
            "data_cursor": 8,
            "step_serial": 4,
            "totals": {"accepted": 12, "excluded": 4, "pending": 0},
        },
    )

    result = _run(controller.run_step(_SAMPLES, force_checkpoint=True, include_groups=True))

    assert result.state is RunState.FAILED
    assert result.committed_version == 3
    assert result.optimizer_updated is False
    assert (result.accepted, result.excluded, result.pending) == (0, 4, 0)
    assert result.rewards == {"g5-0": (), "g5-1": ()}
    assert result.rollout_metrics["num_rollouts"] == 4
    assert "VLLMHTTPError" in result.error and "503" in result.error
    assert "502" not in result.error and private_detail not in result.error
    assert private_detail not in caplog.text
    assert all(identity in result.error for identity in ("s1", "s2", "g5-0", "g5-1"))
    assert "4/4" in result.error
    assert len(attempts) == 4
    assert reward_calls == []
    assert services.events == []
    assert services.trainer.saved_states == []
    assert controller._data_cursor == 8
    assert controller._totals == {"accepted": 12, "excluded": 4, "pending": 0}
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))
    assert len(attempts) == 4


class _TerminalFaultInjectionEnvironment(_FaultInjectionEnvironment):
    async def step(self, assistant_message):
        return EnvStep(done=True)


@pytest.mark.parametrize("schedule", [ScheduleMode.STATIC_DISJOINT, ScheduleMode.COLOCATED_SLEEP])
@pytest.mark.parametrize("message_environment", [False, True], ids=["function", "message"])
@pytest.mark.parametrize("stale", [False, True], ids=["ordinary-infra", "hard-policy"])
def test_mixed_rollout_group_stops_before_optimizer_only_for_hard_policy_failure(
    schedule, message_environment, stale
):
    async def exercise():
        if schedule is ScheduleMode.COLOCATED_SLEEP:
            services = _colocated_services({})
        else:
            services = _services({})
        reward_calls = []
        good_scored = asyncio.Event()

        async def generate(request_id, token_ids):
            if request_id.startswith("g1-0-"):
                return _completion(request_id, 0)
            await good_scored.wait()
            if stale:
                raise RolloutPolicyError("first cause: expected policy 0, server reported policy 1")
            raise VLLMHTTPError("temporarily unavailable", status_code=503)

        def score(sample, completion):
            reward_calls.append(sample.sample_id)
            if len(reward_calls) == _GROUP_SIZE:
                good_scored.set()
            return 1.0 if len(reward_calls) == 1 else 0.0

        options = {}
        if message_environment:
            options = {
                "config": MessageEnvironmentConfig(
                    factory="test_sync_controller:_TerminalFaultInjectionEnvironment", max_context_tokens=8
                ),
                "environment_factory": _TerminalFaultInjectionEnvironment,
            }
        services.rollout = RolloutService(
            renderer=SimpleNamespace(
                render=lambda messages: SimpleNamespace(token_ids=(4, 2)),
                parse_completion=lambda *args: SimpleNamespace(content="answer"),
            ),
            generator=SimpleNamespace(generate=generate),
            reward_fn=score,
            **options,
        )
        controller = _controller(services, schedule=schedule, max_concurrent_rollout_groups=2)
        if stale:
            with pytest.raises(RolloutPolicyError, match="g1-1.*s2.*first cause: expected policy 0"):
                await controller.run_step(_SAMPLES)
            assert services.trainer.received_groups == []
            assert services.trainer.saved_states == []
            assert services.events == []
            with pytest.raises(ControllerStateError):
                await controller.run_step(_SAMPLES)
        else:
            result = await controller.run_step(_SAMPLES)
            assert result.state is RunState.COMMITTED and result.optimizer_updated
            assert (result.accepted, result.excluded, result.pending) == (2, 2, 0)
            assert services.trainer.metrics_train_calls == 1
        assert reward_calls == ["s1", "s1"]

    _run(exercise())


@pytest.mark.parametrize("changed", ["group_id", "sample_id", "sibling_sample_id", "sibling_policy_version"])
def test_rollout_group_rejects_wrong_identity_before_training(changed):
    services = _services({})
    original = _FakeRolloutService([], {"s1": (1.0, 0.0), "s2": (1.0, 0.0)})

    async def corrupt(sample, group_id, group_size, policy_version):
        group = await original.run_group(sample, group_id, group_size, policy_version)
        if changed == "sibling_sample_id":
            rollouts = (dataclasses.replace(group.rollouts[0], sample_id="wrong"), group.rollouts[1])
            return dataclasses.replace(group, rollouts=rollouts)
        if changed == "sibling_policy_version":
            rollouts = (
                _completed_rollout(sample.sample_id, "wrong-version", 1.0, policy_version + 1),
                group.rollouts[1],
            )
            return dataclasses.replace(group, rollouts=rollouts)
        return dataclasses.replace(group, **{changed: "wrong"})

    services.rollout = SimpleNamespace(run_group=corrupt)
    controller = _controller(services)
    with pytest.raises(ValueError, match="g1-0.*s1"):
        _run(controller.run_step(_SAMPLES))
    assert services.events == []
    assert services.trainer.received_groups == []


def test_freeze_step_all_infra_rollouts_fail_before_probe():
    services = _services({})
    plan = ((None, RolloutStatus.ERROR_INFRA),) * _GROUP_SIZE
    services.rollout = _FakePlannedRolloutService(services.events, {"s1": plan, "s2": plan})
    controller = _controller(services)

    result = _run(controller.freeze_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert (result.accepted, result.excluded, result.pending) == (0, 4, 0)
    assert "4/4" in result.error
    assert [event[0] for event in services.events] == ["rollout", "rollout"]


@pytest.mark.parametrize(
    ("reward", "status"),
    [
        (None, RolloutStatus.COMPLETED),
        (None, RolloutStatus.ERROR_UNKNOWN),
        (None, RolloutStatus.FIRST_PROMPT_TOO_LONG),
        (-1.0, RolloutStatus.REPETITION),
    ],
)
def test_one_non_infra_slot_keeps_the_excluded_step_vacuous(reward, status):
    services = _services({})
    infra = (None, RolloutStatus.ERROR_INFRA)
    plans = {"s1": (infra, infra), "s2": (infra, (reward, status))}
    services.rollout = _FakePlannedRolloutService(services.events, plans)

    result = _run(_controller(services).run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert (result.accepted, result.excluded, result.pending) == (0, 4, 0)
    assert result.optimizer_updated is False
    assert services.trainer.saved_states[0]["data_cursor"] == 2


def test_ppo_untrainable_groups_never_reach_the_batch_baseline():
    # The s2 group carries an infra sibling, so the whole group is excluded;
    # its 100.0 rewards must not shift the global baseline of the one
    # trainable group (mean over [1, 3] only, unnormalized: (-1, 1)).
    plans = {
        "s1": ((1.0, RolloutStatus.COMPLETED), (3.0, RolloutStatus.COMPLETED)),
        "s2": ((100.0, RolloutStatus.COMPLETED), (100.0, RolloutStatus.ERROR_INFRA)),
    }
    events = []
    services = SimpleNamespace(
        events=events,
        rollout=_FakePlannedRolloutService(events, plans),
        trainer=_FakeTrainerService(events),
        generator=_FakeGeneratorService(events),
    )
    controller = _controller(
        services, algorithm=_ppo_algorithm(normalize_advantage=False)
    )

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert (result.accepted, result.excluded, result.pending) == (2, 2, 0)
    assert len(services.trainer.received_groups) == 1
    (admitted,) = services.trainer.received_groups[0]
    assert admitted.sample_id == "s1"
    assert admitted.advantages == (-1.0, 1.0)


def test_grpo_admitted_groups_also_carry_their_group_advantages():
    # GRPO admission semantics are unchanged (the flat s2 group stays
    # excluded); the admitted group now carries the same per-group values
    # the training bridge used to recompute: mean 0.5, std 0.5 -> (-1, 1).
    services = _services({"s1": (0.0, 1.0), "s2": (2.0, 2.0)})
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert (result.accepted, result.excluded, result.pending) == (2, 2, 0)
    (admitted,) = services.trainer.received_groups[0]
    assert admitted.sample_id == "s1"
    assert admitted.advantages == (-1.0, 1.0)


# ---------------------------------------------------------------------------
# Actor-critic (gae) admission: the batch estimator is bypassed entirely
# ---------------------------------------------------------------------------


def _gae_algorithm(**overrides):
    from titaninfra.config import CriticConfig

    kwargs = dict(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        advantage_estimator="gae",
        critic=CriticConfig(gae_gamma=0.5, gae_lambda=0.5, value_coef=0.5),
    )
    kwargs.update(overrides)
    return PPOConfig(**kwargs)


def _rendered_completion(request_id: str, policy_version: int) -> Completion:
    return Completion(
        token_ids=(91, 17),
        behavior_logprobs=(-0.2, -0.3),
        finish_reason="stop",
        policy_version=policy_version,
        request_id=request_id,
        message={"role": "assistant", "content": "ok"},
        provenance=TokenProvenance.RENDERED,
    )


def _rendered_group(sample_id, group_id, rewards, policy_version) -> RolloutGroup:
    """A trainable-status group whose completions carry no BEHAVIOR tokens."""
    return RolloutGroup(
        group_id=group_id,
        sample_id=sample_id,
        rollouts=tuple(
            Rollout(
                sample_id=sample_id,
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(
                    Turn(completion=_rendered_completion(f"{group_id}-{index}", policy_version)),
                ),
                reward=RubricOutput(reward=reward),
            )
            for index, reward in enumerate(rewards)
        ),
    )


def test_gae_admits_group_local_and_global_zero_reward_variance():
    # Zero reward variance never excludes the critic arm: token-level GAE
    # against learned values still yields a learning signal.
    services = _services({"s1": (1.0, 1.0), "s2": (1.0, 1.0)})
    controller = _controller(services, algorithm=_gae_algorithm())

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert result.optimizer_updated is True
    assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
    assert result.rollout_metrics["signals"]["accepted_trajectories"] == result.accepted
    assert len(services.trainer.received_groups) == 1


def test_gae_admitted_groups_carry_no_scalar_advantages():
    services = _services({"s1": (1.0, 0.0), "s2": (0.5, 0.25)})
    controller = _controller(services, algorithm=_gae_algorithm())

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    admitted = services.trainer.received_groups[0]
    assert len(admitted) == 2
    for group in admitted:
        assert group.advantages is None, (
            "the gae arm never fabricates scalar batch-mean advantages; "
            "token-level GAE lands in the trainer transaction"
        )


def test_gae_never_calls_the_batch_advantage_estimator(monkeypatch):
    import titaninfra.rl.scheduling.controller as controller_module

    def _forbidden(groups, algorithm):
        raise AssertionError("advantages_for_groups must not run for the gae arm")

    monkeypatch.setattr(controller_module, "advantages_for_groups", _forbidden)
    services = _services({"s1": (1.0, 0.0), "s2": (0.0, 3.0)})
    controller = _controller(services, algorithm=_gae_algorithm())

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.optimizer_updated is True


def test_gae_excludes_groups_without_behavior_tokens_and_counts_them():
    events = []
    services = SimpleNamespace(
        events=events,
        rollout=None,
        trainer=_FakeTrainerService(events),
        generator=_FakeGeneratorService(events),
    )

    class _MixedProvenanceRolloutService:
        async def run_group(self, sample, group_id, group_size, policy_version):
            events.append(("rollout", sample.sample_id, group_id, group_size, policy_version))
            if sample.sample_id == "s1":
                return _group(sample.sample_id, group_id, (1.0, 0.0), policy_version)
            return _rendered_group(sample.sample_id, group_id, (1.0, 0.0), policy_version)

    services.rollout = _MixedProvenanceRolloutService()
    controller = _controller(services, algorithm=_gae_algorithm())

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.optimizer_updated is True
    # The RENDERED-only group is explicitly excluded and counted; its rewards
    # never fabricate a training signal.
    assert (result.accepted, result.excluded, result.pending) == (2, 2, 0)
    (admitted,) = services.trainer.received_groups[0]
    assert admitted.sample_id == "s1"


def test_gae_all_behavior_free_groups_take_the_honest_empty_step():
    events = []
    services = SimpleNamespace(
        events=events,
        rollout=None,
        trainer=_FakeTrainerService(events),
        generator=_FakeGeneratorService(events),
    )

    class _AllRenderedRolloutService:
        async def run_group(self, sample, group_id, group_size, policy_version):
            events.append(("rollout", sample.sample_id, group_id, group_size, policy_version))
            return _rendered_group(sample.sample_id, group_id, (1.0, 0.0), policy_version)

    services.rollout = _AllRenderedRolloutService()
    controller = _controller(services, algorithm=_gae_algorithm())

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 0  # no optimizer update, no fake commit
    assert result.optimizer_updated is False
    assert (result.accepted, result.excluded, result.pending) == (0, 4, 0)
    for untouched in ("train", "release_train_memory", "pause", "publish", "verify", "probe"):
        assert [e for e in services.events if e[0] == untouched] == []


def test_gae_untrainable_groups_are_still_excluded_whole():
    plans = {
        "s1": ((1.0, RolloutStatus.COMPLETED), (3.0, RolloutStatus.COMPLETED)),
        "s2": ((100.0, RolloutStatus.COMPLETED), (100.0, RolloutStatus.ERROR_INFRA)),
    }
    events = []
    services = SimpleNamespace(
        events=events,
        rollout=_FakePlannedRolloutService(events, plans),
        trainer=_FakeTrainerService(events),
        generator=_FakeGeneratorService(events),
    )
    controller = _controller(services, algorithm=_gae_algorithm())

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert (result.accepted, result.excluded, result.pending) == (2, 2, 0)
    (admitted,) = services.trainer.received_groups[0]
    assert admitted.sample_id == "s1"
    assert admitted.advantages is None


def test_batch_mean_still_requires_reward_variance_after_the_gae_change():
    # The critic-free PPO arm keeps the global-zero-variance empty step.
    services = _services({"s1": (0.5, 0.5), "s2": (0.5, 0.5)})
    controller = _controller(services, algorithm=_ppo_algorithm())

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.optimizer_updated is False
    assert (result.accepted, result.excluded, result.pending) == (0, 4, 0)


def test_frozen_diagnostic_does_not_advance_persistent_step_serial():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)

    frozen = _run(controller.freeze_step(_SAMPLES))
    assert frozen.state is RunState.COMMITTED
    assert frozen.optimizer_updated is False

    committed = _run(controller.run_step(_SAMPLES))
    assert committed.state is RunState.COMMITTED
    assert services.trainer.saved_states[-1]["step_serial"] == 1
    rollout_ids = [event[2] for event in services.events if event[0] == "rollout"]
    assert rollout_ids == ["diagnostic1-0", "diagnostic1-1", "g1-0", "g1-1"]


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_prompt_input_failure_identifies_sample_without_recording_raw_content(error, caplog):
    import traceback

    services = _services({})
    private = "private prompt and image details"
    calls = []

    def render(messages):
        calls.append(messages)
        raise error(private)

    services.rollout = RolloutService(
        renderer=SimpleNamespace(render=render),
        generator=SimpleNamespace(generate=lambda *args: pytest.fail("unexpected generation")),
        reward_fn=lambda *args: pytest.fail("unexpected scoring"),
    )
    controller = _controller(services)
    with pytest.raises(error, match="g1-0.*s1.*prompt rendering failed") as result:
        _run(controller.run_step(_SAMPLES, force_checkpoint=True))
    assert private not in "".join(traceback.format_exception(result.value))
    assert private not in caplog.text
    assert controller._version == controller._data_cursor == services.rollout._request_serial == 0
    assert services.trainer.received_groups == services.trainer.saved_states == services.events == []
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))
    assert calls == [_SAMPLES[0].messages]


def test_missing_rollout_sibling_identifies_the_exact_group_and_aborts():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.rollout.sibling_count = 1
    controller = _controller(services)
    with pytest.raises(ValueError, match="g1-0.*s1.*received 1, expected group_size=2"):
        _run(controller.run_step(_SAMPLES, force_checkpoint=True))
    assert len(services.events) == 1
    assert services.trainer.received_groups == services.trainer.saved_states == []
    assert controller._version == controller._data_cursor == 0


def test_rollout_group_sibling_count_mismatch_fails_loud_and_latches():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.rollout.sibling_count = 3  # service ignored algorithm.group_size
    controller = _controller(services)

    with pytest.raises(ValueError, match="g1-0.*s1.*group_size"):
        _run(controller.run_step(_SAMPLES))

    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))
    # Loud failure: only the violating rollout call was ever made.
    assert len([e for e in services.events if e[0] == "rollout"]) == 1
    assert [e for e in services.events if e[0] != "rollout"] == []


def test_commit_saved_groups_rejects_non_rollout_group_loudly_and_latches():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)

    with pytest.raises(TypeError, match="RolloutGroup"):
        _run(controller.commit_saved_groups([object()]))

    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))
    assert services.events == []  # validation fired before any service call


def test_mixed_rewards_recorded_in_rollout_order_without_fabricating_missing_values():
    """Mixed-reward closure: finite rewards keep rollout order; a rollout
    without a reward (an infra sibling) is omitted, never faked as 0.0."""
    plans = {
        "s1": ((2.5, RolloutStatus.COMPLETED), (0.5, RolloutStatus.COMPLETED)),
        "s2": ((None, RolloutStatus.ERROR_INFRA), (1.5, RolloutStatus.COMPLETED)),
    }
    events = []
    services = SimpleNamespace(
        events=events,
        rollout=_FakePlannedRolloutService(events, plans),
        trainer=_FakeTrainerService(events),
        generator=_FakeGeneratorService(events),
    )
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    # Closure: s1 admitted (2 trainable with finite rewards); the s2 group
    # carries an infra sibling, so the whole group is excluded (2).
    assert (result.accepted, result.excluded, result.pending) == (2, 2, 0)
    assert result.accepted + result.excluded + result.pending == _GROUP_SIZE * _NUM_PROMPTS

    group_id_by_sample = {e[1]: e[2] for e in events if e[0] == "rollout"}
    assert set(result.rewards) == set(group_id_by_sample.values())
    # Original rollout order preserved ...
    assert result.rewards[group_id_by_sample["s1"]] == (2.5, 0.5)
    # ... and the no-reward infra sibling is omitted, not recorded as 0.0.
    assert result.rewards[group_id_by_sample["s2"]] == (1.5,)
    assert 0.0 not in result.rewards[group_id_by_sample["s2"]]

    # Training admission is unchanged: only the fully-resolved group trains.
    assert len(services.trainer.received_groups) == 1
    assert [g.group_id for g in services.trainer.received_groups[0]] == [
        group_id_by_sample["s1"]
    ]


def test_failed_step_rewards_close_with_what_actually_resolved():
    """Failure closure: an aborted rollout phase records no rewards and every
    slot stays pending; a commit-path failure keeps the resolved groups' raw
    rewards observable on the FAILED result while the version never moves."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.rollout.fail = RuntimeError("rubric exploded")
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.rewards == {}  # nothing resolved: no reward record at all
    assert (result.accepted, result.excluded, result.pending) == (0, 0, 4)

    services = _services({"s1": (1.0, 0.0), "s2": (2.5, 0.5)})
    services.trainer.fail_train = RuntimeError("nonfinite behavior logprob in training batch")
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    # Raw rewards are observability, never policy reward: the committed
    # version stays at the last fully verified one.
    assert result.committed_version == 0
    assert result.optimizer_updated is False
    assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
    rollout_group_ids = {e[2] for e in services.events if e[0] == "rollout"}
    assert set(result.rewards) == rollout_group_ids
    assert set(map(tuple, result.rewards.values())) == {(1.0, 0.0), (2.5, 0.5)}


# ---------------------------------------------------------------------------
# Rollout diagnostics evidence (rollout_metrics / rollout_groups)
# ---------------------------------------------------------------------------


def test_step_result_rollout_fields_default_none_and_positional_construction_compatible():
    """The two trailing evidence fields are backward compatible: legacy
    positional construction and equality semantics stay unchanged."""
    legacy = StepResult(RunState.FAILED, 3, 1, 2, 0, False, "boom")
    assert legacy.rollout_metrics is None
    assert legacy.rollout_groups is None
    assert legacy.training_metrics is None  # trailing default, same pattern
    assert legacy == StepResult(
        state=RunState.FAILED,
        committed_version=3,
        accepted=1,
        excluded=2,
        pending=0,
        optimizer_updated=False,
        error="boom",
    )


def test_run_step_default_fills_metrics_from_real_groups_without_groups():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    metrics = result.rollout_metrics
    assert isinstance(metrics, dict)
    assert metrics["num_groups"] == 2
    assert metrics["num_rollouts"] == 4
    assert metrics["policy_versions"] == {"min": 0, "max": 0}
    # The metrics summarize the actually resolved groups, in order — never
    # fabricated independently of the rollout evidence.
    rollout_events = [e for e in services.events if e[0] == "rollout"]
    assert [g["group_id"] for g in metrics["groups"]] == [e[2] for e in rollout_events]
    assert metrics["rewards"]["mean"] == pytest.approx(0.5)
    # Raw groups are not carried unless requested.
    assert result.rollout_groups is None


def test_run_step_include_groups_attaches_the_real_group_objects():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES, include_groups=True))

    assert result.state is RunState.COMMITTED
    assert result.rollout_groups is not None
    assert all(isinstance(group, RolloutGroup) for group in result.rollout_groups)
    assert [group.group_id for group in result.rollout_groups] == ["g1-0", "g1-1"]
    assert [group.sample_id for group in result.rollout_groups] == ["s1", "s2"]
    assert result.rollout_metrics is not None
    assert result.rollout_metrics["num_groups"] == 2


def test_run_step_rollout_failure_leaves_rollout_evidence_none():
    """A failure before/within the rollout phase has no groups to summarize:
    both evidence fields stay None even when groups were requested."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.rollout.fail = RuntimeError("backend down")
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES, include_groups=True))

    assert result.state is RunState.FAILED
    assert result.rollout_metrics is None
    assert result.rollout_groups is None


def test_run_step_commit_failure_still_carries_rollout_evidence():
    """Groups resolved before a commit-path failure stay observable on the
    FAILED result, with or without the raw-group attachment."""
    for include_groups in (False, True):
        services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
        services.trainer.fail_train = RuntimeError("optimizer exploded")
        controller = _controller(services)

        result = _run(controller.run_step(_SAMPLES, include_groups=include_groups))

        assert result.state is RunState.FAILED
        assert result.committed_version == 0
        assert result.rollout_metrics is not None
        assert result.rollout_metrics["num_groups"] == 2
        assert result.rollout_metrics["num_rollouts"] == 4
        if include_groups:
            assert [g.group_id for g in result.rollout_groups] == ["g1-0", "g1-1"]
        else:
            assert result.rollout_groups is None


def test_freeze_step_default_fills_metrics_and_include_groups_attaches_them():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)

    result = _run(controller.freeze_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.rollout_metrics is not None
    assert result.rollout_metrics["num_groups"] == 2
    assert result.rollout_metrics["num_rollouts"] == 4
    assert result.rollout_groups is None

    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)

    result = _run(controller.freeze_step(_SAMPLES, include_groups=True))

    assert result.state is RunState.COMMITTED
    assert result.rollout_groups is not None
    assert [g.group_id for g in result.rollout_groups] == ["diagnostic1-0", "diagnostic1-1"]
    assert result.rollout_metrics is not None
    assert result.rollout_metrics["num_groups"] == 2


def test_freeze_step_probe_failure_still_carries_rollout_evidence():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.generator.fail_probe = RuntimeError("born-fresh probe crashed")
    controller = _controller(services)

    result = _run(controller.freeze_step(_SAMPLES, include_groups=True))

    assert result.state is RunState.FAILED
    assert result.rollout_metrics is not None
    assert result.rollout_metrics["num_groups"] == 2
    assert [g.group_id for g in result.rollout_groups] == ["diagnostic1-0", "diagnostic1-1"]


# ---------------------------------------------------------------------------
# Training metrics evidence (training_metrics)
# ---------------------------------------------------------------------------


def test_step_result_training_metrics_keeps_its_position_with_trailing_weight_ulp_default():
    """``weight_ulp_metrics`` appends AFTER ``training_metrics``: every older
    field keeps its position and every legacy construction — positional or
    keyword — stays valid."""
    fields = [f.name for f in dataclasses.fields(StepResult)]
    assert fields[-5:] == [
        "rollout_metrics",
        "rollout_groups",
        "training_metrics",
        "weight_ulp_metrics",
        "policy_age",
    ]
    legacy = StepResult(
        RunState.COMMITTED, 3, 2, 2, 0, True, None, {}, None, None, {"num_groups": 2}
    )
    assert legacy.rollout_metrics == {"num_groups": 2}
    assert legacy.training_metrics is None
    assert legacy.weight_ulp_metrics is None
    replaced = dataclasses.replace(legacy, rollout_metrics={"num_rollouts": 4})
    assert replaced.training_metrics is None  # untouched by evidence attachment
    assert replaced.weight_ulp_metrics is None
    assert replaced.rollout_metrics == {"num_rollouts": 4}


def test_run_step_with_metrics_seam_commits_and_carries_the_manifest():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert services.trainer.metrics_train_calls == 1
    assert services.trainer.legacy_train_calls == 0  # the metrics path is preferred
    train_events = [e for e in services.events if e[0] == "train_with_metrics"]
    assert train_events == [(("train_with_metrics", ("g1-0", "g1-1"), 0))]
    # The manifest rides the committed result; every other evidence field is
    # exactly what the pre-metrics path produced.
    assert result.training_metrics == {"loss": 1.5, "grad_norm": 0.5}
    assert result.rollout_metrics is not None
    assert result.rollout_metrics["num_groups"] == 2
    assert result.rollout_groups is None
    assert result.optimizer_updated is True


def test_run_step_metrics_failure_before_commit_carries_no_manifest():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.fail_train = RuntimeError("optimizer exploded")
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.training_metrics is None  # the step never produced one
    assert result.rollout_metrics is not None  # rollout evidence unchanged


@pytest.mark.parametrize("fail_attr", ["fail_pause", "fail_publish", "fail_verify", "fail_probe", "fail_save"])
def test_run_step_post_training_failure_still_carries_the_manifest(fail_attr):
    """The optimizer step really happened even when the transaction dies
    before the checkpoint barrier: the FAILED result keeps the produced
    training_metrics alongside the version/count/rollout evidence."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    target = services.trainer if fail_attr in ("fail_publish", "fail_save") else services.generator
    setattr(target, fail_attr, RuntimeError(f"{fail_attr} boom"))
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.committed_version == 0  # never announced: last verified version
    assert result.optimizer_updated is False
    assert result.training_metrics == {"loss": 1.5, "grad_norm": 0.5}
    assert result.rollout_metrics is not None
    assert result.rollout_metrics["num_groups"] == 2
    # The failure evidence is unchanged by the new field.
    assert result.weight_verification is None
    assert result.probe is None
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))


def test_run_step_legacy_train_only_seam_keeps_the_original_path():
    """A pre-metrics trainer fake (only ``train``) drives the exact original
    call sequence and reports training_metrics=None — never fabricated."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    # The legacy seam shape: no callable train_with_metrics at all.
    services.trainer.train_with_metrics = None
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert services.trainer.legacy_train_calls == 1
    assert services.trainer.metrics_train_calls == 0
    assert ("train", ("g1-0", "g1-1"), 0) in services.events
    assert not any(e[0] == "train_with_metrics" for e in services.events)
    assert result.training_metrics is None
    # Pause/publish/verify/probe/checkpoint ordering is untouched.
    commit_events = [e[0] for e in services.events if e[0] != "rollout"]
    assert commit_events == ["train", "pause", "publish", "verify", "probe", "save_checkpoint"]


@pytest.mark.parametrize(
    "bad_result",
    [
        SimpleNamespace(policy_version="1", metrics={"loss": 1.0}),  # non-int version
        SimpleNamespace(policy_version=1, metrics=["not", "a", "mapping"]),  # non-mapping metrics
        SimpleNamespace(metrics={"loss": 1.0}),  # missing policy_version entirely
    ],
    ids=["str_version", "list_metrics", "missing_version"],
)
def test_run_step_malformed_train_with_metrics_record_fails_loudly_and_latches(bad_result):
    """The structural validation is loud in the controller's own vocabulary:
    a metrics-bearing seam returning a malformed record becomes a FAILED step
    naming the contract violation (never a silently metrics-free commit), and
    the run latches."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.train_metrics_result = bad_result
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.committed_version == 0  # never a fake commit
    assert result.training_metrics is None  # the malformed manifest is not carried
    assert "train_with_metrics" in result.error
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))
    assert services.trainer.metrics_train_calls == 1  # no hidden retry


def test_vacuous_step_with_metrics_seam_commits_with_none_manifest():
    """All zero-variance groups: no optimizer step runs at all, so no
    manifest exists — the vacuous COMMITTED keeps training_metrics=None."""
    services = _services({"s1": (3.0, 3.0), "s2": (3.0, 3.0)})
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.optimizer_updated is False
    assert result.training_metrics is None
    assert services.trainer.metrics_train_calls == 0


# ---------------------------------------------------------------------------
# Weight ULP evidence: publish receipt -> StepResult -> durable record
# ---------------------------------------------------------------------------

_WEIGHT_ULP_METRICS = {
    "version": 2,
    "sample_size": 1024,
    "num_tensors": 3,
    "delta": {
        "fractions": {
            "master_changed_fraction": 0.91,
            "served_changed_fraction": 0.001,
            "stuck_fraction": 0.909,
        },
        "capture_ratio": 0.62,
        "reason": None,
    },
    "lag": {"ulp_mean": 0.21, "ulp_max": 0.5, "reason": None},
}


def test_step_result_field_order_puts_policy_age_last():
    names = [field.name for field in dataclasses.fields(StepResult)]
    assert names[-5:] == [
        "rollout_metrics",
        "rollout_groups",
        "training_metrics",
        "weight_ulp_metrics",
        "policy_age",
    ]


def test_committed_step_carries_weight_ulp_metrics_from_publish_receipt():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.publish_receipt = SimpleNamespace(
        ulp_metrics=dict(_WEIGHT_ULP_METRICS)
    )

    result = _run(_controller(services).run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.weight_ulp_metrics == _WEIGHT_ULP_METRICS
    json.dumps(result.weight_ulp_metrics)  # carried evidence is JSON-safe


@pytest.mark.parametrize("failure_attr", ["fail_verify", "fail_probe"])
def test_failed_step_after_receipt_keeps_weight_ulp_metrics_verify_probe(failure_attr):
    """The version died after publish (verify/probe), but the publish really
    happened: the FAILED result keeps the ULP evidence exactly like the
    training manifest."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.publish_receipt = SimpleNamespace(
        ulp_metrics=dict(_WEIGHT_ULP_METRICS)
    )
    setattr(services.generator, failure_attr, RuntimeError(f"{failure_attr} boom"))

    result = _run(_controller(services).run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.committed_version == 0  # never announced
    assert result.weight_ulp_metrics == _WEIGHT_ULP_METRICS
    assert result.training_metrics == {"loss": 1.5, "grad_norm": 0.5}


def test_failed_step_after_receipt_keeps_weight_ulp_metrics_checkpoint():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.publish_receipt = SimpleNamespace(
        ulp_metrics=dict(_WEIGHT_ULP_METRICS)
    )
    services.trainer.fail_save = RuntimeError("checkpoint barrier boom")

    result = _run(_controller(services).run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.weight_ulp_metrics == _WEIGHT_ULP_METRICS


@pytest.mark.parametrize("failure_attr", ["fail_pause", "fail_publish"])
def test_failed_step_before_receipt_has_no_weight_ulp_metrics(failure_attr):
    """Nothing was published yet: no receipt exists, so there is no ULP
    evidence to carry — the field stays None, never fabricated."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.publish_receipt = SimpleNamespace(
        ulp_metrics=dict(_WEIGHT_ULP_METRICS)
    )
    if failure_attr == "fail_pause":
        services.generator.fail_pause = RuntimeError("pause boom")
    else:
        services.trainer.fail_publish = RuntimeError("publish boom")

    result = _run(_controller(services).run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.weight_ulp_metrics is None


def test_legacy_receipt_without_ulp_metrics_field_stays_none():
    """The default fake receipt is a bare string: old trainers/receipts keep
    the trailing StepResult field at None."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})

    result = _run(_controller(services).run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.weight_ulp_metrics is None


def test_non_mapping_receipt_ulp_metrics_is_a_loud_contract_violation():
    """A malformed receipt manifest fails the step loudly (FAILED result with
    the TypeError recorded) and latches the controller — never a silently
    dropped evidence."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.publish_receipt = SimpleNamespace(ulp_metrics=42)
    controller = _controller(services)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert "ulp_metrics" in result.error
    assert "mapping" in result.error
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))


# ---------------------------------------------------------------------------
# Bounded concurrent rollout groups (max_concurrent_rollout_groups)
# ---------------------------------------------------------------------------

_SAMPLES4 = _SAMPLES + (
    Sample(sample_id="s3", messages=({"role": "user", "content": "3+3?"},), metadata={"answer": "6"}),
    Sample(sample_id="s4", messages=({"role": "user", "content": "4+4?"},), metadata={"answer": "8"}),
)


class _GatedRolloutService:
    """Rollout seam with a per-call gate for deterministic concurrency tests.

    Every ``run_group`` call records its entry and blocks on its own gate
    until the test releases it, so the test observes exactly which groups are
    inflight at every moment. Cancellation is recorded and re-raised so tests
    can prove the controller cancelled and awaited every inflight group
    before letting the failure or cancellation propagate. Samples named in
    ``fail_samples`` raise once their gate is released.
    """

    def __init__(self, events, rewards_by_sample):
        self._events = events
        self._rewards = rewards_by_sample
        self.fail_samples = set()
        self.entries = []  # (sample_id, gate Event) in call order
        self.cancels = []  # sample_ids whose run_group saw CancelledError
        self._inflight = 0
        self.max_inflight = 0

    async def run_group(self, sample, group_id, group_size, policy_version):
        self._events.append(("rollout", sample.sample_id, group_id, group_size, policy_version))
        self._inflight += 1
        self.max_inflight = max(self.max_inflight, self._inflight)
        gate = asyncio.Event()
        self.entries.append((sample.sample_id, gate))
        try:
            await gate.wait()
        except asyncio.CancelledError:
            self.cancels.append(sample.sample_id)
            raise
        finally:
            self._inflight -= 1
        if sample.sample_id in self.fail_samples:
            raise RuntimeError(f"rubric exploded on {sample.sample_id}")
        return _group(sample.sample_id, group_id, self._rewards[sample.sample_id], policy_version)


def _gated_services(rewards_by_sample):
    events = []
    return SimpleNamespace(
        events=events,
        rollout=_GatedRolloutService(events, rewards_by_sample),
        trainer=_FakeTrainerService(events),
        generator=_FakeGeneratorService(events),
    )


async def _wait_until(predicate, timeout=5.0):
    """Poll with pure event-loop yields (no wall-clock logic) until the
    predicate holds; a timeout turns a broken implementation into a failure
    instead of a hung test."""

    async def poll():
        while not predicate():
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), timeout=timeout)


def test_controller_max_concurrent_rollout_groups_default_and_validation():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)
    assert controller._max_concurrent_rollout_groups == 1

    for bad in (True, False, 2.0, "2", None, [2]):
        with pytest.raises(TypeError, match="integer"):
            _controller(services, max_concurrent_rollout_groups=bad)
    for bad in (0, -3):
        with pytest.raises(ValueError, match="positive"):
            _controller(services, max_concurrent_rollout_groups=bad)


def test_concurrent_groups_complete_out_of_order_but_output_order_unchanged():
    async def exercise():
        rewards = {"s1": (1.0, 0.0), "s2": (1.0, 0.0), "s3": (1.0, 0.0), "s4": (1.0, 0.0)}
        services = _gated_services(rewards)
        controller = _controller(services, num_prompts_per_step=4, max_concurrent_rollout_groups=4)

        task = asyncio.create_task(controller.run_step(_SAMPLES4, include_groups=True))
        await _wait_until(lambda: len(services.rollout.entries) == 4)
        # Every group is inflight at once; release the gates in reverse input
        # order so completion order is the opposite of input order.
        for _, gate in reversed(services.rollout.entries):
            gate.set()
        result = await asyncio.wait_for(task, timeout=10)
        return result, services

    result, services = asyncio.run(exercise())

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert result.rollout_groups is not None
    assert [group.group_id for group in result.rollout_groups] == ["g1-0", "g1-1", "g1-2", "g1-3"]
    assert [group.sample_id for group in result.rollout_groups] == ["s1", "s2", "s3", "s4"]
    assert list(result.rewards) == ["g1-0", "g1-1", "g1-2", "g1-3"]
    # Group ids were allocated before the tasks ran, per input index.
    rollout_events = [e for e in services.events if e[0] == "rollout"]
    assert [e[2] for e in rollout_events] == ["g1-0", "g1-1", "g1-2", "g1-3"]
    # The trainer sees the groups in input order, exactly like the serial path.
    train_events = [e for e in services.events if e[0] == "train_with_metrics"]
    assert train_events == [("train_with_metrics", ("g1-0", "g1-1", "g1-2", "g1-3"), 0)]


def test_concurrent_groups_bounded_by_semaphore():
    async def exercise():
        rewards = {"s1": (1.0, 0.0), "s2": (1.0, 0.0), "s3": (1.0, 0.0), "s4": (1.0, 0.0)}
        services = _gated_services(rewards)
        controller = _controller(services, num_prompts_per_step=4, max_concurrent_rollout_groups=2)

        task = asyncio.create_task(controller.run_step(_SAMPLES4))
        await _wait_until(lambda: len(services.rollout.entries) == 2)
        # Semaphore=2: exactly two groups inflight, the rest not started.
        assert services.rollout.max_inflight == 2
        services.rollout.entries[0][1].set()
        services.rollout.entries[1][1].set()
        await _wait_until(lambda: len(services.rollout.entries) == 4)
        assert services.rollout.max_inflight == 2
        services.rollout.entries[2][1].set()
        services.rollout.entries[3][1].set()
        result = await asyncio.wait_for(task, timeout=10)
        return result, services

    result, services = asyncio.run(exercise())

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert services.rollout.max_inflight == 2


def test_default_groups_keep_rollouts_serial():
    async def exercise():
        rewards = {"s1": (1.0, 0.0), "s2": (1.0, 0.0)}
        services = _gated_services(rewards)
        controller = _controller(services)  # default: one group at a time

        task = asyncio.create_task(controller.run_step(_SAMPLES))
        await _wait_until(lambda: len(services.rollout.entries) == 1)
        # Serial: the second group does not start before the first finished.
        assert services.rollout.max_inflight == 1
        assert [sample_id for sample_id, _ in services.rollout.entries] == ["s1"]
        services.rollout.entries[0][1].set()
        await _wait_until(lambda: len(services.rollout.entries) == 2)
        assert services.rollout.entries[1][0] == "s2"
        services.rollout.entries[1][1].set()
        return await asyncio.wait_for(task, timeout=10)

    result = asyncio.run(exercise())

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1


def test_concurrent_group_failure_cancels_awaits_all_and_skips_training():
    async def exercise():
        rewards = {"s1": (1.0, 0.0), "s2": (1.0, 0.0)}
        services = _gated_services(rewards)
        services.rollout.fail_samples = {"s1"}
        controller = _controller(services, max_concurrent_rollout_groups=2)

        task = asyncio.create_task(controller.run_step(_SAMPLES))
        await _wait_until(lambda: len(services.rollout.entries) == 2)
        # Release s1: its group fails while s2 is still blocked on its gate.
        services.rollout.entries[0][1].set()
        result = await asyncio.wait_for(task, timeout=10)
        return result, services, controller

    result, services, controller = asyncio.run(exercise())

    assert result.state is RunState.FAILED
    assert result.committed_version == 0
    assert result.optimizer_updated is False
    # The rollout phase aborted: every slot stays pending, no reward record.
    assert (result.accepted, result.excluded, result.pending) == (0, 0, 4)
    assert result.rewards == {}
    assert result.rollout_metrics is None
    assert result.rollout_groups is None
    # The still-blocked sibling was cancelled and awaited before propagation.
    assert services.rollout.cancels == ["s2"]
    # No partial training: the commit path never ran.
    assert [e for e in services.events if e[0] != "rollout"] == []
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))


def test_concurrent_rollout_cancellation_cancels_awaits_all_without_latching():
    async def exercise():
        rewards = {"s1": (1.0, 0.0), "s2": (1.0, 0.0)}
        services = _gated_services(rewards)
        controller = _controller(services, max_concurrent_rollout_groups=2)

        task = asyncio.create_task(controller.run_step(_SAMPLES))
        await _wait_until(lambda: len(services.rollout.entries) == 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
        # Both inflight groups were cancelled and awaited before propagation.
        assert set(services.rollout.cancels) == {"s1", "s2"}
        # No partial training from the cancelled step.
        assert [e for e in services.events if e[0] != "rollout"] == []
        # Rollout-phase cancellation does not latch: the retry commits.
        retry = asyncio.create_task(controller.run_step(_SAMPLES))
        await _wait_until(lambda: len(services.rollout.entries) == 4)
        for _, gate in services.rollout.entries[2:]:
            gate.set()
        result = await asyncio.wait_for(retry, timeout=10)
        return result, services

    result, services = asyncio.run(exercise())

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    train_events = [e for e in services.events if e[0] == "train_with_metrics"]
    assert len(train_events) == 1


def test_freeze_step_uses_the_same_bounded_concurrent_rollout():
    async def exercise():
        rewards = {"s1": (1.0, 0.0), "s2": (1.0, 0.0), "s3": (1.0, 0.0), "s4": (1.0, 0.0)}
        services = _gated_services(rewards)
        controller = _controller(services, num_prompts_per_step=4, max_concurrent_rollout_groups=4)

        task = asyncio.create_task(controller.freeze_step(_SAMPLES4, include_groups=True))
        await _wait_until(lambda: len(services.rollout.entries) == 4)
        for _, gate in reversed(services.rollout.entries):
            gate.set()
        result = await asyncio.wait_for(task, timeout=10)
        return result, services

    result, services = asyncio.run(exercise())

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 0  # frozen policy: version never moves
    assert result.optimizer_updated is False
    assert [group.group_id for group in result.rollout_groups] == [
        "diagnostic1-0",
        "diagnostic1-1",
        "diagnostic1-2",
        "diagnostic1-3",
    ]
    assert list(result.rewards) == [
        "diagnostic1-0",
        "diagnostic1-1",
        "diagnostic1-2",
        "diagnostic1-3",
    ]
    # The optimizer and the whole commit path stay untouched (probe only).
    assert [e for e in services.events if e[0] not in ("rollout", "probe")] == []


# ---------------------------------------------------------------------------
# Co-located train/infer phase switching (schedule=ScheduleMode.COLOCATED_SLEEP)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [None, True, False, "static_disjoint", "colocated_sleep", 0])
def test_schedule_rejects_non_schedule_mode_values(bad):
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    with pytest.raises(TypeError, match="ScheduleMode"):
        _controller(services, schedule=bad)


def test_schedule_defaults_to_static_disjoint_and_accepts_schedule_mode():
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    assert _controller(services)._schedule is ScheduleMode.STATIC_DISJOINT
    assert (
        _controller(services, schedule=ScheduleMode.COLOCATED_SLEEP)._schedule
        is ScheduleMode.COLOCATED_SLEEP
    )


def test_weight_swap_phases_pure_table_matches_both_schedules():
    assert weight_swap_phases(ScheduleMode.STATIC_DISJOINT) == ("train", "pause", "publish")
    assert weight_swap_phases(ScheduleMode.COLOCATED_SLEEP) == (
        "pause",
        "hibernate",
        "train",
        "release_train_memory",
        "wake_for_publish",
        "publish",
        "complete_wakeup",
    )
    # STATIC_DISJOINT never releases: the memory-release phase exists only
    # in the co-located table, between the optimizer step and the first wake.
    assert "release_train_memory" not in weight_swap_phases(ScheduleMode.STATIC_DISJOINT)
    release_index = weight_swap_phases(ScheduleMode.COLOCATED_SLEEP).index("release_train_memory")
    assert weight_swap_phases(ScheduleMode.COLOCATED_SLEEP)[release_index - 1] == "train"
    assert weight_swap_phases(ScheduleMode.COLOCATED_SLEEP)[release_index + 1] == "wake_for_publish"
    # The table is an immutable tuple per registered mode.
    for mode in (ScheduleMode.STATIC_DISJOINT, ScheduleMode.COLOCATED_SLEEP):
        phases = weight_swap_phases(mode)
        assert isinstance(phases, tuple)
        assert all(isinstance(phase, str) for phase in phases)
    # The pipelined schedule selects its controller by config type and never
    # runs a sync weight swap: no table is registered for it, so the lookup
    # stays a loud ValueError, never an implicit order.
    with pytest.raises(ValueError, match="no weight-swap phases"):
        weight_swap_phases(ScheduleMode.PIPELINED)


@pytest.mark.parametrize("bad", [None, True, "static_disjoint", "colocated_sleep", 0])
def test_weight_swap_phases_rejects_non_schedule_mode(bad):
    with pytest.raises(TypeError, match="ScheduleMode"):
        weight_swap_phases(bad)


def test_colocated_step_strict_order_version_progression_and_count_closure():
    services = _colocated_services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services, schedule=ScheduleMode.COLOCATED_SLEEP)

    first = _run(controller.run_step(_SAMPLES))
    second = _run(controller.run_step(_SAMPLES))

    for result, version in ((first, 1), (second, 2)):
        assert result.state is RunState.COMMITTED
        assert result.committed_version == version
        assert result.optimizer_updated is True
        assert result.error is None
        # Count closure: every rollout slot reached exactly one terminal bucket.
        assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
        assert result.accepted + result.excluded + result.pending == _GROUP_SIZE * _NUM_PROMPTS
        assert result.probe is not None
        assert result.probe.request_id == f"rl-probe-v{version}-1"
        assert result.probe.policy_version == version

    events = services.events
    rollout_events = [event for event in events if event[0] == "rollout"]
    assert len(rollout_events) == 2 * _NUM_PROMPTS
    group_ids = [event[2] for event in rollout_events]
    assert len(set(group_ids)) == len(group_ids)
    for event in rollout_events:
        assert event[3] == _GROUP_SIZE
    assert sorted(event[4] for event in rollout_events) == [0, 0, 1, 1]

    # Strict cross-service order per step: pause -> hibernate -> train ->
    # release_train_memory -> wake_for_publish -> publish -> complete_wakeup
    # -> verify -> probe -> save_checkpoint. Train rides between the sleep and
    # the trainer-side memory release, and the release strictly precedes any
    # generator wake: nothing generator-facing runs while the generator is
    # hibernated, and the released memory funds the wake.
    critical = [event for event in events if event[0] != "rollout"]
    ids_step1 = {e[2] for e in rollout_events if e[4] == 0}
    ids_step2 = {e[2] for e in rollout_events if e[4] == 1}
    assert critical[0] == ("pause", "wait", True)
    assert critical[1] == ("hibernate",)
    assert critical[2][0] == "train_with_metrics"
    assert set(critical[2][1]) == ids_step1
    assert critical[2][2] == 0  # expected_version is the committed version
    assert critical[3] == ("release_train_memory",)
    assert critical[4] == ("wake_for_publish",)
    assert critical[5] == ("publish", 1)
    assert critical[6] == ("complete_wakeup",)
    assert critical[7] == ("verify", 1, "receipt-v1")
    assert critical[8] == ("probe", 1)  # born-fresh probe after the full wake
    assert critical[9][0] == "save_checkpoint"
    assert critical[9][2] is True
    assert critical[9][1]["policy_version"] == 1
    assert critical[10] == ("pause", "wait", True)
    assert critical[11] == ("hibernate",)
    assert critical[12][0] == "train_with_metrics"
    assert set(critical[12][1]) == ids_step2
    assert critical[12][2] == 1
    assert critical[13] == ("release_train_memory",)
    assert critical[14] == ("wake_for_publish",)
    assert critical[15] == ("publish", 2)
    assert critical[16] == ("complete_wakeup",)
    assert critical[17] == ("verify", 2, "receipt-v2")
    assert critical[18] == ("probe", 2)
    assert critical[19][0] == "save_checkpoint"
    assert critical[19][1]["policy_version"] == 2
    assert len(critical) == 20
    assert len(events) == 2 * _NUM_PROMPTS + 20  # no hidden extra calls
    assert services.trainer.release_calls == 2  # exactly one release per optimizer step


def test_colocated_wakeup_splits_into_partial_and_full_wake_around_publish():
    """Phase closure: the partial wake (weights only) strictly precedes
    publish, the full wake strictly follows it and precedes the verified
    resume; while asleep or half-awake the generator is never asked for
    generation/logprob work."""
    services = _colocated_services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services, schedule=ScheduleMode.COLOCATED_SLEEP)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    critical = [e for e in services.events if e[0] != "rollout"]
    names = [e[0] for e in critical]
    assert names == [
        "pause",
        "hibernate",
        "train_with_metrics",
        "release_train_memory",
        "wake_for_publish",
        "publish",
        "complete_wakeup",
        "verify",
        "probe",
        "save_checkpoint",
    ]
    assert names.index("release_train_memory") < names.index("wake_for_publish")
    assert names.index("wake_for_publish") < names.index("publish")
    assert names.index("publish") < names.index("complete_wakeup")
    assert names.index("complete_wakeup") < names.index("verify")
    # Between hibernate and the partial wake only trainer-side work runs —
    # the optimizer step and its memory release; nothing generator-facing
    # happens while the generator is asleep.
    asleep_slice = names[names.index("hibernate") + 1 : names.index("wake_for_publish")]
    assert asleep_slice == ["train_with_metrics", "release_train_memory"]
    # Nothing at all between the partial wake and publish, or between publish
    # and the full wake: the two wakeup steps bracket the weight transfer.
    assert names[names.index("wake_for_publish") + 1 : names.index("publish")] == []
    assert names[names.index("publish") + 1 : names.index("complete_wakeup")] == []
    # Exactly one born-fresh probe, after the full wake.
    assert names.count("probe") == 1


def test_colocated_step_with_legacy_train_seam_keeps_metrics_none():
    services = _colocated_services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    # The legacy seam shape: no callable train_with_metrics at all.
    services.trainer.train_with_metrics = None
    controller = _controller(services, schedule=ScheduleMode.COLOCATED_SLEEP)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert services.trainer.legacy_train_calls == 1
    assert services.trainer.metrics_train_calls == 0
    assert result.training_metrics is None
    commit_events = [e[0] for e in services.events if e[0] != "rollout"]
    assert commit_events == [
        "pause",
        "hibernate",
        "train",
        "release_train_memory",
        "wake_for_publish",
        "publish",
        "complete_wakeup",
        "verify",
        "probe",
        "save_checkpoint",
    ]


def test_colocated_step_with_legacy_release_seam_skips_the_phase_silently():
    """A co-located trainer that predates the memory-release seam (no
    ``release_unused_memory`` at all) keeps working: the interpreter skips
    the phase instead of failing, and no release event is recorded."""
    services = _colocated_services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.release_unused_memory = None  # legacy seam shape
    controller = _controller(services, schedule=ScheduleMode.COLOCATED_SLEEP)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    assert services.trainer.release_calls == 0
    commit_events = [e[0] for e in services.events if e[0] != "rollout"]
    assert commit_events == [
        "pause",
        "hibernate",
        "train_with_metrics",
        "wake_for_publish",
        "publish",
        "complete_wakeup",
        "verify",
        "probe",
        "save_checkpoint",
    ]


def test_colocated_empty_step_sleeps_nothing_and_commits_no_optimizer_update():
    services = _colocated_services({"s1": (3.0, 3.0), "s2": (3.0, 3.0)})
    controller = _controller(services, schedule=ScheduleMode.COLOCATED_SLEEP)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 0
    assert result.optimizer_updated is False
    assert (result.accepted, result.excluded, result.pending) == (0, 4, 0)
    # A vacuous step touches nothing but the durable sidecar barrier.
    commit_events = [e for e in services.events if e[0] != "rollout"]
    assert len(commit_events) == 1
    assert commit_events[0][0] == "save_checkpoint"
    assert commit_events[0][2] is False
    assert commit_events[0][1]["policy_version"] == 0
    # No optimizer step ran, so the memory release never fires either.
    assert services.trainer.release_calls == 0


@pytest.mark.parametrize(
    ("slot", "critical_prefix"),
    [
        ("pause", 1),  # quiesce refused: the generator never sleeps
        ("hibernate", 2),  # sleep refused: training and the swap never run
        ("train", 3),
        ("release_train_memory", 4),  # memory release refused: the swap never runs
        ("wake_for_publish", 5),  # partial wake refused: publish never runs
        ("publish", 6),
        ("complete_wakeup", 7),  # full wake refused: verify/probe never run
        ("verify", 8),  # half-update: weights live but never verified/resumed
        ("probe", 9),  # generator died right after verification
    ],
)
def test_colocated_slot_failure_reaches_failed_terminal_state_without_fake_commit(
    slot, critical_prefix
):
    services = _colocated_services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    exc = RuntimeError(f"{slot} exploded")
    if slot == "train":
        services.trainer.fail_train = exc
    elif slot == "publish":
        services.trainer.fail_publish = exc
    elif slot == "release_train_memory":
        services.trainer.fail_release = exc
    else:
        setattr(services.generator, f"fail_{slot}", exc)
    controller = _controller(services, schedule=ScheduleMode.COLOCATED_SLEEP)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    # Never a fake commit: the run stays on the previously verified version,
    # even when publish already happened (half-update, asleep/half-awake
    # generator).
    assert result.committed_version == 0
    assert result.optimizer_updated is False
    assert result.error
    assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
    assert result.accepted + result.excluded + result.pending == _GROUP_SIZE * _NUM_PROMPTS

    critical = [e for e in services.events if e[0] != "rollout"]
    assert critical[0] == ("pause", "wait", True)
    assert len(critical) == critical_prefix
    assert critical[-1][0] == ("train_with_metrics" if slot == "train" else slot)
    if slot in ("pause", "hibernate", "train"):
        # Training never produced a manifest (colocated train runs after the
        # sleep): the FAILED result carries training_metrics=None.
        assert result.training_metrics is None
    else:
        assert result.training_metrics == {"loss": 1.5, "grad_norm": 0.5}
    if slot == "release_train_memory":
        # The optimizer really updated, but no weight moved and no wake of
        # any kind may run: the generator stays hibernated, publish never
        # happens (no receipt, so no ULP evidence), and the durable barrier
        # is never touched.
        assert result.weight_ulp_metrics is None
        assert ("wake_for_publish",) not in critical
        assert ("publish", 1) not in critical
        assert ("complete_wakeup",) not in critical
        assert ("verify", 1, "receipt-v1") not in critical
        assert ("probe", 1) not in critical
        assert [e for e in critical if e[0] == "save_checkpoint"] == []
    if slot == "wake_for_publish":  # no weight moved, no full-wake attempt
        assert ("publish", 1) not in critical
        assert ("complete_wakeup",) not in critical
    if slot == "publish":
        assert ("complete_wakeup",) not in critical
    if slot == "complete_wakeup":  # half-update: published, never verified
        assert ("publish", 1) in critical
        assert ("verify", 1, "receipt-v1") not in critical
        assert ("probe", 1) not in critical
    if slot == "verify":
        assert ("probe", 1) not in critical

    # The failure is terminal: no auto-resume/retry, and the refused next
    # step adds zero service calls.
    events_after_failure = list(services.events)
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))
    assert services.events == events_after_failure


def test_colocated_pause_failure_before_any_training_carries_no_manifest():
    """The quiesce is refused before the optimizer step even started: the
    FAILED result carries training_metrics=None and no ULP evidence, and the
    generator was never asked to sleep."""
    services = _colocated_services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.generator.fail_pause = RuntimeError("pause exploded")
    controller = _controller(services, schedule=ScheduleMode.COLOCATED_SLEEP)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.committed_version == 0
    assert result.training_metrics is None
    assert result.weight_ulp_metrics is None
    critical = [e for e in services.events if e[0] != "rollout"]
    assert critical == [("pause", "wait", True)]


def test_colocated_complete_wakeup_failure_keeps_publish_receipt_evidence():
    """The full wake is refused after a real publish: verify/probe may never
    run, but the publish really happened — the ULP evidence and the training
    manifest stay observable on the FAILED result."""
    services = _colocated_services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.publish_receipt = SimpleNamespace(ulp_metrics=dict(_WEIGHT_ULP_METRICS))
    services.generator.fail_complete_wakeup = RuntimeError("complete_wakeup exploded")
    controller = _controller(services, schedule=ScheduleMode.COLOCATED_SLEEP)

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.FAILED
    assert result.committed_version == 0
    assert result.weight_ulp_metrics == _WEIGHT_ULP_METRICS
    assert result.training_metrics == {"loss": 1.5, "grad_norm": 0.5}
    critical = [e for e in services.events if e[0] != "rollout"]
    names = [e[0] for e in critical]
    assert names[-2:] == ["publish", "complete_wakeup"]
    assert "verify" not in names
    assert "probe" not in names
    with pytest.raises(ControllerStateError):
        _run(controller.run_step(_SAMPLES))


@pytest.mark.parametrize(
    "slot",
    [
        "pause",
        "hibernate",
        "train",
        "release_train_memory",
        "wake_for_publish",
        "publish",
        "complete_wakeup",
        "verify",
        "probe",
    ],
)
def test_colocated_cancellation_mid_transaction_propagates_and_latches_failed(slot):
    """A CancelledError anywhere from ``pause`` onward must propagate, latch
    the controller FAILED, and leave every later step with zero service calls
    — including inside the sleep/wake slots and the trainer-side memory
    release: a cancelled hibernation, release or half-woken generator is
    never auto-resumed."""

    async def exercise():
        services = _colocated_services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
        service = (
            services.trainer
            if slot in ("train", "release_train_memory", "publish")
            else services.generator
        )
        # The trainer knobs are named after the method (``release_unused_memory``
        # -> ``block_release``), not after the phase-table slot name.
        knob = "release" if slot == "release_train_memory" else slot
        entered = asyncio.Event()
        setattr(service, f"block_{knob}", True)
        setattr(service, f"{knob}_entered", entered)
        controller = _controller(services, schedule=ScheduleMode.COLOCATED_SLEEP)

        task = asyncio.create_task(controller.run_step(_SAMPLES))
        await entered.wait()
        events_before = list(services.events)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
        # Nothing may run past the cancelled call.
        assert services.events == events_before

        with pytest.raises(ControllerStateError):
            await controller.run_step(_SAMPLES)  # latched: step refused ...
        assert services.events == events_before  # ... with zero service calls

    asyncio.run(exercise())


def test_static_disjoint_step_never_calls_sleep_methods_even_when_the_generator_exposes_them():
    """``ScheduleMode.STATIC_DISJOINT`` (the default) is strictly the legacy
    transaction: the sleep/wake seam is never touched, even by a generator
    service that implements it, and the trainer-side memory release is never
    called, even by a trainer service that exposes it."""
    services = _colocated_services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)  # default: ScheduleMode.STATIC_DISJOINT

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert result.committed_version == 1
    commit_events = [e[0] for e in services.events if e[0] != "rollout"]
    assert commit_events == [
        "train_with_metrics",
        "pause",
        "publish",
        "verify",
        "probe",
        "save_checkpoint",
    ]
    for sleep_event in ("hibernate", "wake_for_publish", "complete_wakeup"):
        assert sleep_event not in commit_events
    # The static schedule also never releases training memory, even though the
    # (co-located-shaped) trainer seam exposes the method.
    assert services.trainer.release_calls == 0
    assert ("release_train_memory",) not in services.events


# ---------------------------------------------------------------------------
# Barrier-serial hook (bounded age-one Task 1)
# ---------------------------------------------------------------------------


def test_barrier_serial_defaults_to_the_live_serial():
    """The sync path never pins a committing serial: the hook returns the
    live in-memory serial, so the saved sidecar keeps its legacy serial."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)
    assert controller._committing_batch_serial is None
    assert controller._barrier_step_serial() == 0

    result = _run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED
    assert controller._barrier_step_serial() == 1
    assert services.trainer.saved_states[-1]["step_serial"] == 1


def test_barrier_serial_ignores_a_lookahead_serial_increment():
    """A pinned committing serial — the pipeline's commit-in-flight state —
    wins over the live in-memory serial: a lookahead rollout increment can
    never leak into the committing batch's durable sidecar."""
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    controller = _controller(services)
    controller._committing_batch_serial = 1
    controller._step_serial = 2  # the lookahead prepare's increment

    _run(
        controller._save_barrier(
            version=1,
            data_cursor=2,
            totals={"accepted": 4, "excluded": 0, "pending": 0},
            optimizer_updated=True,
        )
    )

    (state,) = services.trainer.saved_states
    assert state["step_serial"] == 1
    assert state["policy_version"] == 1


def _length_group(sample_id, rewards, truncated):
    group = _group(sample_id, f"g-{sample_id}", rewards, 0)
    rollouts = list(group.rollouts)
    for index in truncated:
        turn, = rollouts[index].turns
        completion = dataclasses.replace(turn.completion, finish_reason="length")
        rollouts[index] = dataclasses.replace(
            rollouts[index], status=RolloutStatus.TRUNCATED_MAX_LENGTH,
            turns=(dataclasses.replace(turn, completion=completion),),
        )
    return dataclasses.replace(group, rollouts=tuple(rollouts))


@pytest.mark.parametrize(
    "cutoff",
    [RolloutStatus.TRUNCATED_PROMPT_TOO_LONG, RolloutStatus.TRUNCATED_MAX_TURNS, RolloutStatus.TRUNCATED_MAX_LENGTH],
)
def test_budget_cut_sibling_keeps_original_slots_and_valid_grpo_pair(cutoff):
    services = _services({})
    algorithm = GRPOConfig(
        group_size=3, num_prompts_per_step=1, clip_epsilon=0.2, kl_coef=0.0,
        normalize_advantage=True, advantage_epsilon=1e-6,
    )
    group = _mixed_group(
        "s1",
        "budget-cut-group",
        (
            (1.0, RolloutStatus.COMPLETED),
            (0.0, RolloutStatus.ERROR_PARSE),
            (0.25, cutoff),
        ),
        0,
    )
    result = _run(_controller(services, algorithm=algorithm).commit_saved_groups((group,)))

    assert result.state is RunState.COMMITTED
    assert (result.accepted, result.excluded, result.pending) == (2, 1, 0)
    assert services.trainer.received_groups[0][0].candidate_indices == (0, 1)
    assert services.trainer.received_groups[0][0].advantages == (1.0, -1.0, None)
    assert result.rollout_metrics["excluded_by_reason"]["budget_cutoff"] == 1
    assert result.rollout_metrics["eligible_rollouts"] == 2
    assert result.rollout_metrics["rewards"]["mean"] == 0.5


@pytest.mark.parametrize("flat", [1.0, 0.1])
def test_length_trajectory_leaves_flat_or_singleton_grpo_groups_vacuous(flat):
    services = _services({})
    algorithm = GRPOConfig(
        group_size=4, num_prompts_per_step=2, clip_epsilon=0.2, kl_coef=0.0,
        normalize_advantage=True, advantage_epsilon=1e-6,
    )
    groups = (
        _length_group("s1", (flat, flat, flat, 0.0), (3,)),
        _length_group("s2", (1.0, 2.0, 3.0, 4.0), (0, 2, 3)),
    )
    result = _run(_controller(services, algorithm=algorithm).commit_saved_groups(groups))

    assert result.state is RunState.COMMITTED
    assert (result.accepted, result.excluded, result.pending) == (0, 8, 0)
    assert not result.optimizer_updated and result.committed_version == 0
    assert not services.trainer.received_groups
    assert not any(event[0] == "publish" for event in services.events)
    assert result.rewards["g-s1"] == (flat, flat, flat, 0.0)
    assert result.rollout_metrics["signals"]["accepted_trajectories"] == result.accepted
    reasons = result.rollout_metrics["excluded_by_reason"]
    assert reasons["length"] == reasons["zero_variance"] == 4
    assert sum(reasons.values()) == result.excluded
    assert result.policy_age is None


def test_length_trajectory_excluded_before_global_ppo_batch_mean():
    services = _services({})
    algorithm = _ppo_algorithm(normalize_advantage=False)
    groups = (
        _length_group("s1", (100.0, 1.0), (0,)),
        _group("s2", "g-s2", (1.0, 4.0), 0),
    )
    result = _run(_controller(services, algorithm=algorithm).commit_saved_groups(groups))

    assert (result.accepted, result.excluded, result.pending) == (3, 1, 0)
    first, second = services.trainer.received_groups[0]
    assert first.rollouts == groups[0].rollouts
    assert first.advantages == (None, -1.0)
    assert second.advantages == (-1.0, 2.0)
    reasons = result.rollout_metrics["excluded_by_reason"]
    assert reasons["length"] == sum(reasons.values()) == 1
    assert reasons["zero_variance"] == 0
    assert result.policy_age is None  # replay did not execute the live sampling barrier


@pytest.mark.parametrize("algorithm_factory", [_ppo_algorithm, _gae_algorithm])
def test_length_trajectory_all_excluded_ppo_skips_training(algorithm_factory):
    services = _services({})
    groups = tuple(_length_group(s, (1.0, 0.0), (0, 1)) for s in ("s1", "s2"))
    controller = _controller(services, algorithm=algorithm_factory())
    result = _run(controller.commit_saved_groups(groups))

    assert result.state is RunState.COMMITTED
    assert (result.accepted, result.excluded, result.pending) == (0, 4, 0)
    assert not result.optimizer_updated and not services.trainer.received_groups


@pytest.mark.parametrize("bad_version", [0, 2, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_unexpected_trainer_version_cannot_be_published(bad_version, legacy):
    from unittest.mock import AsyncMock

    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    if legacy:
        services.trainer.train_with_metrics = None
        services.trainer.train = AsyncMock(return_value=bad_version)
    else:
        services.trainer.train_metrics_result = SimpleNamespace(policy_version=bad_version, metrics={})
    result = _run(_controller(services).run_step(_SAMPLES))
    assert result.state is RunState.FAILED
    assert result.committed_version == 0
    assert result.trained_version is result.published_version is result.checkpoint_saved is None
    assert "policy_version" in result.error
    assert not services.trainer.saved_states
    assert not any(event[0] in ("publish", "probe") for event in services.events)


@pytest.mark.parametrize("saved", [True, False, None])
def test_checkpoint_receipt_and_training_scalars(saved):
    from unittest.mock import AsyncMock, Mock

    from titaninfra.rl.metrics_export import RLMetricsExporter

    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    services.trainer.save_checkpoint = AsyncMock(return_value=saved)
    result = _run(_controller(services).run_step(_SAMPLES))
    assert result.checkpoint_saved is saved
    assert result.trained_version == result.committed_version == 1
    assert result.optimizer_updated
    events = []
    logger = Mock()
    exporter = RLMetricsExporter(
        sink=SimpleNamespace(emit=events.append), loggers=[logger], task="rl", run_id="trial", attempt=1
    )
    exporter.export_step(
        serial=7,
        result=dataclasses.replace(result, training_metrics={"loss": 0.25}, rollout_metrics=None),
    )
    assert events[0]["trainer/step"] == 1
    assert events[0]["rl/step_serial"] == 7
    assert events[0]["trained_version"] == 1
    assert "published_version" not in events[0]  # Legacy verifier returned no receipt.
    assert events[0].get("checkpoint_saved") is saved
    assert logger.log.call_args.args[0]["train/loss"] == 0.25
    assert logger.log.call_args.args[1] == 1
