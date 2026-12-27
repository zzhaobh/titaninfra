"""Contract tests for the pipelined MonarchRuntime (pipeline Task 3).

Executable specification for the on-policy pipeline integration of
:class:`titaninfra.rl.runtime.monarch.MonarchRuntime`: controller selection by
schedule config type, the prepare/commit/wait bridges, the run_step refusal
and the controller-first teardown. Sync behavior is pinned by
``tests/rl/test_runtime.py`` and must stay unchanged.

Pinned surface:

* Controller selection is by schedule config TYPE, never a truthy string:
  a :class:`~titaninfra.config.PipelinedConfig` recipe builds the real
  :class:`~titaninfra.rl.scheduling.pipelined.PipelinedController`; a
  :class:`~titaninfra.config.SyncConfig` recipe keeps the
  :class:`~titaninfra.rl.scheduling.controller.SyncController` (never a pipelined
  instance). The custom ``controller_factory`` test seam is preserved: it is
  called with the same positional services and ``initial_state`` keyword for
  both schedule kinds, and the physical schedule for pipelines.
* Bridges: ``prepare_step(samples)`` starts one prepare on the runtime's
  private loop and returns the ``concurrent.futures.Future`` (the facade
  overlaps it with the previous commit's durable wait and awaits it with
  ``.result()``); ``commit_prepared(batch)`` and ``wait_checkpoint(commit)``
  are blocking bridges returning the controller's ``PipelineCommit`` /
  ``StepResult`` verbatim. ``include_groups`` is bridged from
  ``config.train.logging.rl.record_rollouts`` exactly like ``run_step``.
* Refusals: a pipelined runtime rejects a direct ``run_step`` with
  :class:`~titaninfra.rl.scheduling.controller.ControllerStateError` before touching the
  loop; a sync runtime rejects all three pipeline bridges the same way (they
  are not SyncController operations). After ``close()`` every bridge raises
  ``RuntimeError`` exactly like ``run_step``.
* Teardown: ``close()`` awaits the controller's ``aclose`` (bounded by the
  remaining share of the one existing ``resources.shutdown_timeout_seconds``
  budget) BEFORE the rollout/environment/generator/trainer actor closes and
  the mesh stops; a failing controller close is isolated (logged, never
  raised) and never prevents the remaining teardown. Controllers without
  ``aclose`` (SyncController, legacy fakes) skip the phase unchanged.
* Age 1 (bounded lookahead): the runtime constructs the
  :class:`~titaninfra.rl.scheduling.pipelined.PipelinedController` with the schedule's
  ``max_policy_age`` and bridges ``commit_prepared(batch,
  lookahead_samples=...)`` verbatim onto the same controller — prepared batch
  and returned ``PipelineCommit`` keep their identity, the drained
  ``next_prepared`` commits directly at age 1, and lookahead samples are
  refused on a SyncConfig schedule and (by the controller, loudly) at age 0.
  A commit call without lookahead keeps the legacy no-keyword bridge shape.

Scope contract: fakes record calls and return canned values; nothing spawns a
real mesh, touches CUDA or starts vLLM. The real two-update/resume/death
acceptance runs on the GPU dev node outside this public snapshot.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading

import pytest

from tests.rl.test_pipelined_controller import _group
from tests.rl.test_runtime import (
    _RESUME_STATE_N3,
    _committed_result,
    _Endpoint,
    _FakeController,
    _FakeRolloutMeshActor,
    _make_config,
    _make_runtime,
    _make_seams,
    _with_budgets,
)
from titaninfra.config import (
    AsyncConfig,
    ColocatedGPUConfig,
    PipelinedConfig,
    RLDiagnosticsConfig,
    ScheduleMode,
    SyncConfig,
)
from titaninfra.rl.scheduling.controller import (
    ControllerStateError,
    RunState,
    StepResult,
    SyncController,
)
from titaninfra.rl.scheduling.pipelined import (
    PipelineCommit,
    PipelinedController,
    PreparedBatch,
)
from titaninfra.rl.types import (
    Sample,
    WeightVerification,
)

_GROUP_SIZE = 2
_NUM_PROMPTS = 2


@pytest.fixture(autouse=True)
def _fake_gpu_allocation(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def _pipelined_config(**overrides):
    config = _make_config(**overrides)
    return config.model_copy(update={"schedule": PipelinedConfig()})


def _age1_config(**overrides):
    """A bounded age-one recipe: the schedule admits one lookahead batch.

    Mirrors the real recipe path — the root ``RLConfig`` requires
    ``algorithm.off_policy_correction="ppo_clip"`` for age 1, so the fixture
    carries the same declaration when replacing the schedule.
    """
    config = _make_config(**overrides)
    return config.model_copy(
        update={
            "schedule": PipelinedConfig(max_policy_age=1, overlap="train"),
            "algorithm": config.algorithm.model_copy(
                update={"off_policy_correction": "ppo_clip"}
            ),
        }
    )


def _samples():
    return (
        Sample(sample_id="s1", messages=({"role": "user", "content": "1+1?"},), metadata={"answer": "2"}),
        Sample(sample_id="s2", messages=({"role": "user", "content": "2+2?"},), metadata={"answer": "4"}),
    )


def _drop_factory(seams):
    """Remove the default recording controller factory from the seam kwargs.

    ``_make_runtime`` merges ``seams.kwargs`` first, so the removal must
    mutate the bundle itself for the runtime's default selection to run.
    """
    seams.kwargs.pop("controller_factory")


class _RewardingRankRunGroupEndpoint:
    """One rollout rank whose groups carry real rewards (one rewarded sibling
    per group, so every group has variance and is admitted)."""

    def __init__(self, events, rank):
        self._events = events
        self.rank = rank
        self.calls: list = []

    async def call_one(self, sample, group_id, group_size, policy_version):
        self.calls.append((sample, group_id, group_size, policy_version))
        self._events.append(f"rollout_worker[{self.rank}].run_group")
        rewards = (1.0,) + (0.0,) * (group_size - 1)
        return _group(sample.sample_id, group_id, rewards, policy_version)

    async def call(self, *args, **kwargs):
        raise AssertionError("data-plane run_group must never fan out with .call()")


class _RewardingRankSlice:
    def __init__(self, events, rank):
        self.run_group = _RewardingRankRunGroupEndpoint(events, rank)


class _RewardingRolloutMeshActor(_FakeRolloutMeshActor):
    """Multi-rank rollout actor whose groups carry rewards."""

    def __init__(self, events, *, ranks: int):
        super().__init__(events, ranks=ranks)
        self.ranks = [_RewardingRankSlice(events, rank) for rank in range(ranks)]


# ---------------------------------------------------------------------------
# Controller selection by schedule config type
# ---------------------------------------------------------------------------


def test_pipelined_config_selects_the_real_pipelined_controller():
    config = _pipelined_config()
    seams = _make_seams(config)
    # No controller_factory override: the runtime's default selection runs.
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)
    assert isinstance(runtime._controller, PipelinedController)
    runtime.close()


def test_sync_config_keeps_the_sync_controller_and_never_a_pipelined_one():
    config = _make_config()
    seams = _make_seams(config)
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)
    assert isinstance(runtime._controller, SyncController)
    assert not isinstance(runtime._controller, PipelinedController)
    runtime.close()


@pytest.mark.parametrize("schedule", [SyncConfig(), PipelinedConfig()])
def test_partial_colocation_sleeps_every_replica_and_resumes_on_published_policy(schedule):
    config = _make_config(resources=ColocatedGPUConfig(gpus=3, trainer_gpus=2)).model_copy(update={"schedule": schedule})
    rollouts = _RewardingRolloutMeshActor([], ranks=1)
    seams = _make_seams(config, rollout_actor=rollouts, train_result=1)
    seams.trainer_actor.release_unused_memory = _Endpoint(
        seams.events, "trainer.release_unused_memory", returns={"released_reserved": 0}, num_actors=2
    )
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)
    try:
        if isinstance(schedule, SyncConfig):
            result = runtime.run_step(_samples())
        else:
            batch = runtime.prepare_step(_samples()).result(timeout=30)
            result = runtime.wait_checkpoint(runtime.commit_prepared(batch))
        assert result.state is RunState.COMMITTED and result.committed_version == 1
        for index, replica in enumerate(seams.generator_actors):
            name = f"generator_{index}"
            phases = [
                f"{name}.pause",
                f"{name}.hibernate",
                "trainer.train",
                "trainer.release_unused_memory",
                f"{name}.wake_for_publish",
                "trainer.publish_weights",
                f"{name}.complete_wakeup",
                f"{name}.verify_and_resume",
                f"{name}.probe",
            ]
            assert [event for event in seams.events if event in phases] == phases
            assert replica.probe.calls == [((1,), {})]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("logging", "custom", "expected"),
    [
        ({}, False, False),
        ({"diagnostics": {"resources": {"enabled": True}}}, False, True),
        ({"enabled": False, "diagnostics": {"resources": {"enabled": True}}}, False, False),
        ({"diagnostics": {"resources": {"enabled": True}}}, True, None),
    ],
)
def test_async_lag_monitor_follows_resources_and_preserves_custom_factories(monkeypatch, logging, custom, expected):
    from titaninfra.rl.runtime import monarch

    config = _make_config().model_copy(
        update={
            "schedule": AsyncConfig(),
            "algorithm": {"off_policy_correction": "ppo_clip"},
            "train": {"logging": logging},
        }
    )
    captured = {}

    def capture(*args, **kwargs):
        captured.update(kwargs)
        return _FakeController([], result=_committed_result(1))

    seams = _make_seams(config)
    if custom:
        seams.kwargs["controller_factory"] = capture
    else:
        _drop_factory(seams)
        monkeypatch.setattr(monarch, "AsyncController", capture)
    runtime = _make_runtime(config, seams)
    try:
        if custom:
            assert "monitor_event_loop_lag" not in captured
        else:
            assert captured["monitor_event_loop_lag"] is expected
    finally:
        runtime.close()


def test_disjoint_async_drains_lookahead_without_sleep_and_resumes_on_current_policy():
    config = _make_config().model_copy(
        update={"schedule": AsyncConfig(), "algorithm": {"off_policy_correction": "ppo_clip"}}
    )
    rollouts = _RewardingRolloutMeshActor([], ranks=1)
    seams = _make_seams(config, rollout_actor=rollouts, train_result=lambda groups, version: version + 1)
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)
    try:
        assert runtime.gpu_topology["max_policy_age"] == 1
        assert runtime.gpu_topology["physical_schedule"] == ScheduleMode.STATIC_DISJOINT.value
        assert runtime.submit_step(_samples()) == 1
        assert runtime.submit_step(_samples()) == 2
        first = runtime.commit_next()
        assert first.state is RunState.COMMITTED and first.policy_age == 0
        assert [call[3] for call in rollouts.ranks[0].run_group.calls] == [0, 0, 0, 0]
        second = runtime.commit_next()
        assert second.state is RunState.COMMITTED and second.policy_age == 1
        assert second.committed_version == 2 and runtime.in_flight_count == 0
        assert runtime.run_rollout_test(_samples()).state is RunState.COMMITTED
        assert [call[3] for call in rollouts.ranks[0].run_group.calls[-2:]] == [2, 2]
        assert not seams.generator_actor.hibernate.calls
        assert not seams.generator_actor.wake_for_publish.calls and not seams.generator_actor.complete_wakeup.calls
        phases = ["trainer.train", "generator.pause", "trainer.publish_weights", "generator.verify_and_resume"]
        assert [event for event in seams.events if event in phases] == phases * 2
    finally:
        runtime.close()


def test_parallel_generator_start_precedes_resume_replay():
    config = _pipelined_config(resources=ColocatedGPUConfig(gpus=2))
    evidence = WeightVerification(
        policy_version=3,
        previous_policy_version=0,
        weight_version="3",
        checksum_count=4,
        changed=2,
        unchanged=2,
        changed_keys=("weight.a", "weight.b"),
        added=(),
        removed=(),
    )
    seams = _make_seams(
        config,
        device_ids=("0", "1"),
        resume_state=_RESUME_STATE_N3,
        restore_result=evidence,
    )
    _drop_factory(seams)
    start = seams.generator_actors[0].start.call

    async def delayed_start():
        result = await start()
        await asyncio.sleep(0)
        seams.events.append("first.ready")
        return result

    seams.generator_actors[0].start.call = delayed_start
    runtime = _make_runtime(config, seams)
    try:
        assert runtime._controller._schedule is ScheduleMode.COLOCATED_SLEEP
        events = seams.events
        assert events.index("generator_0.start") < events.index("generator_1.start") < events.index("first.ready")
        for index in range(2):
            assert events.index("first.ready") < events.index(f"generator_{index}.pause")
            assert events.index(f"generator_{index}.pause") < events.index("trainer.publish_weights")
            assert events.index("trainer.publish_weights") < events.index(f"generator_{index}.restore")
    finally:
        runtime.close()


def test_generator_start_failure_cancels_peer_and_tears_down_all_meshes():
    config = _pipelined_config(resources=ColocatedGPUConfig(gpus=2))
    seams = _make_seams(config, device_ids=("0", "1"), resume_state=_RESUME_STATE_N3)
    first, second = seams.generator_actors
    first.start._error = RuntimeError("start failed")
    second.start._hang = True
    with pytest.raises(RuntimeError, match="start failed"):
        _make_runtime(config, seams)
    assert second.start.cancels == 1
    assert not seams.trainer_actor.publish_weights.calls
    for actor in (seams.rollout_actor, first, second, seams.trainer_actor):
        assert len(actor.close.calls) == 1
    for mesh in (seams.rollout_mesh, *seams.generator_meshes, seams.trainer_mesh):
        assert mesh.stop_calls == 1


def test_pipelined_controller_factory_receives_physical_schedule():
    config = _pipelined_config()
    captured: dict = {}
    controller = _FakeController([], result=_committed_result(1))

    def controller_factory(
        rollout_service,
        trainer_service,
        generator_service,
        algorithm,
        **kwargs,
    ):
        captured["kwargs"] = dict(kwargs)
        captured["services"] = (rollout_service, trainer_service, generator_service, algorithm)
        return controller

    seams = _make_seams(config)
    seams.kwargs["controller_factory"] = controller_factory
    runtime = _make_runtime(config, seams)
    assert captured["kwargs"]["schedule"] is ScheduleMode.STATIC_DISJOINT
    assert captured["kwargs"]["initial_state"] == {
        "policy_version": 0,
        "data_cursor": 0,
        "step_serial": 0,
        "totals": {"accepted": 0, "excluded": 0, "pending": 0},
    }
    assert len(captured["services"]) == 4
    runtime.close()


def test_pipelined_runtime_hands_the_resume_record_to_the_controller():
    config = _pipelined_config()
    seams = _make_seams(config, resume_state=_RESUME_STATE_N3)
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)
    assert isinstance(runtime._controller, PipelinedController)
    # The real controller restored the durable barrier: the next prepare is
    # born under version 3 with the persisted cursor/serial.
    assert runtime._controller._version == 3
    assert runtime._controller._data_cursor == 12
    assert runtime._controller._step_serial == 3
    runtime.close()


# ---------------------------------------------------------------------------
# Bridges: prepare / commit / wait over the real controller and fake services
# ---------------------------------------------------------------------------


def test_prepare_commit_wait_round_trip_through_the_runtime_bridges():
    config = _pipelined_config()
    rollout_actor = _RewardingRolloutMeshActor([], ranks=1)
    seams = _make_seams(config, rollout_actor=rollout_actor, train_result=1)
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)

    future = runtime.prepare_step(_samples())
    assert isinstance(future, concurrent.futures.Future)
    batch = future.result(timeout=30)
    assert isinstance(batch, PreparedBatch)
    assert batch.policy_version == 0
    assert batch.batch_serial == 1

    commit = runtime.commit_prepared(batch)
    assert isinstance(commit, PipelineCommit)
    assert commit.result.state is RunState.COMMITTED
    assert commit.result.committed_version == 1
    assert commit.result.optimizer_updated is True
    assert commit.save_started_ns is not None

    result = runtime.wait_checkpoint(commit)
    assert isinstance(result, StepResult)
    assert result is commit.result
    assert result.state is RunState.COMMITTED
    # The deferred save RPC reached the trainer exactly once with the
    # commit-time snapshot.
    assert len(seams.trainer_actor.save_checkpoint.calls) == 1
    (state,), call_kwargs = seams.trainer_actor.save_checkpoint.calls[0]
    assert state["step_serial"] == 1
    assert state["policy_version"] == 1
    assert call_kwargs == {"optimizer_updated": True}
    runtime.close()


def test_prepare_bridge_runs_on_the_runtime_loop_not_the_calling_thread():
    rollout_actor = _RewardingRolloutMeshActor([], ranks=1)
    config = _pipelined_config()
    seams = _make_seams(config, rollout_actor=rollout_actor, train_result=1)
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)
    main_thread = threading.get_ident()
    observed: list[int] = []

    original_run_group = rollout_actor.ranks[0].run_group.call_one

    async def recording_call_one(*args, **kwargs):
        observed.append(threading.get_ident())
        return await original_run_group(*args, **kwargs)

    rollout_actor.ranks[0].run_group.call_one = recording_call_one
    batch = runtime.prepare_step(_samples()).result(timeout=30)
    assert batch.batch_serial == 1
    assert observed and observed[0] != main_thread
    runtime.close()


def test_include_groups_is_bridged_from_diagnostics_into_prepare():
    config = _pipelined_config().model_copy(
        update={"train": {"logging": {"rl": RLDiagnosticsConfig(record_rollouts=True)}}}
    )
    rollout_actor = _RewardingRolloutMeshActor([], ranks=1)
    seams = _make_seams(config, rollout_actor=rollout_actor, train_result=1)
    captured: dict = {}

    class _RecordingController(PipelinedController):
        async def prepare_step(self, samples, *, include_groups=False):
            captured["include_groups"] = include_groups
            return await super().prepare_step(samples, include_groups=include_groups)

    def controller_factory(rollout, trainer, generator, algorithm, **kwargs):
        return _RecordingController(rollout, trainer, generator, algorithm, **kwargs)

    seams.kwargs["controller_factory"] = controller_factory
    runtime = _make_runtime(config, seams)
    batch = runtime.prepare_step(_samples()).result(timeout=30)
    assert captured["include_groups"] is True
    commit = runtime.commit_prepared(batch)
    assert commit.result.rollout_groups is not None
    runtime.wait_checkpoint(commit)
    runtime.close()


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_pipelined_runtime_rejects_a_direct_run_step():
    config = _pipelined_config()
    seams = _make_seams(config)
    runtime = _make_runtime(config, seams)
    with pytest.raises(ControllerStateError, match="prepare_step"):
        runtime.run_step(_samples())
    # The refusal happens before the loop: the controller never saw a step.
    assert seams.controller.run_step_calls == []
    runtime.close()


def test_sync_runtime_rejects_the_pipeline_bridges_loudly():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    with pytest.raises(ControllerStateError, match="pipelined"):
        runtime.prepare_step(_samples())
    with pytest.raises(ControllerStateError, match="pipelined"):
        runtime.commit_prepared(object())
    with pytest.raises(ControllerStateError, match="pipelined"):
        runtime.wait_checkpoint(object())
    # The sync bridge is untouched.
    assert runtime.run_step(_samples()) is not None
    runtime.close()


def test_pipeline_bridges_are_refused_after_close():
    config = _pipelined_config()
    seams = _make_seams(config)
    runtime = _make_runtime(config, seams)
    runtime.close()
    with pytest.raises(RuntimeError, match="closed"):
        runtime.prepare_step(_samples())
    with pytest.raises(RuntimeError, match="closed"):
        runtime.commit_prepared(object())
    with pytest.raises(RuntimeError, match="closed"):
        runtime.wait_checkpoint(object())
    with pytest.raises(RuntimeError, match="closed"):
        runtime.run_step(_samples())


# ---------------------------------------------------------------------------
# Teardown: controller aclose before actor/mesh teardown
# ---------------------------------------------------------------------------


class _ClosingPipelinedController(_FakeController):
    """Fake pipelined controller recording its bounded aclose."""

    def __init__(self, events, *, aclose_error=None, **kwargs):
        super().__init__(events, **kwargs)
        self._aclose_error = aclose_error
        self.aclose_calls: list[float] = []

    async def aclose(self, timeout_seconds):
        self.aclose_calls.append(timeout_seconds)
        self._events.append("controller.aclose")
        if self._aclose_error is not None:
            raise self._aclose_error


def test_close_awaits_the_controller_aclose_before_actor_teardown():
    config = _pipelined_config()
    seams = _make_seams(config)
    controller = _ClosingPipelinedController(seams.events)
    seams.kwargs["controller_factory"] = lambda *args, **kwargs: controller
    runtime = _make_runtime(config, seams)
    runtime.close()
    assert len(controller.aclose_calls) == 1
    budget = controller.aclose_calls[0]
    assert 0 < budget <= config.resources.shutdown_timeout_seconds
    order = [event for event in seams.events if isinstance(event, str)]
    assert order.index("controller.aclose") < order.index("rollout_worker.close")
    assert order.index("controller.aclose") < order.index("generator.close")
    assert order.index("controller.aclose") < order.index("trainer.close")
    # Idempotent: a second close never re-closes the controller.
    runtime.close()
    assert len(controller.aclose_calls) == 1


def test_close_isolates_a_failing_controller_aclose_and_still_tears_down():
    config = _pipelined_config()
    seams = _make_seams(config)
    controller = _ClosingPipelinedController(
        seams.events, aclose_error=RuntimeError("save drain wedged")
    )
    seams.kwargs["controller_factory"] = lambda *args, **kwargs: controller
    runtime = _make_runtime(config, seams)
    runtime.close()  # teardown errors are recorded/logged, never raised
    assert len(controller.aclose_calls) == 1
    for actor in (seams.rollout_actor, seams.generator_actor, seams.trainer_actor):
        assert len(actor.close.calls) == 1
    for mesh in (seams.rollout_mesh, seams.generator_mesh, seams.trainer_mesh):
        assert mesh.stop_calls == 1


def test_sync_close_never_calls_a_controller_aclose():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    runtime.close()
    # The sync fake controller has no aclose at all; the teardown order is the
    # legacy one (pinned exhaustively in tests/rl/test_runtime.py).
    assert not hasattr(seams.controller, "aclose")


def test_controller_aclose_shares_the_one_shutdown_budget():
    config = _with_budgets(_pipelined_config(), shutdown=0.5)
    seams = _make_seams(config)
    controller = _ClosingPipelinedController(seams.events)
    seams.kwargs["controller_factory"] = lambda *args, **kwargs: controller
    runtime = _make_runtime(config, seams)
    runtime.close()
    (budget,) = controller.aclose_calls
    assert 0 < budget <= 0.5


# ---------------------------------------------------------------------------
# Age-1 (bounded lookahead): max_policy_age wiring and the lookahead bridge
#
# The runtime constructs the PipelinedController with the schedule's
# ``max_policy_age`` (age 0 stays the default) and bridges
# ``commit_prepared(batch, lookahead_samples=...)`` verbatim onto the same
# controller object — the prepared batch and the returned PipelineCommit keep
# their identity, so ``wait_checkpoint`` binds durability to the exact commit
# the controller issued. Lookahead samples are refused on a SyncConfig (the
# pipeline bridges do not exist there) and on an age-0 schedule (the
# controller rejects them loudly before the transaction). No second
# scheduler, no new public runtime mode.
# ---------------------------------------------------------------------------


def test_age1_config_constructs_the_controller_with_max_policy_age_one():
    config = _age1_config()
    seams = _make_seams(config)
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)
    assert isinstance(runtime._controller, PipelinedController)
    assert runtime._controller._max_policy_age == 1
    runtime.close()


def test_age0_pipelined_config_keeps_max_policy_age_zero():
    config = _pipelined_config()
    seams = _make_seams(config)
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)
    assert runtime._controller._max_policy_age == 0
    runtime.close()


def test_custom_controller_factory_receives_the_schedule_max_policy_age():
    def capture_factory(captured, controller):
        def controller_factory(
            rollout_service,
            trainer_service,
            generator_service,
            algorithm,
            **kwargs,
        ):
            captured["kwargs"] = dict(kwargs)
            return controller

        return controller_factory

    for config, expected_age in ((_pipelined_config(), 0), (_age1_config(), 1)):
        captured: dict = {}
        controller = _FakeController([], result=_committed_result(1))
        seams = _make_seams(config)
        seams.kwargs["controller_factory"] = capture_factory(captured, controller)
        runtime = _make_runtime(config, seams)
        assert captured["kwargs"]["schedule"] is ScheduleMode.STATIC_DISJOINT
        assert captured["kwargs"]["max_policy_age"] == expected_age
        runtime.close()


def test_sync_config_never_forwards_max_policy_age_to_the_factory():
    config = _make_config()
    captured: dict = {}

    def controller_factory(
        rollout_service,
        trainer_service,
        generator_service,
        algorithm,
        **kwargs,
    ):
        captured["kwargs"] = dict(kwargs)
        return _FakeController([], result=_committed_result(1))

    seams = _make_seams(config)
    seams.kwargs["controller_factory"] = controller_factory
    runtime = _make_runtime(config, seams)
    assert "max_policy_age" not in captured["kwargs"]
    runtime.close()


def test_commit_prepared_forwards_lookahead_samples_through_the_bridge():
    """One age-1 round trip: the lookahead rides the current commit, the
    drained ``next_prepared`` commits next at age 1, and every object keeps
    its identity across the bridge."""
    config = _age1_config()
    rollout_actor = _RewardingRolloutMeshActor([], ranks=1)
    # The fake trainer commits one new version per optimizer update.
    trained_versions = iter((1, 2))
    seams = _make_seams(
        config,
        rollout_actor=rollout_actor,
        train_result=lambda *args: next(trained_versions),
    )
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)

    batch = runtime.prepare_step(_samples()).result(timeout=30)
    lookahead_samples = (
        Sample(sample_id="s3", messages=({"role": "user", "content": "3+3?"},), metadata={"answer": "6"}),
        Sample(sample_id="s4", messages=({"role": "user", "content": "4+4?"},), metadata={"answer": "8"}),
    )
    commit = runtime.commit_prepared(batch, lookahead_samples=lookahead_samples)
    assert isinstance(commit, PipelineCommit)
    assert commit.result.state is RunState.COMMITTED
    assert commit.result.policy_age == 0
    # The lookahead was rolled out under the pre-publish version and rides
    # the commit as the next prepared batch — same samples, controller-issued.
    assert commit.next_error is None
    assert isinstance(commit.next_prepared, PreparedBatch)
    assert commit.next_prepared.samples == lookahead_samples
    assert commit.next_prepared.policy_version == 0
    assert commit.next_prepared.batch_serial == 2

    result = runtime.wait_checkpoint(commit)
    assert result is commit.result

    # The drained lookahead commits directly — no second prepare — and is
    # consumed one version later (age 1).
    commit2 = runtime.commit_prepared(commit.next_prepared)
    assert commit2.result.state is RunState.COMMITTED
    assert commit2.result.policy_age == 1
    assert commit2.next_prepared is None
    result2 = runtime.wait_checkpoint(commit2)
    assert result2 is commit2.result
    assert result2.committed_version == 2
    runtime.close()


def test_commit_prepared_without_lookahead_keeps_the_legacy_bridge_shape():
    """A controller fake whose ``commit_prepared`` has no lookahead parameter
    keeps working: the bridge forwards no keyword when none was given."""

    class _LegacyCommitController:
        def __init__(self):
            self.commit_calls: list = []

        async def commit_prepared(self, batch):
            self.commit_calls.append(batch)
            return "legacy-commit"

    config = _pipelined_config()
    seams = _make_seams(config)
    controller = _LegacyCommitController()
    seams.kwargs["controller_factory"] = lambda *args, **kwargs: controller
    runtime = _make_runtime(config, seams)
    marker = object()
    assert runtime.commit_prepared(marker) == "legacy-commit"
    assert controller.commit_calls == [marker]
    runtime.close()


def test_commit_prepared_lookahead_is_refused_on_a_sync_schedule():
    config = _make_config()
    seams = _make_seams(config, controller_result=_committed_result(1))
    runtime = _make_runtime(config, seams)
    with pytest.raises(ControllerStateError, match="pipelined"):
        runtime.commit_prepared(object(), lookahead_samples=_samples())
    runtime.close()


def test_commit_prepared_lookahead_is_refused_at_age_zero_and_the_batch_survives():
    """The age-0 controller rejects lookahead samples loudly before the
    transaction; the bridge propagates the refusal and the prepared batch
    stays committable (P3a behavior unchanged)."""
    config = _pipelined_config()
    rollout_actor = _RewardingRolloutMeshActor([], ranks=1)
    seams = _make_seams(config, rollout_actor=rollout_actor, train_result=1)
    _drop_factory(seams)
    runtime = _make_runtime(config, seams)

    batch = runtime.prepare_step(_samples()).result(timeout=30)
    with pytest.raises(ValueError, match="max_policy_age=1"):
        runtime.commit_prepared(batch, lookahead_samples=_samples())
    # No latch, no consumed batch: the same prepared batch commits at age 0.
    commit = runtime.commit_prepared(batch)
    assert commit.result.state is RunState.COMMITTED
    assert commit.result.policy_age == 0
    assert commit.next_prepared is None
    assert runtime.wait_checkpoint(commit) is commit.result
    runtime.close()
