"""Opt-in dispatch must preserve a fixed draw and the single publication barrier."""

import asyncio

import pytest
from pydantic import ValidationError

from tests.rl.public_config_fixtures import _algorithm, _environment, _make_config, _message_environment
from tests.rl.test_pipelined_controller import _SAMPLES, _ZERO_VARIANCE_REWARDS, _services
from titaninfra.config import (
    AsyncConfig,
    ClusterConfig,
    ColocatedGPUConfig,
    PipelinedConfig,
    RLConfig,
    StreamTrainingConfig,
    SyncConfig,
    preflight,
)
from titaninfra.rl.scheduling.controller import RunState, SyncController


def test_stream_settings_keep_legacy_manifest_and_roundtrip():
    assert "stream_training" not in _make_config().model_dump()
    assert "group_mode" not in AsyncConfig().model_dump()
    assert "windowed_fifo_batches" not in AsyncConfig().model_dump()
    assert "max_lookahead_groups" not in AsyncConfig(group_mode=True, stale_policy="drop").model_dump()
    config = _make_config(
        stream_training=StreamTrainingConfig(),
        schedule=AsyncConfig(group_mode=True, stale_policy="drop"),
        algorithm=_algorithm(off_policy_correction="ppo_clip"),
        environment=_environment(dataset_mode="stream"),
    )
    restored = RLConfig.model_validate_json(config.model_dump_json())
    assert restored.schedule.group_mode
    assert restored.schedule.windowed_fifo_batches == 1
    assert restored.stream_training.groups_per_batch == 1


@pytest.mark.parametrize("extra", [0, 1, 2])
def test_group_launch_budget_is_independent_of_capacity_and_selection(extra):
    config = _make_config(
        schedule=AsyncConfig(group_mode=True, stale_policy="drop", max_lookahead_groups=extra),
        algorithm=_algorithm(off_policy_correction="ppo_clip"),
    )
    restored = RLConfig.model_validate_json(config.model_dump_json())
    assert restored.schedule.max_lookahead_groups == extra
    plan = preflight(rl=restored, cluster=ClusterConfig(gpus_per_node=3))
    plan.require_valid()
    assert "capacity=4 selection_span=2" in plan.summary()
    assert f"launch_limit={2 + extra}" in plan.summary()
    with pytest.raises(ValidationError, match="max_lookahead_groups"):
        config.model_copy(update={"schedule": {"max_lookahead_groups": 3}})


@pytest.mark.parametrize("value", [False, -1, 1.0, "1"])
def test_group_launch_budget_requires_strict_nonnegative_group_count(value):
    with pytest.raises(ValidationError, match="max_lookahead_groups"):
        AsyncConfig(group_mode=True, stale_policy="drop", max_lookahead_groups=value)


def test_group_launch_budget_rejects_legacy_batch_mode():
    with pytest.raises(ValidationError, match="requires group_mode"):
        AsyncConfig(max_lookahead_groups=0)


@pytest.mark.parametrize("value", [False, 0, -1, 1.0])
def test_stream_bounds(value):
    with pytest.raises(ValidationError):
        StreamTrainingConfig(groups_per_batch=value)
    with pytest.raises(ValidationError):
        AsyncConfig(group_mode=True, stale_policy="drop", windowed_fifo_batches=value)


@pytest.mark.parametrize("kwargs", [
    {"schedule": AsyncConfig()},
    {"schedule": PipelinedConfig()},
    {"resources": ColocatedGPUConfig(gpus=2)},
    {"algorithm": _algorithm(loss_reduction="sequence_mean")},
])
def test_unsupported_stream_requests_fail_at_construction(kwargs):
    with pytest.raises(ValidationError, match="stream_training"):
        _make_config(stream_training=StreamTrainingConfig(), **kwargs)


def test_async_group_requires_explicit_age_one_objective():
    with pytest.raises(ValidationError, match="ppo_clip"):
        _make_config(
            schedule=AsyncConfig(group_mode=True, stale_policy="drop"),
            environment=_environment(dataset_mode="stream"),
        )


@pytest.mark.parametrize(
    "schedule, dispatch",
    [
        (SyncConfig(), "early"),
        (AsyncConfig(group_mode=True, stale_policy="drop", max_policy_age=0), None),
        (AsyncConfig(group_mode=True, stale_policy="drop", max_policy_age=0), "early"),
    ],
)
def test_plain_message_environment_supports_multiturn_group_stream(schedule, dispatch):
    config = _make_config(
        schedule=schedule,
        environment=_message_environment(max_turns=2, dataset_mode="stream"),
        stream_training=None if dispatch is None else StreamTrainingConfig(dispatch=dispatch),
    )
    assert config.environment.max_turns == 2


@pytest.mark.parametrize("batch_size, expected", [(1, [["s1"], ["s2"]]), (2, [["s1", "s2"]])])
def test_replay_one_trainer_transaction_per_fixed_draw(batch_size, expected):
    services = _services()
    calls = []

    async def train_stream(batches, expected_version):
        calls.append((expected_version, [[g.sample_id for g in batch] for batch in batches]))
        return await services.trainer.train_with_metrics(
            [group for batch in batches for group in batch], expected_version
        )

    services.trainer.train_stream_with_metrics = train_stream
    controller = SyncController(
        services.rollout, services.trainer, services.generator, _algorithm(),
        stream_training=StreamTrainingConfig(groups_per_batch=batch_size),
        max_concurrent_rollout_groups=2,
    )
    result = asyncio.run(controller.run_step(_SAMPLES))
    assert result.state is RunState.COMMITTED and result.committed_version == 1
    assert calls == [(0, expected)]
    assert len(services.trainer.saved_states) == 1
    assert services.trainer.saved_states[0]["data_cursor"] == 2
    assert all(g.advantages is not None for g in services.trainer.received_groups[0])


def test_empty_stream_does_not_open_optimizer_or_consume_replacements():
    services = _services(_ZERO_VARIANCE_REWARDS)
    controller = SyncController(
        services.rollout, services.trainer, services.generator, _algorithm(),
        stream_training=StreamTrainingConfig(),
    )
    result = asyncio.run(controller.run_step(_SAMPLES))
    assert result.state is RunState.COMMITTED and not result.optimizer_updated
    assert services.trainer.received_groups == []
    assert services.trainer.saved_states[0]["data_cursor"] == 2


@pytest.mark.parametrize("tail", ["valid", "empty", "error", "cancel"])
def test_early_backward_can_overlap_a_pending_reward_but_only_step_after_draw(tail):
    async def scenario():
        services = _services({"s1": (1.0, 0.0), "s2": (0.0, float(tail == "valid"))})
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []
        original = services.rollout.run_group

        async def delayed(sample, *args):
            if sample.sample_id == "s2":
                await release.wait()
                if tail == "error":
                    raise RuntimeError("reward failed")
            return await original(sample, *args)

        async def begin(version):
            calls.append(("begin", version))

        async def accumulate(groups, version):
            calls.append((tuple(group.sample_id for group in groups), version))
            started.set()

        async def finalize(version):
            calls.append(("step", version))
            from types import SimpleNamespace

            return SimpleNamespace(policy_version=version + 1, metrics={"loss": 1.0})

        async def abort(version):
            calls.append(("abort", version))

        services.rollout.run_group = delayed
        services.trainer.begin_stream = begin
        services.trainer.accumulate_stream = accumulate
        services.trainer.finalize_stream = finalize
        services.trainer.abort_stream = abort
        controller = SyncController(
            services.rollout, services.trainer, services.generator, _algorithm(),
            stream_training=StreamTrainingConfig(dispatch="early"),
            max_concurrent_rollout_groups=2,
        )
        task = asyncio.create_task(controller.run_step(_SAMPLES))
        await asyncio.wait_for(started.wait(), 3)
        assert calls == [("begin", 0), (("s1",), 0)]
        assert not task.done() and not services.trainer.saved_states
        if tail == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            release.set()
            result = await task
            assert result.state is (RunState.FAILED if tail == "error" else RunState.COMMITTED)
        if tail in ("cancel", "error"):
            assert calls[2:] == [("abort", 0)]
            assert not services.trainer.saved_states
            assert not any(e[0] == "publish" for e in services.events)
        else:
            assert calls[2:] == ([(("s2",), 0)] if tail == "valid" else []) + [("step", 0)]
            assert services.trainer.saved_states[0]["data_cursor"] == 2
            assert services.events.count(("publish", 1)) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("window", [None, 3])
def test_early_dispatch_runs_multiple_ordered_batches_before_final_remainder(window):
    async def scenario():
        from dataclasses import replace
        from types import SimpleNamespace

        samples = tuple(replace(_SAMPLES[0], sample_id=f"math-{index}") for index in range(5))
        services = _services({sample.sample_id: (1.0, 0.0) for sample in samples})
        released = [asyncio.Event() for _ in samples]
        finished = [asyncio.Event() for _ in range(3)]
        rollout = services.rollout.run_group
        calls = []
        active = False

        async def delayed(sample, *args):
            await released[int(sample.sample_id.rsplit("-", 1)[1])].wait()
            return await rollout(sample, *args)

        async def begin(version):
            assert version == 0

        async def accumulate(groups, version):
            nonlocal active
            assert not active and version == 0
            active = True
            index = len(calls)
            calls.append(tuple(group.sample_id for group in groups))
            await asyncio.sleep(0)
            active = False
            finished[index].set()

        async def finalize(version):
            assert version == 0 and all(event.is_set() for event in finished)
            calls.append(("finalize",))
            return SimpleNamespace(policy_version=1, metrics={"loss": 1.0})

        async def abort(version):
            raise AssertionError(f"successful dispatch aborted at {version}")

        services.rollout.run_group = delayed
        services.trainer.begin_stream = begin
        services.trainer.accumulate_stream = accumulate
        services.trainer.finalize_stream = finalize
        services.trainer.abort_stream = abort
        controller = SyncController(
            services.rollout, services.trainer, services.generator,
            _algorithm(num_prompts_per_step=len(samples)),
            stream_training=StreamTrainingConfig(dispatch="early", groups_per_batch=2, ready_window=window),
            max_concurrent_rollout_groups=len(samples),
        )
        task = asyncio.create_task(controller.run_step(samples))
        for index in (1, 2, 3):
            released[index].set()
        if window is not None:
            await asyncio.wait_for(finished[0].wait(), 3)
            assert calls == [("math-1", "math-2")]
            assert not task.done()
        released[0].set()
        await asyncio.wait_for(finished[1].wait(), 3)
        expected = [(0, 1), (2, 3)] if window is None else [(1, 2), (0, 3)]
        assert calls == [tuple(f"math-{i}" for i in pair) for pair in expected]
        assert not services.trainer.saved_states

        released[4].set()
        result = await task
        assert result.optimizer_updated
        assert calls[2:] == [("math-4",), ("finalize",)]
        assert result.training_metrics["stream/early_group_ids"] == [
            [f"g1-{index}" for index in pair] for pair in [*expected, (4,)]
        ]
        intervals = result.training_metrics["stream/early_backward_intervals"]
        assert len(intervals) == 3
        assert intervals[0][1] < intervals[1][0] < intervals[1][1] <= intervals[2][0]
        durations = [end - start for start, end in intervals]
        assert result.phase_seconds["early_backward"] == pytest.approx(sum(durations))
        assert result.phase_seconds["early_overlap"] == pytest.approx(sum(durations[:2]))
        assert services.events.count(("publish", 1)) == 1

    asyncio.run(scenario())


def test_early_dispatch_waits_for_complete_multiturn_group_but_not_delayed_sibling_group():
    from dataclasses import replace
    from types import SimpleNamespace

    from tests.rl.test_trainer_service import _multi_turn_trainable_group
    from titaninfra.rl.scheduling.early_dispatch import EarlyDispatch

    def complete_group(group_id, rewards, version):
        group = _multi_turn_trainable_group(group_id, rewards=rewards, policy_version=version)
        rollouts = list(group.rollouts)
        # Keep the original sibling slots while excluding the length-finished trajectory.
        excluded = rollouts[1]
        excluded_turns = list(excluded.turns)
        excluded_turns[-1] = replace(
            excluded_turns[-1],
            completion=replace(excluded_turns[-1].completion, finish_reason="length"),
        )
        rollouts[1] = replace(excluded, turns=tuple(excluded_turns))
        return replace(
            group,
            rollouts=tuple(rollouts),
            advantages=(0.5, None, -0.5),
        )

    first = complete_group("g-first", (1.0, 0.0, -1.0), 7)
    delayed = complete_group("g-delayed", (0.8, -0.2, -0.6), 7)
    assert first.candidate_indices == (0, 2)
    assert tuple(rollout.policy_version for rollout in first.rollouts) == (7, 7, 7)
    assert tuple(rollout.reward.reward for rollout in first.rollouts) == (1.0, 0.0, -1.0)
    assert all(len(rollout.turns) == 2 for rollout in first.rollouts)
    assert first.rollouts[1].turns[-1].completion.finish_reason == "length"

    config = _make_config(
        environment=_message_environment(max_turns=2),
        stream_training=StreamTrainingConfig(dispatch="early", groups_per_batch=1),
    )
    assert config.environment.max_turns == 2

    backward_started = asyncio.Event()
    delayed_tool_finished = asyncio.Event()
    calls = []
    global_loss_tokens = 0

    class Trainer:
        async def begin_stream(self, version):
            nonlocal global_loss_tokens
            global_loss_tokens = 0
            calls.append(("begin", version))

        async def accumulate_stream(self, groups, version):
            nonlocal global_loss_tokens
            assert len(groups) == 1
            group = groups[0]
            # Each complete prompt group arrives with all sibling turns, scores,
            # policy labels and the aligned candidate/advantage slots.
            source = {"g-first": first, "g-delayed": delayed}[group.group_id]
            assert group.rollouts is source.rollouts
            assert group.candidate_indices == (0, 2)
            assert group.advantages == (0.5, None, -0.5)
            assert all(rollout.policy_version == 7 for rollout in group.rollouts)
            assert all(rollout.reward is not None for rollout in group.rollouts)
            assert all(len(rollout.turns) == 2 for rollout in group.rollouts)
            global_loss_tokens += sum(
                len(turn.completion.token_ids)
                for index in group.candidate_indices
                for turn in group.rollouts[index].turns
            )
            calls.append(("backward", group.group_id, version))
            backward_started.set()

        async def finalize_stream(self, version):
            assert delayed_tool_finished.is_set()
            assert global_loss_tokens == 16
            calls.append(("finalize", version))
            # The single optimizer step uses every dispatch's global token total.
            return SimpleNamespace(
                policy_version=version + 1,
                metrics={"stream/num_dispatches": 2, "batch/num_loss_tokens": global_loss_tokens},
            )

        async def abort_stream(self, version):
            calls.append(("abort", version))

    dispatch = EarlyDispatch(Trainer(), version=7, groups_per_batch=1)

    async def scenario():
        dispatch.offer((first,))
        async def delayed_tool_call():
            await asyncio.sleep(0.03)
            return "tool result"

        delayed_tool = asyncio.create_task(delayed_tool_call())
        await asyncio.wait_for(backward_started.wait(), 1)
        assert not delayed_tool.done()
        assert calls == [("begin", 7), ("backward", "g-first", 7)]
        assert await delayed_tool == "tool result"
        delayed_tool_finished.set()
        result = await dispatch.finish((first, delayed), version=7)
        assert result.policy_version == 8
        assert result.metrics["batch/num_loss_tokens"] == 16
        assert calls == [
            ("begin", 7),
            ("backward", "g-first", 7),
            ("backward", "g-delayed", 7),
            ("finalize", 7),
        ]
        assert dispatch.batch_ids == [["g-first"], ["g-delayed"]]

    asyncio.run(scenario())


def test_early_dispatch_never_trains_a_group_while_one_tool_sibling_is_unsettled():
    """A completed sibling cannot leak a partial prompt group into backward."""
    from types import SimpleNamespace

    from tests.rl.test_pipelined_controller import _SAMPLES, Sample, _services
    from titaninfra.rl.scheduling.controller import RunState, SyncController

    samples = (
        *_SAMPLES,
        Sample(sample_id="s3", messages=({"role": "user", "content": "3+3?"},), metadata={"answer": "6"}),
    )
    services = _services({sample.sample_id: (1.0, 0.0) for sample in samples})
    original_run_group = services.rollout.run_group
    sibling_finished = asyncio.Event()
    slow_tool_released = asyncio.Event()
    backward_groups = []

    async def run_group(sample, group_id, group_size, version):
        if sample.sample_id == "s2":
            # One sibling has finished its model call and is waiting for a
            # tool response. The group API must not return until all siblings
            # have completed scoring and behavior-version checks.
            sibling_finished.set()
            await slow_tool_released.wait()
        return await original_run_group(sample, group_id, group_size, version)

    async def begin_stream(version):
        assert version == 0

    async def accumulate_stream(groups, version):
        assert version == 0
        for group in groups:
            assert len(group.rollouts) == 2
            assert all(rollout.policy_version == 0 for rollout in group.rollouts)
            assert all(rollout.reward is not None for rollout in group.rollouts)
            assert group.advantages is not None and all(value is not None for value in group.advantages)
            backward_groups.append(group.sample_id)

    async def finalize_stream(version):
        assert version == 0
        assert "s2" in backward_groups
        return SimpleNamespace(policy_version=1, metrics={"loss": 1.0})

    async def abort_stream(version):
        raise AssertionError(f"unexpected stream abort at version {version}")

    services.rollout.run_group = run_group
    services.trainer.begin_stream = begin_stream
    services.trainer.accumulate_stream = accumulate_stream
    services.trainer.finalize_stream = finalize_stream
    services.trainer.abort_stream = abort_stream
    controller = SyncController(
        services.rollout,
        services.trainer,
        services.generator,
        _algorithm(num_prompts_per_step=3),
        stream_training=StreamTrainingConfig(dispatch="early", groups_per_batch=1, ready_window=2),
        max_concurrent_rollout_groups=3,
    )

    async def scenario():
        task = asyncio.create_task(controller.run_step(samples))
        await asyncio.wait_for(sibling_finished.wait(), 2)
        await asyncio.sleep(0)
        # Other prompt groups may overlap with the slow tool sibling, but no
        # batch may contain its partially resolved sibling set.
        assert not task.done()
        assert "s2" not in backward_groups
        slow_tool_released.set()
        result = await asyncio.wait_for(task, 2)
        assert result.state is RunState.COMMITTED
        # ready_window=2 lets the complete later group pass the slow one.
        assert backward_groups == ["s1", "s3", "s2"]

    asyncio.run(scenario())
