import asyncio

import pytest

from tests.rl.test_pipelined_controller import _SAMPLES, _ZERO_VARIANCE_REWARDS, _run, _services
from titaninfra.config import AsyncConfig, GRPOConfig, StreamTrainingConfig
from titaninfra.rl.scheduling.async_controller import AsyncController
from titaninfra.rl.scheduling.controller import ControllerStateError, RunState
from titaninfra.rl.scheduling.group_buffer import GroupBuffer, GroupIdentity, close_cursor


def _identity(position: int) -> GroupIdentity:
    return GroupIdentity("attempt", position, f"sample-{position}", 0, f"g1-{position}")


def test_windowed_fifo_anchors_at_oldest_pending_position():
    buffer = GroupBuffer[str](capacity=6, selection_span=3)
    for position in range(6):
        slot = buffer.acquire(_identity(position))
        if position != 2:
            slot.settled = f"scored-{position}"
    for position in (0, 1, 3, 4):
        slot, bypass = buffer.select()
        assert slot.identity.position == position
        assert bypass == (position > 2)
        buffer.release(position)
    assert buffer.select() is None
    assert buffer.available == 4


def test_cursor_closes_gaps_exactly_once():
    cursor, consumed = close_cursor(0, {}, (_identity(1), _identity(2)))
    assert (cursor, consumed) == (0, {1: "sample-1", 2: "sample-2"})
    assert close_cursor(cursor, consumed, (_identity(0),)) == (3, {})
    with pytest.raises(ValueError, match="duplicate"):
        close_cursor(cursor, consumed, (_identity(1),))


def _controller(services, *, initial_state=None, max_policy_age=1, lookahead=None, prefetch=0, stream_training=None):
    return AsyncController(
        services.rollout, services.trainer, services.generator,
        GRPOConfig(
            group_size=2, num_prompts_per_step=2, kl_coef=0, off_policy_correction="ppo_clip",
            clip_epsilon=0.2, normalize_advantage=True, advantage_epsilon=1e-6,
        ),
        initial_state=initial_state,
        config=AsyncConfig(
            group_mode=True, stale_policy="drop", max_policy_age=max_policy_age, max_lookahead_groups=lookahead,
            checkpoint_prefetch_groups=prefetch,
        ),
        max_concurrent_rollout_groups=4,
        stream_training=stream_training,
    )


def test_serial_dispatch_waits_for_fifo_selection_and_publishes_once():
    async def scenario():
        services = _services({"s1": (0.0, 0.0), "s2": (1.0, 0.0)})
        controller = _controller(services, stream_training=StreamTrainingConfig(dispatch="serial"))
        release = asyncio.Event()
        calls = []
        run_group = services.rollout.run_group

        async def delayed(sample, *args):
            if sample is _SAMPLES[0]:
                await release.wait()
            return await run_group(sample, *args)

        async def train_stream(batches, version):
            calls.append((version, [[group.group_id for group in batch] for batch in batches]))
            return await services.trainer.train_with_metrics([group for batch in batches for group in batch], version)

        services.rollout.run_group = delayed
        services.trainer.train_stream_with_metrics = train_stream
        try:
            async with asyncio.timeout(5):
                for sample in (*_SAMPLES, _SAMPLES[1]):
                    await controller.submit_group(sample)
                mode = controller._require_group_mode()
                await asyncio.gather(mode.rollouts[1].task, mode.rollouts[2].task)
                assert await controller.commit_next() is None
                assert [item.identity.position for item in mode.selected] == [1]
                assert not calls and not services.trainer.received_groups
                release.set()
                await mode.rollouts[0].task
                result = await controller.commit_next(force_checkpoint=True)
                assert result.source_positions == (1, 2, 0)
                assert result.committed_version == 1
                assert calls == [(0, [["g1-1"], ["g1-2"]])]
                assert [event for event in services.events if event[0] == "publish"] == [("publish", 1)]
                assert services.trainer.save_calls == 1
                assert services.trainer.save_forces == [True]
                assert services.trainer.saved_states[0]["data_cursor"] == 3
        finally:
            await controller.aclose()

    _run(scenario())


def test_selected_group_slots_survive_until_fresh_probe():
    async def scenario():
        services = _services()
        services.generator.probe_entered = asyncio.Event()
        services.generator.probe_gate = asyncio.Event()
        controller = _controller(services)
        for pos, sample in enumerate(_SAMPLES * 2):
            assert await controller.submit_group(sample) == pos
        with pytest.raises(ControllerStateError, match="buffer full"):
            await controller.submit_group(_SAMPLES[0])
        commit = asyncio.create_task(controller.commit_next())
        await services.generator.probe_entered.wait()
        assert controller.in_flight_count == 4
        assert controller.available_group_slots == 0
        services.generator.probe_gate.set()
        result = await commit
        assert result.source_positions == (0, 1)
        assert result.policy_age == 0
        assert controller.in_flight_count == 2
        barrier = services.trainer.saved_states[0]
        assert barrier["data_cursor"] == 2
        assert barrier["async_group_state"]["consumed_positions"] == {}
        assert [group["position"] for group in barrier["async_group_state"]["pending_groups"]] == [2, 3]
        with pytest.raises(ValueError, match="behavior policy 0 unavailable"):
            _controller(_services(), initial_state=barrier)
        lookahead = await controller.commit_next(wait_for_group_progress=True)
        assert lookahead.source_positions == (2, 3)
        assert lookahead.policy_age == 1
        await controller.aclose()

    _run(scenario())


@pytest.mark.parametrize("lookahead", [None, 1])
def test_group_age_zero_drops_before_the_next_update(lookahead):
    async def scenario():
        services = _services()
        controller = _controller(services, max_policy_age=0, lookahead=lookahead)
        for sample in _SAMPLES * 2:
            await controller.submit_group(sample)
        assert (await controller.commit_next()).optimizer_updated
        stale = await controller.commit_next()
        assert stale is None
        for sample in _SAMPLES[:controller.available_group_slots]:
            await controller.submit_group(sample)
        await controller.seal_group_input()
        fresh = await controller.commit_next()
        stale_count = 2 if lookahead is None else 1
        assert fresh.source_positions == ((4, 5, 2, 3) if lookahead is None else (3, 4, 2))
        assert fresh.dropped_stale and fresh.policy_age == 0
        assert fresh.training_metrics["async/dropped_stale_groups"] == stale_count
        assert fresh.training_metrics["async/dropped_stale_tokens"] == 4 * stale_count
        assert (fresh.accepted, fresh.excluded) == (4, 2 * stale_count)
        assert services.trainer.saved_states[-1]["data_cursor"] == 4 + stale_count
        assert len(services.trainer.received_groups) == 2
        await controller.aclose()

    _run(scenario())


def test_settled_rejection_returns_slot_without_waiting_for_slow_sibling(monkeypatch):
    async def scenario():
        services = _services({"s1": (1.0, 0.0), "s2": (0.0, 0.0)})
        controller = _controller(services)
        release = asyncio.Event()
        run_group = services.rollout.run_group

        async def gate_first_group(sample, group_id, group_size, policy_version):
            if group_id == "g1-0":
                await release.wait()
            return await run_group(sample, group_id, group_size, policy_version)

        monkeypatch.setattr(services.rollout, "run_group", gate_first_group)
        try:
            for sample in _SAMPLES:
                await controller.submit_group(sample)
            mode = controller._require_group_mode()
            await mode.rollouts[1].task
            # Simulate the last update, where admission initially has no quota.
            assert controller.in_flight_count == 2
            commit = asyncio.create_task(controller.commit_next(wait_for_group_progress=True))
            await asyncio.sleep(0)
            assert commit.done(), "a settled rejection should wake admission immediately"
            assert commit.result() is None
            assert controller.in_flight_count == 1
            assert await controller.submit_group(_SAMPLES[0]) == 2
            await mode.rollouts[2].task
            assert await controller.commit_next() is None
            assert controller.in_flight_count == 2  # Selected work still owns its slot.
            release.set()
            result = await controller.commit_next(wait_for_group_progress=True)
            assert result.optimizer_updated
            assert result.source_positions == (0, 2, 1)
            assert (result.accepted, result.excluded) == (4, 2)
            saved, = services.trainer.saved_states
            assert saved["data_cursor"] == 3
            assert saved["async_group_state"] == {"consumed_positions": {}, "pending_groups": []}
        finally:
            await controller.aclose()

    _run(scenario())


def test_zero_lookahead_replaces_rejections_then_replays_only_the_unstarted_tail():
    async def scenario():
        services = _services({"s1": (1.0, 0.0), "s2": (0.0, 0.0)})
        controller = _controller(services, lookahead=0)
        async with asyncio.timeout(3):
            try:
                for sample in _SAMPLES * 2:
                    await controller.submit_group(sample)
                step = await controller.commit_next(wait_for_group_progress=True)
                while step is None:
                    step = await controller.commit_next(wait_for_group_progress=True)
                assert step.source_positions == (0, 2, 1)
                assert step.training_metrics["async/publication_deferred_positions"] == [3]
                assert step.training_metrics["async/publication_blocking_groups"] == 0
                barrier = services.trainer.saved_states[-1]
                pending, = barrier["async_group_state"]["pending_groups"]
                assert (pending["position"], pending["behavior_version"]) == (3, 1)
                assert "siblings" not in pending
            finally:
                await controller.aclose()

            resumed = _services()
            controller = _controller(resumed, initial_state=barrier, lookahead=0)
            try:
                for sample in (_SAMPLES[1], _SAMPLES[0], _SAMPLES[1], _SAMPLES[0]):
                    await controller.submit_group(sample)
                step = await controller.commit_next()
                assert step.source_positions == (3, 4)
                assert step.training_metrics["async/publication_deferred_positions"] == [5, 6]
                assert step.policy_age == 0
                assert resumed.trainer.saved_states[-1]["data_cursor"] == 5
            finally:
                await controller.aclose()

    _run(scenario())


@pytest.mark.parametrize("rewards", [None, _ZERO_VARIANCE_REWARDS])
def test_partial_input_is_reported_without_an_update_or_checkpoint(rewards):
    async def scenario():
        services = _services() if rewards is None else _services(rewards)
        controller = _controller(services)
        await controller.submit_group(_SAMPLES[0], include_groups=True)
        await controller.seal_group_input()
        result = await controller.commit_next()
        assert result.state is RunState.FAILED
        assert result.source_positions == (0,)
        assert (result.accepted, result.excluded) == (0, 2)
        assert "input exhausted" in result.error
        assert len(result.rollout_groups) == 1
        assert controller.in_flight_count == 0
        assert not services.trainer.received_groups
        assert not services.trainer.saved_states

    _run(scenario())


def test_group_close_cancels_rollout_readers_and_commit():
    async def scenario():
        services = _services()
        services.rollout.entered = asyncio.Event()
        services.rollout.gate = asyncio.Event()
        controller = _controller(services)
        for sample in _SAMPLES * 2:
            await controller.submit_group(sample)
        commit = asyncio.create_task(controller.commit_next())
        await services.rollout.entered.wait()
        await controller.aclose()
        with pytest.raises(asyncio.CancelledError):
            await commit
        assert controller.in_flight_count == 0
        assert controller.available_group_slots == 0
        assert not services.trainer.saved_states

    _run(scenario())


@pytest.mark.parametrize("failure", [None, "probe", "save"])
def test_checkpoint_prefetch_uses_verified_version_and_waits_for_durability(failure):
    async def scenario():
        services = _services()
        trainer, generator = services.trainer, services.generator
        trainer.save_entered = asyncio.Event()
        trainer.save_gate = asyncio.Event()
        generator.probe_entered = asyncio.Event()
        generator.probe_gate = asyncio.Event()
        if failure == "probe":
            generator.fail_probe = RuntimeError("bad probe")
        if failure == "save":
            trainer.fail_save = RuntimeError("failed upload")
        controller = _controller(services, prefetch=2)
        for position, sample in enumerate(_SAMPLES * 2):
            await controller.submit_group(sample, reserve_for_checkpoint=position >= 2)

        def versions():
            return [event[-1] for event in services.events if event[0] == "rollout"]

        commit = asyncio.create_task(controller.commit_next())
        await generator.probe_entered.wait()
        assert versions() == [0, 0]
        generator.probe_gate.set()
        if failure == "probe":
            assert (await commit).state is RunState.FAILED
            assert versions() == [0, 0] and trainer.save_calls == 0
            return
        await trainer.save_entered.wait()
        while len(versions()) < 4:
            await asyncio.sleep(0)
        assert versions() == [0, 0, 1, 1]
        assert not commit.done() and len(trainer.received_groups) == 1
        assert controller._version == controller._data_cursor == 0
        trainer.save_gate.set()
        result = await commit
        if failure == "save":
            assert result.state is RunState.FAILED and controller.in_flight_count == 0
            assert result.committed_version == 0 and not trainer.saved_states
            assert len(trainer.received_groups) == 1
            return
        assert result.training_metrics["async/checkpoint_prefetch_positions"] == [2, 3]
        state, = trainer.saved_states
        pending = state["async_group_state"]["pending_groups"]
        assert state["data_cursor"] == 2
        assert [(g["position"], g["behavior_version"]) for g in pending] == [(2, 1), (3, 1)]
        assert all("siblings" not in group for group in pending)
        second = await controller.commit_next()
        assert second.source_positions == (2, 3) and second.policy_age == 0
        assert trainer.saved_states[-1]["async_group_state"]["pending_groups"] == []
        await controller.aclose()

        restored = _controller(_services(), initial_state=state, prefetch=2)
        for sample in _SAMPLES:
            await restored.submit_group(sample)
        replay = await restored.commit_next(wait_for_group_progress=True)
        assert replay.source_positions == second.source_positions and replay.policy_age == 0
        await restored.aclose()

    _run(scenario())


def test_checkpoint_reservation_replaces_zero_variance_before_waiting_for_save():
    async def scenario():
        services = _services({"s1": (1.0, 0.0), "s2": (0.0, 0.0)})
        controller = _controller(services, prefetch=2)
        for index, sample in enumerate(_SAMPLES * 2):
            await controller.submit_group(sample, reserve_for_checkpoint=index >= 2)
        step = await controller.commit_next(wait_for_group_progress=True)
        while step is None:
            step = await controller.commit_next(wait_for_group_progress=True)
        assert step.source_positions == (0, 2, 1)
        assert step.training_metrics["async/checkpoint_prefetch_positions"] == [3]
        assert services.trainer.saved_states[0]["data_cursor"] == 3
        await controller.aclose()

    _run(scenario())


def test_checkpoint_reservation_is_bounded_by_one_target_and_buffer_capacity():
    with pytest.raises(ValueError, match="group_mode"):
        AsyncConfig(checkpoint_prefetch_groups=1)
    for options in (dict(window_size=1, checkpoint_prefetch_groups=1), dict(checkpoint_prefetch_groups=3)):
        with pytest.raises(ValueError, match="checkpoint_prefetch_groups"):
            config = AsyncConfig(group_mode=True, stale_policy="drop", **options)
            config.group_launch_limit(2)
    assert "checkpoint_prefetch_groups" not in AsyncConfig().model_dump()

@pytest.mark.parametrize("reserve_first", [True, False])
def test_checkpoint_reservations_reject_mixed_lookahead_before_training(reserve_first):
    async def scenario():
        services = _services()
        controller = _controller(services, prefetch=2, lookahead=1)
        try:
            for sample in _SAMPLES:
                await controller.submit_group(sample)
            await controller.submit_group(_SAMPLES[0], reserve_for_checkpoint=reserve_first)
            with pytest.raises(ControllerStateError, match="ordinary lookahead"):
                await controller.submit_group(_SAMPLES[1], reserve_for_checkpoint=not reserve_first)
            assert controller.in_flight_count == 3
            assert not services.trainer.received_groups
        finally:
            await controller.aclose()

    _run(scenario())


def test_checkpoint_prefetch_uses_new_policy_budget_after_zero_lookahead():
    async def scenario():
        services = _services()
        controller = _controller(services, prefetch=2, lookahead=0)
        for position, sample in enumerate(_SAMPLES * 2):
            await controller.submit_group(sample, reserve_for_checkpoint=position >= 2)
        result = await controller.commit_next()
        assert result.training_metrics["async/group_launch_limit"] == 2
        assert result.training_metrics["async/checkpoint_prefetch_positions"] == [2, 3]
        assert controller.in_flight_count == 2
        replay = await controller.commit_next(wait_for_group_progress=True)
        assert replay.policy_age == 0
        assert [event[-1] for event in services.events if event[0] == "rollout"] == [0, 0, 1, 1]
        await controller.aclose()

    _run(scenario())
