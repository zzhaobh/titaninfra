"""Recovery and shutdown contracts for the async group launch budget."""

import asyncio

import pytest

from tests.rl.test_group_async_controller import _controller
from tests.rl.test_pipelined_controller import _SAMPLES, _run, _services
from titaninfra.config import AsyncConfig
from titaninfra.rl.scheduling.controller import ControllerStateError


def test_restore_replays_old_prefix_above_new_launch_limit_and_close_stops_waiters():
    async def scenario():
        initial_services = _services()
        initial = _controller(initial_services)
        await initial.submit_group(_SAMPLES[0])
        await initial.submit_group(_SAMPLES[1])
        first = await initial.commit_next(wait_for_group_progress=True)
        assert first is not None and first.committed_version == 1
        state = initial_services.trainer.saved_states[-1]
        await initial.aclose()

        # Simulate a checkpoint written with a wider launch budget. Its three
        # source identities remain bound to version 1 after restoring a tighter
        # limit of two newly launched groups.
        state["async_group_state"] = {
            "consumed_positions": {},
            "pending_groups": [
                {
                    "run_attempt": "local",
                    "position": position,
                    "sample_id": _SAMPLES[position % 2].sample_id,
                    "behavior_version": 1,
                    "group_id": f"g1-{position}",
                }
                for position in (2, 3, 4)
            ],
        }
        services = _services()
        controller = _controller(services, initial_state=state, lookahead=0)
        assert controller._group_mode.launch_limit == 2
        assert controller.in_flight_count == 0
        assert len(controller._group_mode.interrupted) == 3

        for position in (2, 3, 4):
            assert await controller.submit_group(_SAMPLES[position % 2]) == position
        replay_rollouts = [controller._group_mode.rollouts[position] for position in (2, 3, 4)]
        assert all(item.replay for item in replay_rollouts)
        assert all(item.launch_ready is None for item in replay_rollouts)
        assert [controller._group_mode.buffer.slots[index].identity.behavior_version for index in range(3)] == [1, 1, 1]

        # A fourth occupied slot is beyond the new launch limit and must wait.
        assert await controller.submit_group(_SAMPLES[1]) == 5
        waiter = controller._group_mode.rollouts[5]
        assert waiter.launch_ready is not None and not waiter.launch_ready.is_set()
        await asyncio.sleep(0)
        await controller.aclose()
        assert controller.available_group_slots == 0
        assert not any(event[0] == "rollout" and event[2] == "g1-5" for event in services.events)
        with pytest.raises(ControllerStateError, match="closed"):
            await controller.submit_group(_SAMPLES[0])

    _run(scenario())


def test_group_launch_limit_keeps_capacity_and_selection_span_independent():
    config = AsyncConfig(
        group_mode=True,
        stale_policy="drop",
        window_size=3,
        max_policy_age=1,
        windowed_fifo_batches=2,
        max_lookahead_groups=1,
    )
    assert config.effective_window == 3
    assert config.group_launch_limit(prompts=2) == 3
    assert config.windowed_fifo_batches == 2
