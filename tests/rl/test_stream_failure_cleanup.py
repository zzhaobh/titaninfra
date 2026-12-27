"""Failure contracts for cleaning up an early training dispatch."""

import asyncio

import pytest

from tests.rl.public_config_fixtures import _algorithm
from tests.rl.test_pipelined_controller import _SAMPLES, _services
from titaninfra.config import AsyncConfig, StreamTrainingConfig
from titaninfra.rl.scheduling.async_controller import AsyncController
from titaninfra.rl.scheduling.controller import ControllerStateError, RunState, SyncController


def _controller(services, group_mode):
    args = (services.rollout, services.trainer, services.generator, _algorithm())
    kwargs = {
        "stream_training": StreamTrainingConfig(dispatch="early"),
        "max_concurrent_rollout_groups": 2,
    }
    if group_mode:
        return AsyncController(
            *args,
            config=AsyncConfig(group_mode=True, max_policy_age=0, stale_policy="drop", max_lookahead_groups=0),
            **kwargs,
        )
    return SyncController(*args, **kwargs)


async def _step(controller):
    if isinstance(controller, AsyncController):
        for sample in _SAMPLES:
            await controller.submit_group(sample)
        while (result := await controller.commit_next(wait_for_group_progress=True)) is None:
            await asyncio.sleep(0)
        return result
    return await controller.run_step(_SAMPLES)


def _failing_services(*, failure):
    services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0)})
    backward = asyncio.Event()
    allow_tail = asyncio.Event()
    calls = []
    original_rollout = services.rollout.run_group

    async def rollout(sample, *args):
        if sample is _SAMPLES[1] and failure != "train":
            await allow_tail.wait()
            if failure == "rollout":
                raise RuntimeError("rollout worker failed")
        return await original_rollout(sample, *args)

    async def begin(version):
        assert version == 0

    async def accumulate(groups, version):
        assert version == 0
        backward.set()
        if failure == "train":
            raise RuntimeError("trainer rank failed")

    async def finalize(version):
        pytest.fail("failed step reached optimizer finalization")

    async def abort(version):
        calls.append(version)
        raise TimeoutError("trainer cleanup timed out")

    services.rollout.run_group = rollout
    services.trainer.begin_stream = begin
    services.trainer.accumulate_stream = accumulate
    services.trainer.finalize_stream = finalize
    services.trainer.abort_stream = abort
    return services, backward, allow_tail, calls


def _assert_failed_closed(services, calls):
    assert calls == [0]
    assert not services.trainer.saved_states
    assert not any(event[0] in {"publish", "verify", "probe"} for event in services.events)


@pytest.mark.parametrize("group_mode", [False, True], ids=["sync", "async-group"])
def test_cleanup_error_preserves_early_training_failure(group_mode, caplog):
    async def scenario():
        services, _, _, calls = _failing_services(failure="train")
        controller = _controller(services, group_mode)

        # An early failure can surface during group admission or stream finish.
        try:
            result = await _step(controller)
        except RuntimeError as exc:
            assert str(exc) == "trainer rank failed"
            assert any("trainer cleanup timed out" in note for note in exc.__notes__)
        else:
            assert result.state is RunState.FAILED
            assert "trainer rank failed" in result.error
            assert not result.optimizer_updated
        assert "trainer cleanup timed out" in caplog.text
        _assert_failed_closed(services, calls)
        with pytest.raises(ControllerStateError, match="FAILED"):
            await _step(controller)

    asyncio.run(asyncio.wait_for(scenario(), 3))


@pytest.mark.parametrize("group_mode", [False, True], ids=["sync", "async-group"])
@pytest.mark.parametrize("failure", ["rollout", "cancel"])
def test_cleanup_error_preserves_rollout_failure_or_external_cancellation(group_mode, failure, caplog):
    async def scenario():
        services, backward, allow_tail, calls = _failing_services(failure=failure)
        controller = _controller(services, group_mode)
        step = asyncio.create_task(_step(controller))

        await backward.wait()
        if failure == "cancel":
            step.cancel("external stop")
            with pytest.raises(asyncio.CancelledError, match="external stop"):
                await step
        else:
            allow_tail.set()
            if group_mode:
                with pytest.raises(RuntimeError) as exc:
                    await step
                assert str(exc.value) == "rollout worker failed"
                assert any("trainer cleanup timed out" in note for note in exc.value.__notes__)
            else:
                result = await step
                assert result.state is RunState.FAILED and not result.optimizer_updated
                assert "rollout worker failed" in result.error
        assert "trainer cleanup timed out" in caplog.text
        _assert_failed_closed(services, calls)
        with pytest.raises(ControllerStateError, match="FAILED"):
            await _step(controller)

    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_independent_async_close_reports_cleanup_error():
    async def scenario():
        services, backward, _, calls = _failing_services(failure="cancel")
        controller = _controller(services, group_mode=True)
        await controller.submit_group(_SAMPLES[0])
        assert await controller.commit_next(wait_for_group_progress=True) is None
        await backward.wait()

        with pytest.raises(TimeoutError, match="trainer cleanup timed out"):
            await controller.aclose()
        await controller.aclose()
        _assert_failed_closed(services, calls)

    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_async_input_exhaustion_keeps_failed_step_when_cleanup_times_out(caplog):
    async def scenario():
        services, backward, _, calls = _failing_services(failure="cancel")
        controller = _controller(services, group_mode=True)
        await controller.submit_group(_SAMPLES[0])
        assert await controller.commit_next(wait_for_group_progress=True) is None
        await backward.wait()
        await controller.seal_group_input()

        result = await controller.commit_next(wait_for_group_progress=True)
        assert result.state is RunState.FAILED and not result.optimizer_updated
        assert "input exhausted with 1 of 2 eligible groups" in result.error
        assert "trainer cleanup timed out" in caplog.text
        _assert_failed_closed(services, calls)

    asyncio.run(asyncio.wait_for(scenario(), 3))
