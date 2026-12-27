import asyncio
from types import SimpleNamespace

import pytest

from tests.rl.test_pipelined_controller import _SAMPLES, _run, _services
from titaninfra.config import AsyncConfig, GRPOConfig
from titaninfra.rl.scheduling.async_controller import AsyncController
from titaninfra.rl.scheduling.controller import RunState

_MAX = "async/event_loop_lag_ms"
_RATE = "async/event_loop_lag_ms_per_s"
_SAMPLER = "async_event_loop_lag"


def _controller(services, *, group_mode, monitor_event_loop_lag=False):
    return AsyncController(
        services.rollout, services.trainer, services.generator,
        GRPOConfig(
            group_size=2, num_prompts_per_step=2, kl_coef=0, off_policy_correction="ppo_clip",
            clip_epsilon=0.2, normalize_advantage=True, advantage_epsilon=1e-6,
        ),
        config=AsyncConfig(group_mode=group_mode, stale_policy="drop"),
        monitor_event_loop_lag=monitor_event_loop_lag,
    )


async def _submit(controller, group_mode):
    if group_mode:
        for sample in _SAMPLES:
            await controller.submit_group(sample)
    else:
        await controller.submit_step(_SAMPLES)


def _samplers():
    return [task for task in asyncio.all_tasks() if task.get_name() == _SAMPLER]


class _Clock:
    """Control the real upstream sampler without changing the controller's clock."""

    def __init__(self, monkeypatch):
        from torchtitan.rl.observability.metrics import loop_lag

        self.now = 0.0
        self.sleeps = asyncio.Queue()
        self.pending = None
        real_loop = asyncio.get_running_loop()
        probe_loop = SimpleNamespace(time=lambda: self.now, create_task=real_loop.create_task)
        monkeypatch.setattr(
            loop_lag, "asyncio", SimpleNamespace(get_running_loop=lambda: probe_loop, sleep=self.sleep),
        )

    async def sleep(self, interval):
        sleeper = asyncio.get_running_loop().create_future()
        self.sleeps.put_nowait((interval, sleeper))
        await sleeper

    async def wake(self, *, late_by):
        interval, sleeper = self.pending or await self.sleeps.get()
        self.now += interval + late_by
        sleeper.set_result(None)
        # Once the next sleep is requested, the sampler has recorded this wakeup.
        self.pending = await self.sleeps.get()


@pytest.mark.parametrize("group_mode", [False, True])
def test_reports_lag_across_poll_and_resets_after_each_result(monkeypatch, group_mode):
    async def scenario():
        clock = _Clock(monkeypatch)
        services = _services()
        services.rollout.gate = asyncio.Event()
        controller = _controller(services, group_mode=group_mode, monitor_event_loop_lag=True)
        assert not _samplers()
        assert await controller.commit_next() is None
        assert not _samplers()
        try:
            await _submit(controller, group_mode)
            probe, = _samplers()
            await clock.wake(late_by=0.2)
            assert await controller.commit_next(timeout=0) is None
            services.rollout.gate.set()
            result = await controller.commit_next(wait_for_group_progress=True)
            assert result.state is RunState.COMMITTED
            assert result.training_metrics[_MAX] == pytest.approx(200.0)
            assert result.training_metrics[_RATE] == pytest.approx(800.0)

            await _submit(controller, group_mode)
            assert _samplers() == [probe]
            await clock.wake(late_by=0)
            result = await controller.commit_next(wait_for_group_progress=True)
            assert result.state is RunState.COMMITTED
            assert result.training_metrics[_MAX] == pytest.approx(0)
            assert result.training_metrics[_RATE] == pytest.approx(0)
        finally:
            await controller.aclose()
        assert probe.cancelled()
        await controller.aclose()

    _run(scenario())


@pytest.mark.parametrize("group_mode", [False, True])
def test_failure_preserves_lag_and_joins_sampler(monkeypatch, group_mode):
    async def scenario():
        clock = _Clock(monkeypatch)
        services = _services()
        services.generator.fail_probe = RuntimeError("probe failed")
        controller = _controller(services, group_mode=group_mode, monitor_event_loop_lag=True)
        try:
            await _submit(controller, group_mode)
            probe, = _samplers()
            await clock.wake(late_by=0.1)
            result = await controller.commit_next(wait_for_group_progress=True)
            assert result.state is RunState.FAILED
            assert "probe failed" in result.error
            assert result.training_metrics[_MAX] == pytest.approx(100.0)
            assert probe.cancelled()
        finally:
            await controller.aclose()

    _run(scenario())


@pytest.mark.parametrize("group_mode", [False, True])
def test_default_has_no_sampler_or_lag_metrics(group_mode):
    async def scenario():
        controller = _controller(_services(), group_mode=group_mode)
        try:
            await _submit(controller, group_mode)
            assert not _samplers()
            result = await controller.commit_next(wait_for_group_progress=True)
            assert result.state is RunState.COMMITTED
            assert _MAX not in (result.training_metrics or {})
            assert _RATE not in (result.training_metrics or {})
        finally:
            await controller.aclose()

    _run(scenario())
