"""A frozen evaluation retains its global sample order and training boundary."""

import asyncio
from types import SimpleNamespace as NS

import pytest

from titaninfra.config import AsyncConfig, GRPOConfig
from titaninfra.rl.scheduling.controller import ControllerStateError, SyncController
from titaninfra.rl.types import Rollout, RolloutGroup, RolloutStatus, RubricOutput, Sample

_SAMPLES = tuple(Sample(f"sample-{index}", ({"role": "user", "content": "Test"},)) for index in range(5))


def _algorithm() -> GRPOConfig:
    return GRPOConfig(
        group_size=4,
        num_prompts_per_step=2,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
    )


def _controller(rollout, probe):
    return SyncController(NS(run_group=rollout), None, NS(probe=probe), _algorithm(), max_concurrent_rollout_groups=5)


def test_global_frozen_evaluation_uses_one_serial_and_preserves_input_order():
    async def exercise():
        release_first = asyncio.Event()
        calls = []
        completion_order = []
        probes = []

        async def rollout(sample, group_id, siblings, version, *, request_seed):
            calls.append((group_id, version, request_seed))
            if sample == _SAMPLES[0]:
                await release_first.wait()
            if sample == _SAMPLES[-1]:
                release_first.set()
            completion_order.append(sample.sample_id)
            return RolloutGroup(
                group_id,
                sample.sample_id,
                tuple(
                    Rollout(sample.sample_id, version, RolloutStatus.COMPLETED, (), RubricOutput(float(i == 0)))
                    for i in range(siblings)
                ),
            )

        async def probe(version):
            probes.append(version)

        controller = _controller(rollout, probe)
        result = await controller.freeze_step(_SAMPLES, evaluation_prompts=5, request_seed=0, include_groups=True)
        assert result.committed_version == 0
        assert result.accepted + result.excluded + result.pending == 20
        assert result.optimizer_updated is False
        assert completion_order[0] != _SAMPLES[0].sample_id
        assert [group.sample_id for group in result.rollout_groups] == [sample.sample_id for sample in _SAMPLES]
        assert calls == [(f"diagnostic1-{index}", 0, 0) for index in range(5)]
        assert probes == [0]
        assert controller._step_serial == controller._data_cursor == 0

    asyncio.run(exercise())


@pytest.mark.parametrize("expected", [True, 0, 2, 4, 5.0])
def test_global_frozen_evaluation_rejects_invalid_count(expected):
    controller = _controller(None, None)
    with pytest.raises(ValueError, match="positive integer|global evaluation samples"):
        asyncio.run(controller.freeze_step(_SAMPLES, evaluation_prompts=expected))
    assert controller._diagnostic_serial == 0


def test_normal_rollout_test_keeps_training_width():
    controller = _controller(None, None)
    with pytest.raises(ValueError, match="num_prompts_per_step=2"):
        asyncio.run(controller.freeze_step(_SAMPLES))


def test_global_frozen_evaluation_failure_has_actual_width():
    async def fail(*args):
        raise RuntimeError("test rollout failure")

    controller = _controller(fail, None)
    result = asyncio.run(controller.freeze_step(_SAMPLES, evaluation_prompts=5))
    assert (result.accepted, result.excluded, result.pending) == (0, 0, 20)


def test_global_frozen_evaluation_blocks_controller_work_until_cancelled():
    async def exercise():
        started = asyncio.Event()
        blocked = asyncio.Event()

        async def rollout(*args):
            started.set()
            await blocked.wait()

        controller = _controller(rollout, None)
        task = asyncio.create_task(controller.freeze_step(_SAMPLES, evaluation_prompts=5))
        await started.wait()
        with pytest.raises(ControllerStateError, match="during a frozen global evaluation"):
            await controller.freeze_step(_SAMPLES[:2])
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not controller._evaluation_active

    asyncio.run(exercise())


def test_runtime_forwards_only_configured_global_evaluation():
    from titaninfra.rl.runtime.monarch import MonarchRuntime

    async def exercise():
        calls = []

        async def freeze(samples, **options):
            calls.append((tuple(samples), options))

        runtime = NS(
            _step_lock=asyncio.Lock(),
            _controller=NS(freeze_step=freeze),
            _config=NS(resources=NS(global_rollout_pool=True), evaluation=NS(sample_count=5, seed=7)),
        )
        run = MonarchRuntime._run_rollout_test_async
        await run(runtime, _SAMPLES, request_seed=7, include_groups=True, global_evaluation=True)
        await run(runtime, _SAMPLES[:2])
        assert calls == [
            (_SAMPLES, {"evaluation_prompts": 5, "request_seed": 7, "include_groups": True}),
            (_SAMPLES[:2], {}),
        ]
        with pytest.raises(ValueError, match="request seed"):
            await run(runtime, _SAMPLES, request_seed=8, global_evaluation=True)
        with pytest.raises(ValueError, match="unique"):
            await run(runtime, (*_SAMPLES[:-1], _SAMPLES[0]), request_seed=7, global_evaluation=True)
        with pytest.raises(ValueError, match="expected 5"):
            await run(runtime, _SAMPLES[:-1], request_seed=7, global_evaluation=True)
        runtime._config.evaluation = None
        with pytest.raises(ValueError, match="evaluation config"):
            await run(runtime, _SAMPLES, global_evaluation=True)
        runtime._config.resources.global_rollout_pool = False
        with pytest.raises(ValueError, match="global_rollout_pool"):
            await run(runtime, _SAMPLES, global_evaluation=True)
        assert len(calls) == 2

    asyncio.run(exercise())


@pytest.mark.parametrize("group_mode", [False, True], ids=["batch", "group"])
def test_async_global_evaluation_rejects_existing_rollout_queue(group_mode):
    from titaninfra.rl.scheduling.async_controller import AsyncController

    async def exercise():
        async def pending_rollout(*args, **kwargs):
            await asyncio.Event().wait()

        config = AsyncConfig(group_mode=group_mode, stale_policy="drop")
        controller = AsyncController(NS(run_group=pending_rollout), None, None, _algorithm(), config=config)
        try:
            if group_mode:
                await controller.submit_group(_SAMPLES[0])
            else:
                await controller.submit_step(_SAMPLES[:2])
            assert controller.in_flight_count == 1
            with pytest.raises(ControllerStateError, match="empty async rollout queue"):
                await asyncio.wait_for(controller.freeze_step(_SAMPLES, evaluation_prompts=5), timeout=1)
            assert controller.in_flight_count == 1
        finally:
            await controller.aclose()
        assert controller.in_flight_count == 0

    asyncio.run(exercise())


def test_pipelined_global_evaluation_preserves_pending_save_gate():
    from titaninfra.rl.scheduling.pipelined import PipelinedController

    controller = NS(
        _ensure_open=lambda: None,
        _prepared=None,
        _prepare_task=None,
        _committing_batch=None,
        _pending_save=object(),
    )
    with pytest.raises(ControllerStateError, match="pending-save"):
        asyncio.run(PipelinedController.freeze_step(controller, _SAMPLES, evaluation_prompts=5))
