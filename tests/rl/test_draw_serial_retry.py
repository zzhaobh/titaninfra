"""A cancelled training draw can retry only after a confirmed, clean drain."""

import asyncio
from types import SimpleNamespace

import pytest

from tests.rl.test_async_controller import make as make_async
from tests.rl.test_pipelined_controller import _SAMPLES, _ZERO_VARIANCE_REWARDS, _controller, _run, _services
from tests.rl.test_rollout_service import _FakeGenerator, _RecordingRubric, _renderer, _single_turn_rollout
from titaninfra.rl.backends.vllm.client import _derive_request_seed
from titaninfra.rl.scheduling.controller import ControllerStateError, RunState, SyncController
from titaninfra.rl.scheduling.pipelined import PipelinedController
from titaninfra.rl.services.rollout import RolloutService
from titaninfra.rl.services.rollout_router import RolloutGroupRouter
from titaninfra.rl.types import RubricOutput


@pytest.fixture(params=[SyncController, PipelinedController])
def build(request):
    def make(services, *, groups=1, state=None):
        return request.param(
            services.rollout, services.trainer, services.generator, _controller(services)._algorithm,
            max_concurrent_rollout_groups=groups, initial_state=state,
        )

    return make


async def _step(controller, samples=_SAMPLES):
    if isinstance(controller, PipelinedController):
        batch = await controller.prepare_step(samples)
        return await controller.wait_checkpoint(await controller.commit_prepared(batch))
    return await controller.run_step(samples)


@pytest.mark.parametrize("groups", [1, 2])
def test_retry_matches_continuous_and_restored_requests_and_empty_barrier(build, groups):
    async def scenario():
        services = _services()
        assert (await _step(build(services))).optimizer_updated
        first, = services.trainer.saved_states

        async def tail(cancel):
            services = _services()
            entered, draining, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
            requests = []
            block = cancel

            class Generator(_FakeGenerator):
                async def generate(self, request_id, token_ids, **options):
                    requests.append((request_id, _derive_request_seed(0, request_id)))
                    if block and request_id == "g2-0-1-6":
                        entered.set()
                        try:
                            await asyncio.Event().wait()
                        finally:
                            draining.set()
                            await release.wait()
                    return await super().generate(request_id, token_ids, **options)

            def reward(sample, completion):
                if completion.request_id.startswith("g2-"):
                    return RubricOutput(reward=0.0)
                return _RecordingRubric()(sample, completion)

            worker = RolloutService(
                _renderer(), Generator(policy_version=1), _single_turn_rollout, reward, request_topology=(2, 1),
            )
            router = services.rollout = RolloutGroupRouter([worker])
            controller = build(services, groups=groups, state=first)
            if cancel:
                task = asyncio.create_task(_step(controller))
                await entered.wait()
                task.cancel()
                await draining.wait()
                assert router.active_groups
                with pytest.raises(ControllerStateError):
                    await _step(controller)
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not router.active_groups and not services.trainer.saved_states
                assert controller._step_serial == 1 and controller._data_cursor == 2
                with pytest.raises(ControllerStateError, match="same ordered sample ids"):
                    await _step(controller, _SAMPLES[::-1])
                assert ("g2-0-1-6", _derive_request_seed(0, "g2-0-1-6")) in requests
                requests.clear()
                block = False

            empty = await _step(controller)
            assert empty.state is RunState.COMMITTED and not empty.optimizer_updated
            assert empty.excluded == 4
            barrier, = services.trainer.saved_states
            assert (barrier["policy_version"], barrier["step_serial"], barrier["data_cursor"]) == (1, 2, 4)
            assert barrier["totals"] == {"accepted": 4, "excluded": 4, "pending": 0}
            if cancel:
                controller = build(services, groups=groups, state=barrier)
            assert (await _step(controller)).optimizer_updated
            assert services.trainer.saved_states[-1]["step_serial"] == 3
            assert len(set(requests)) == len(requests) == 8
            return sorted(requests), services.trainer.saved_states

        assert await tail(True) == await tail(False)

    _run(scenario())


def test_cancelled_actor_waiter_releases_local_lease_without_permitting_retry(build):
    async def scenario():
        entered = asyncio.Event()

        async def call_one(*args):
            entered.set()
            await asyncio.Event().wait()

        rank = SimpleNamespace(run_group=SimpleNamespace(call_one=call_one))
        actor = SimpleNamespace(flatten=lambda axis: SimpleNamespace(slice=lambda **kw: rank))
        services = _services()
        router = services.rollout = RolloutGroupRouter.from_actor(actor, 1)
        controller = build(services)
        task = asyncio.create_task(_step(controller))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not router.active_groups and not services.trainer.saved_states
        assert controller._step_serial == 1
        with pytest.raises(ControllerStateError, match="FAILED"):
            await _step(controller)

    _run(scenario())


def test_cancelled_group_with_a_sibling_cleanup_failure_latches(build):
    async def scenario():
        entered = asyncio.Event()

        async def group(sample, group_id, *args):
            if group_id == "g1-0":
                await entered.wait()
                raise asyncio.CancelledError
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                raise RuntimeError("sibling cleanup failed") from exc

        services = _services()
        services.rollout.run_group = group
        controller = build(services, groups=2)
        with pytest.raises(asyncio.CancelledError):
            await _step(controller)
        assert controller._step_serial == 1 and not services.trainer.saved_states
        with pytest.raises(ControllerStateError, match="FAILED"):
            await _step(controller)

    _run(scenario())


def test_cancelled_empty_save_never_rewinds_serial(build):
    async def scenario():
        services = _services(_ZERO_VARIANCE_REWARDS)
        services.trainer.save_entered, services.trainer.save_gate = asyncio.Event(), asyncio.Event()
        controller = build(services)
        task = asyncio.create_task(_step(controller))
        await services.trainer.save_entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert controller._step_serial == 1
        with pytest.raises(ControllerStateError, match="FAILED"):
            await _step(controller)

    _run(scenario())


def test_diagnostic_and_async_draws_keep_independent_serials():
    async def scenario():
        services = _services()
        services.rollout.entered, services.rollout.gate = asyncio.Event(), asyncio.Event()
        controller = make_async(services)
        diagnostic = asyncio.create_task(controller.freeze_step(_SAMPLES))
        await services.rollout.entered.wait()
        diagnostic.cancel()
        with pytest.raises(asyncio.CancelledError):
            await diagnostic
        assert controller._diagnostic_serial == 1 and controller._step_serial == 0
        services.rollout.entered.clear()
        assert await controller.submit_step(_SAMPLES) == 1
        await services.rollout.entered.wait()
        await controller.aclose()
        assert controller._step_serial == 1 and controller._retry_sample_ids is None

    _run(scenario())
