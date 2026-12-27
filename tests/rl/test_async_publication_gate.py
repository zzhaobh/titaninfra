import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.rl.test_pipelined_controller import _SAMPLES, _run, _services
from titaninfra.config import AsyncConfig, GRPOConfig, StreamTrainingConfig
from titaninfra.rl.scheduling.async_controller import AsyncController, AsyncDrainError
from titaninfra.rl.scheduling.controller import ControllerStateError, RunState
from titaninfra.rl.types import RolloutStatus


@pytest.mark.parametrize("mode", ["whole", "early"])
@pytest.mark.parametrize("fail_publish", [False, True])
@pytest.mark.parametrize("concurrency,lookahead", [(1, None), (4, 1)])
def test_publication_waits_for_live_rollouts_and_defers_unstarted_groups(mode, fail_publish, concurrency, lookahead):
    async def scenario():
        services = _services()
        controller = AsyncController(
            services.rollout, services.trainer, services.generator,
            GRPOConfig(
                group_size=2, num_prompts_per_step=2, kl_coef=0, off_policy_correction="ppo_clip",
                clip_epsilon=0.2, normalize_advantage=True, advantage_epsilon=1e-6,
            ),
            config=AsyncConfig(
                group_mode=True, stale_policy="drop", max_policy_age=1, max_lookahead_groups=lookahead,
            ),
            max_concurrent_rollout_groups=concurrency,
            stream_training=StreamTrainingConfig(dispatch="early") if mode == "early" else None,
        )
        slow_started = asyncio.Event()
        slow_gate = asyncio.Event()
        trained = asyncio.Event()
        train_gate = asyncio.Event()
        requests = []
        run_group = services.rollout.run_group

        async def rollout(sample, group_id, group_size, policy_version):
            requests.append((group_id, policy_version))
            if group_id == "g1-2":
                slow_started.set()
                await slow_gate.wait()
            return await run_group(sample, group_id, group_size, policy_version)

        async def finish_train(version):
            trained.set()
            await train_gate.wait()
            return SimpleNamespace(policy_version=version + 1, metrics={"loss": 1.5})

        services.rollout.run_group = rollout
        services.trainer.train_with_metrics = lambda groups, version: finish_train(version)
        services.trainer.begin_stream = AsyncMock()
        services.trainer.accumulate_stream = AsyncMock()
        services.trainer.finalize_stream = finish_train
        services.generator.verify_and_resume = AsyncMock(return_value=object())
        services.generator.probe_entered = asyncio.Event()
        services.generator.probe_gate = asyncio.Event()
        if fail_publish:
            services.trainer.publish_weights = AsyncMock(side_effect=RuntimeError("failed transfer"))

        async with asyncio.timeout(5):
            try:
                for sample in _SAMPLES * 2:
                    await controller.submit_group(sample)
                task = asyncio.create_task(controller.commit_next())
                await slow_started.wait()
                await trained.wait()
                train_gate.set()
                publication_gate = controller._group_mode.publication_gate
                while publication_gate.is_set():
                    await asyncio.sleep(0)
                assert requests == [("g1-0", 0), ("g1-1", 0), ("g1-2", 0)]
                assert not any(event[0] in {"pause", "publish"} for event in services.events)
                slow_gate.set()
                if not fail_publish:
                    await services.generator.probe_entered.wait()
                    assert requests[-1] == ("g1-2", 0)
                    services.generator.probe_gate.set()
                result = await task
                metrics = result.training_metrics
                start = metrics["async/publication_barrier_started_at"]
                drain = metrics["async/rollout_drain_finished_at"]
                finish = metrics["async/publication_barrier_finished_at"]
                assert start < drain <= finish
                assert metrics["async/rollout_drain_seconds"] == drain - start
                assert metrics["async/rollout_training_group_seconds"] > 0
                assert metrics["async/publication_blocking_groups"] == 1
                if lookahead is not None:
                    assert metrics["async/group_launch_limit"] == 3
                assert metrics["async/publication_deferred_positions"] == [3]
                assert metrics["async/publication_admission_reopened"] is not fail_publish
                if fail_publish:
                    assert result.state is RunState.FAILED
                    assert result.trained_version == 1
                    assert result.published_version is None and result.committed_version == 0
                    assert "async/publication_verified_at" not in metrics
                    assert not services.trainer.saved_states
                    assert requests[-1] == ("g1-2", 0)
                    with pytest.raises(ControllerStateError):
                        await controller.submit_group(_SAMPLES[0])
                else:
                    assert result.state is RunState.COMMITTED
                    assert result.published_version == result.committed_version == 1
                    assert drain <= metrics["async/publication_verified_at"] <= finish
                    pending = services.trainer.saved_states[-1]["async_group_state"]["pending_groups"]
                    assert [(row["position"], row["behavior_version"]) for row in pending] == [(2, 0), (3, 1)]
                    second = await controller.commit_next(wait_for_group_progress=True)
                    assert second is not None and second.committed_version == 2
                    assert requests[-1] == ("g1-3", 1)
                    assert second.training_metrics["async/age_0_groups"] == 1
                    assert second.training_metrics["async/age_1_groups"] == 1
                    assert second.training_metrics["async/rollout_drain_seconds"] == 0
            finally:
                await controller.aclose()

    _run(scenario())


@pytest.mark.parametrize("fail_before_barrier", [False, True], ids=["during-drain", "already-failed"])
@pytest.mark.parametrize("infra_status", [False, True], ids=["exception", "infra-status"])
def test_rollout_failure_at_publication_cancels_and_joins_slow_group(fail_before_barrier, infra_status):
    async def scenario():
        services = _services()
        controller = AsyncController(
            services.rollout, services.trainer, services.generator,
            GRPOConfig(
                group_size=2, num_prompts_per_step=2, kl_coef=0, off_policy_correction="ppo_clip",
                clip_epsilon=0.2, normalize_advantage=True, advantage_epsilon=1e-6,
            ),
            config=AsyncConfig(group_mode=True, stale_policy="drop", max_policy_age=1),
            max_concurrent_rollout_groups=4,
        )
        mode = controller._require_group_mode()
        services.trainer.train_entered = asyncio.Event()
        services.trainer.train_gate = asyncio.Event()
        fail_rollout = asyncio.Event()
        slow_started = asyncio.Event()
        slow_cancelled = asyncio.Event()
        finish_cleanup = asyncio.Event()
        slow_joined = asyncio.Event()
        fault = RuntimeError("broken old-policy group")
        run_group = services.rollout.run_group

        async def rollout(sample, group_id, group_size, policy_version):
            if group_id == "g1-2":
                await fail_rollout.wait()
                if infra_status:
                    group = await run_group(sample, group_id, group_size, policy_version)
                    failed = replace(group.rollouts[0], status=RolloutStatus.ERROR_INFRA, reward=None)
                    return replace(group, rollouts=(failed, *group.rollouts[1:]))
                raise fault
            if group_id == "g1-3":
                slow_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    slow_cancelled.set()
                    await finish_cleanup.wait()
                    slow_joined.set()
                    raise
            return await run_group(sample, group_id, group_size, policy_version)

        services.rollout.run_group = rollout
        try:
            async with asyncio.timeout(5):
                for sample in _SAMPLES * 2:
                    await controller.submit_group(sample)
                failed_task = mode.rollouts[2].task
                commit = asyncio.create_task(controller.commit_next(force_checkpoint=True))
                await services.trainer.train_entered.wait()
                await slow_started.wait()
                if fail_before_barrier:
                    fail_rollout.set()
                    await asyncio.wait({failed_task})
                    assert mode.publication_gate.is_set()
                    services.trainer.train_gate.set()
                else:
                    services.trainer.train_gate.set()
                    while mode.publication_gate.is_set():
                        await asyncio.sleep(0)
                    fail_rollout.set()

                await slow_cancelled.wait()
                assert not commit.done()
                finish_cleanup.set()
                reason = "rollout infrastructure failure in g1-2" if infra_status else str(fault)
                with pytest.raises(AsyncDrainError, match=reason) as failure:
                    await commit

                if infra_status:
                    assert isinstance(failure.value.__cause__, ControllerStateError)
                else:
                    assert failure.value.__cause__ is fault
                result = failure.value.result
                assert result.state is RunState.FAILED
                assert (result.trained_version, result.committed_version) == (1, 0)
                assert result.published_version is result.checkpoint_saved is None
                assert result.training_metrics["loss"] == 1.5
                assert result.training_metrics["async/publication_admission_reopened"] is False
                assert "async/publication_verified_at" not in result.training_metrics
                assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
                assert slow_joined.is_set() and controller.in_flight_count == 0
                assert controller._data_cursor == 0
                assert not any(event[0] in {"pause", "publish"} for event in services.events)
                assert services.trainer.save_calls == 0
                with pytest.raises(ControllerStateError):
                    await controller.submit_group(_SAMPLES[0])
        finally:
            finish_cleanup.set()
            await controller.aclose()

    _run(scenario())
