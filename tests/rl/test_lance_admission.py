"""Lance consumes the transaction's actual admission decisions, without storage imports."""

import asyncio
from dataclasses import replace

import pytest

from tests.rl.test_async_controller import make as make_async
from tests.rl.test_candidate_controller import _STREAM, _algorithm
from tests.rl.test_group_async_controller import _controller as group_controller
from tests.rl.test_pipelined_controller import _controller as pipeline_controller
from tests.rl.test_pipelined_controller import _services as pipeline_services
from tests.rl.test_sync_controller import (
    _SAMPLES,
    _controller,
    _gae_algorithm,
    _group,
    _length_group,
    _ppo_algorithm,
    _rendered_group,
    _run,
    _services,
)
from titaninfra.rl.scheduling.async_controller import AsyncDrainError
from titaninfra.rl.scheduling.controller import RunState
from titaninfra.rl.types import RolloutStatus


def _assert_trainer_selection(result, services):
    batch = services.trainer.received_groups[-1]
    assert all(a is b for a, b in zip(result.lance_admitted, batch, strict=True))
    assert all(group.advantages is None for group in result.rollout_groups)
    assert sum(reason is None for row in result.lance_rejections for reason in row) == result.accepted


@pytest.mark.parametrize("include_groups", [False, True])
def test_lance_is_independent_of_raw_group_logging(include_groups):
    controller = _controller(_services({"s1": (1.0, 0.0), "s2": (0.0, 0.0)}))
    result = _run(controller.run_step(_SAMPLES, include_groups=include_groups))
    assert (result.rollout_groups is not None) is include_groups
    assert result.lance_admitted is result.lance_rejections is None


def test_refill_uses_final_selection_and_keeps_truncated_sibling_positions():
    services = _services({})

    async def resolved(sample, group_id, group_size, policy_version):
        rewards = (0.0, 1.0, 0.0) if sample.sample_id == "s2" else (1.0, 1.0, 0.0)
        group = replace(_length_group(sample.sample_id, rewards, (1,)), group_id=group_id)
        if sample.sample_id != "s2":
            return group
        # A later normal stop does not rescue an earlier truncated turn.
        first, cut, third = group.rollouts
        turn = cut.turns[0]
        stop = replace(turn, completion=replace(turn.completion, request_id="later", finish_reason="stop"))
        cut = replace(cut, status=RolloutStatus.COMPLETED, turns=(turn, stop))
        return replace(group, rollouts=(first, cut, third))

    services.rollout.run_group = resolved
    controller = _controller(services, algorithm=_algorithm(3))
    controller.enable_lance_admission()
    result = _run(controller.run_step(_STREAM[:4], refill=lambda count: _STREAM[4 : 4 + count]))
    assert (result.accepted, result.excluded) == (8, 7)
    assert [g.sample_id for g in result.rollout_groups] == ["s1", "s2", "s3", "s4", "s5"]
    assert [g.sample_id for g in result.lance_admitted] == ["s1", "s3", "s4", "s5"]
    assert all(g.advantages == (1.0, None, -1.0) for g in result.lance_admitted)
    accepted = (None, "length", None)
    flat = ("zero_variance", "length", "zero_variance")
    assert result.lance_rejections == (accepted, flat, accepted, accepted, accepted)
    _assert_trainer_selection(result, services)


@pytest.mark.parametrize("fail_save", [False, True])
def test_empty_selection_is_distinct_from_unclassified_failure(fail_save):
    services = _services({"s1": (0.0, 0.0), "s2": (1.0, 1.0)})
    if fail_save:
        services.trainer.fail_save = RuntimeError("storage offline")
    controller = _controller(services)
    controller.enable_lance_admission()
    result = _run(controller.run_step(_SAMPLES))
    assert result.state is (RunState.FAILED if fail_save else RunState.COMMITTED)
    assert not result.optimizer_updated and not services.trainer.received_groups
    assert result.lance_admitted == ()
    assert result.lance_rejections == (("zero_variance",) * 2,) * 2


def test_infrastructure_failure_retains_zero_turn_slots_before_classification():
    services = _services({"s1": (0.0, 0.0), "s2": (1.0, 1.0)})
    run_group = services.rollout.run_group

    async def failed(*args):
        group = await run_group(*args)
        slots = tuple(
            replace(r, status=RolloutStatus.ERROR_INFRA, turns=(), reward=None, infra_error="worker offline")
            for r in group.rollouts
        )
        return replace(group, rollouts=slots)

    services.rollout.run_group = failed
    controller = _controller(services)
    controller.enable_lance_admission()
    result = _run(controller.run_step(_SAMPLES))
    assert result.state is RunState.FAILED and result.lance_admitted is None
    assert result.lance_rejections == (("all_infra_failure",) * 2,) * 2
    assert len(result.rollout_groups) == 2 and not services.trainer.received_groups


@pytest.mark.parametrize("failure", ["publish", "probe", "save"])
def test_failed_commit_keeps_batch_centered_ppo_advantages(failure):
    services = _services({"s1": (1.0, 1.0), "s2": (0.0, 3.0)})
    target = services.generator if failure == "probe" else services.trainer
    setattr(target, f"fail_{failure}", RuntimeError("terminal failure"))
    controller = _controller(services, algorithm=_ppo_algorithm(normalize_advantage=False))
    controller.enable_lance_admission()
    result = _run(controller.run_step(_SAMPLES))
    assert result.state is RunState.FAILED and not result.optimizer_updated
    assert result.lance_rejections == ((None, None),) * 2
    assert [g.advantages for g in result.lance_admitted] == [(-0.25, -0.25), (-1.25, 1.75)]
    _assert_trainer_selection(result, services)


def test_gae_admission_does_not_depend_on_precomputed_advantages():
    services = _services({})
    controller = _controller(services, algorithm=_gae_algorithm())
    controller.enable_lance_admission()
    behavior = _group("s1", "g1", (1.0, 0.0), 0)
    rendered = _rendered_group("s2", "g2", (1.0, 0.0), 0)
    result = _run(controller.commit_saved_groups((behavior, rendered)))
    assert result.lance_admitted == (behavior,) and behavior.advantages is None
    assert result.lance_rejections == ((None, None), ("group_missing_behavior",) * 2)
    _assert_trainer_selection(result, services)


@pytest.mark.parametrize("fail_save", [False, True])
def test_pipeline_keeps_admission_through_deferred_checkpoint(fail_save):
    async def scenario():
        services = pipeline_services()
        if fail_save:
            services.trainer.fail_save = RuntimeError("storage offline")
        controller = pipeline_controller(services)
        controller.enable_lance_admission()
        batch = await controller.prepare_step(_SAMPLES)
        commit = await controller.commit_prepared(batch)
        result = await controller.wait_checkpoint(commit)
        assert result.state is (RunState.FAILED if fail_save else RunState.COMMITTED)
        assert result.optimizer_updated is not fail_save
        _assert_trainer_selection(result, services)
        await controller.aclose(timeout_seconds=1.0)

    _run(scenario())


def test_async_batches_drop_only_the_stale_batch():
    async def scenario():
        services = pipeline_services()
        controller = make_async(services, window_size=3, stale_policy="drop")
        controller.enable_lance_admission()
        for _ in range(3):
            await controller.submit_step(_SAMPLES)
        for _ in range(2):
            _assert_trainer_selection(await controller.commit_next(), services)
        stale = await controller.commit_next()
        assert stale.dropped_stale and stale.lance_admitted == ()
        assert stale.lance_rejections == (("stale_policy",) * 2,) * 2
        await controller.aclose()

    _run(scenario())


def test_async_group_admission_tracks_consumed_positions_only():
    async def scenario():
        services = pipeline_services()
        controller = group_controller(services, max_policy_age=0)
        controller.enable_lance_admission()
        for sample in _SAMPLES * 2:
            await controller.submit_group(sample)
        first = await controller.commit_next()
        assert first.source_positions == (0, 1) and len(first.rollout_groups) == 2
        assert await controller.commit_next() is None
        for sample in _SAMPLES:
            await controller.submit_group(sample)
        await controller.seal_group_input()
        fresh = await controller.commit_next()
        assert fresh.source_positions == (4, 5, 2, 3)
        assert fresh.lance_rejections == ((None, None),) * 2 + (("stale_policy",) * 2,) * 2
        _assert_trainer_selection(fresh, services)
        await controller.aclose()

    _run(scenario())


def test_async_partial_input_never_admits_the_untrained_prefix():
    async def scenario():
        services = pipeline_services()
        controller = group_controller(services)
        controller.enable_lance_admission()
        await controller.submit_group(_SAMPLES[0])
        await controller.seal_group_input()
        result = await controller.commit_next()
        assert result.state is RunState.FAILED and result.lance_admitted == ()
        assert result.lance_rejections == (("input_exhausted",) * 2,)
        assert not services.trainer.received_groups

    _run(scenario())


def test_async_drain_error_keeps_the_trained_head_only():
    async def scenario():
        services = pipeline_services()
        controller = make_async(services, window_size=2)
        controller.enable_lance_admission()
        services.trainer.train_entered = asyncio.Event()
        run_group = services.rollout.run_group

        async def failing(sample, group_id, *args):
            if group_id == "g2-0":
                await services.trainer.train_entered.wait()
                raise RuntimeError("lookahead failed")
            return await run_group(sample, group_id, *args)

        services.rollout.run_group = failing
        await controller.submit_step(_SAMPLES)
        await controller.submit_step(_SAMPLES)
        with pytest.raises(AsyncDrainError) as failure:
            await controller.commit_next()
        result = failure.value.result
        assert result.trained_version == 1 and not result.optimizer_updated
        assert [g.group_id for g in result.rollout_groups] == ["g1-0", "g1-1"]
        _assert_trainer_selection(result, services)

    _run(scenario())
