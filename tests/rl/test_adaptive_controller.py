"""Controller contracts for adaptive dispatch with scored prompt groups."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.rl.public_config_fixtures import _algorithm, _environment, _make_config
from tests.rl.test_pipelined_controller import _SAMPLES, _ZERO_VARIANCE_REWARDS, _services
from titaninfra.config import AsyncConfig, ColocatedGPUConfig, StreamTrainingConfig
from titaninfra.rl.scheduling.async_controller import AsyncController
from titaninfra.rl.scheduling.controller import RunState, SyncController

_ADAPTIVE = StreamTrainingConfig(dispatch="adaptive", groups_per_batch=2)
_THREE_SAMPLES = (*_SAMPLES, replace(_SAMPLES[0], sample_id="s3"))
_GROUP_SCHEDULE = AsyncConfig(group_mode=True, max_policy_age=0, stale_policy="drop")


def _controller(services, count, *, group_mode):
    args = (services.rollout, services.trainer, services.generator, _algorithm(num_prompts_per_step=count))
    kwargs = {"stream_training": _ADAPTIVE, "max_concurrent_rollout_groups": count}
    if group_mode:
        return AsyncController(*args, config=_GROUP_SCHEDULE, **kwargs)
    return SyncController(*args, **kwargs)


async def _commit_groups(controller):
    while (result := await controller.commit_next(wait_for_group_progress=True)) is None:
        await asyncio.sleep(0)
    return result


def _assert_no_commit(services):
    assert not services.trainer.received_groups
    assert services.trainer.save_calls == 0
    assert not any(event[0] in {"publish", "verify", "probe"} for event in services.events)


@pytest.mark.parametrize("group_mode", [False, True], ids=["sync", "async-group"])
@pytest.mark.parametrize("tail_rejected", [False, True], ids=["flush", "abort"])
def test_adaptive_cold_start_overlaps_rollout_and_updates_only_after_admission(group_mode, tail_rejected):
    async def scenario():
        services = _services({"s1": (1.0, 0.0), "s2": (1.0, 0.0), "s3": (1.0, 0.0)})
        first_scored = asyncio.Event()
        second_release = asyncio.Event()
        tail_waiting = asyncio.Event()
        tail_release = asyncio.Event()
        backward = asyncio.Event()
        calls = []
        consumed = []
        pending_grad_groups = []
        original_rollout = services.rollout.run_group

        async def rollout(sample, *args):
            if sample.sample_id == "s2":
                await second_release.wait()
            if sample.sample_id == "s3":
                tail_waiting.set()
                await tail_release.wait()
                if tail_rejected and not group_mode:
                    raise RuntimeError("scoring failed after first backward")
            group = await original_rollout(sample, *args)
            if sample.sample_id == "s1":
                first_scored.set()
            if sample.sample_id == "s3" and tail_rejected:
                group = replace(
                    group,
                    rollouts=tuple(replace(r, reward=replace(r.reward, reward=0.0)) for r in group.rollouts),
                )
            return group

        async def begin(version):
            calls.append(("begin", version))

        async def accumulate(groups, version):
            assert version == 0
            assert all(g.advantages is not None and len(g.candidate_indices) == 2 for g in groups)
            assert all(r.policy_version == version for g in groups for r in g.rollouts)
            batch = [(g.sample_id, g.group_id) for g in groups]
            consumed.append(batch)
            pending_grad_groups.extend(g.group_id for g in groups)
            calls.append(("accumulate", version))
            backward.set()

        async def finalize(version):
            assert tail_release.is_set()
            assert len(pending_grad_groups) == 3
            calls.append(("finalize", version))
            pending_grad_groups.clear()
            return SimpleNamespace(policy_version=version + 1, metrics={"loss": 1.0})

        async def abort(version):
            calls.append(("abort", version))
            pending_grad_groups.clear()

        services.rollout.run_group = rollout
        services.trainer.begin_stream = begin
        services.trainer.accumulate_stream = accumulate
        services.trainer.finalize_stream = finalize
        services.trainer.abort_stream = abort
        controller = _controller(services, len(_THREE_SAMPLES), group_mode=group_mode)

        async with asyncio.timeout(5):
            if group_mode:
                for sample in _THREE_SAMPLES:
                    await controller.submit_group(sample)
                await controller.seal_group_input()
                operation = _commit_groups(controller)
            else:
                operation = controller.run_step(_THREE_SAMPLES)

            async with asyncio.TaskGroup() as tasks:
                task = tasks.create_task(operation)
                await first_scored.wait()
                await tail_waiting.wait()
                assert calls == []
                _assert_no_commit(services)
                second_release.set()

                await backward.wait()
                assert calls == [("begin", 0), ("accumulate", 0)]
                assert [[sample for sample, _ in batch] for batch in consumed] == [["s1", "s2"]]
                assert not task.done() and not tail_release.is_set()
                _assert_no_commit(services)

                tail_release.set()
                result = await task
            if group_mode:
                await controller.aclose()

        assert not pending_grad_groups
        if tail_rejected:
            assert result.state is RunState.FAILED and not result.optimizer_updated
            assert calls == [("begin", 0), ("accumulate", 0), ("abort", 0)]
            _assert_no_commit(services)
            return

        assert result.state is RunState.COMMITTED and result.optimizer_updated
        assert result.committed_version == 1
        assert (result.accepted, result.excluded) == (6, 0)
        assert calls == [("begin", 0), ("accumulate", 0), ("accumulate", 0), ("finalize", 0)]
        assert [[sample for sample, _ in batch] for batch in consumed] == [["s1", "s2"], ["s3"]]
        assert services.events.count(("publish", 1)) == 1
        assert services.events.count(("probe", 1)) == 1
        assert len(services.trainer.saved_states) == 1
        assert services.trainer.saved_states[0]["data_cursor"] == 3
        metrics = result.training_metrics
        batch_ids = [[group_id for _, group_id in batch] for batch in consumed]
        assert metrics["stream/early_group_ids"] == batch_ids
        assert len(metrics["stream/early_backward_intervals"]) == 2
        decisions = metrics["stream/adaptive_decisions"]
        assert all(not decision["group_ids"] for decision in decisions if decision["action"] == "wait")
        assert [(d["action"], d["group_ids"]) for d in decisions if d["action"] != "wait"] == [
            ("cold_start", batch_ids[0]),
            ("flush", batch_ids[1]),
        ]

    asyncio.run(scenario())


def test_adaptive_uses_one_whole_update_if_fixed_draw_has_too_few_eligible_groups():
    services = _services({"s1": (1.0, 0.0), "s2": (0.0, 0.0)})
    controller = _controller(services, len(_SAMPLES), group_mode=False)

    async def unexpected_stream(*_args):
        pytest.fail("a single eligible group must not open the cold-start stream")

    services.trainer.begin_stream = unexpected_stream
    services.trainer.accumulate_stream = unexpected_stream
    services.trainer.finalize_stream = unexpected_stream
    result = asyncio.run(controller.run_step(_SAMPLES))

    assert result.state is RunState.COMMITTED and result.optimizer_updated
    assert (result.accepted, result.excluded) == (2, 2)
    assert len(services.trainer.received_groups) == 1
    group, = services.trainer.received_groups[0]
    assert group.sample_id == "s1"
    assert services.events.count(("publish", 1)) == 1
    assert services.trainer.saved_states[0]["data_cursor"] == 2
    assert "stream/early_group_ids" not in result.training_metrics
    assert "stream/early_backward_intervals" not in result.training_metrics
    decisions = result.training_metrics["stream/adaptive_decisions"]
    assert [(d["action"], d["group_ids"]) for d in decisions] == [("whole", [group.group_id])]


@pytest.mark.parametrize("group_mode", [False, True], ids=["sync", "async-group"])
def test_adaptive_empty_commit_saves_cursor_without_opening_a_stream_or_publishing(group_mode):
    async def scenario():
        services = _services(_ZERO_VARIANCE_REWARDS)
        controller = _controller(services, len(_SAMPLES), group_mode=group_mode)

        async def unexpected_stream(*_args):
            pytest.fail("an empty commit must not open a training stream")

        services.trainer.begin_stream = unexpected_stream
        services.trainer.accumulate_stream = unexpected_stream
        services.trainer.finalize_stream = unexpected_stream
        async with asyncio.timeout(5):
            if group_mode:
                # Exhaust the rejection budget. Sealing a short draw instead
                # would fail with input exhausted and would not commit a cursor.
                draw = _SAMPLES * 2
                for sample in draw:
                    await controller.submit_group(sample)
                try:
                    result = await _commit_groups(controller)
                finally:
                    await controller.aclose()
            else:
                draw = _SAMPLES
                result = await controller.run_step(draw)

        assert result.state is RunState.COMMITTED and not result.optimizer_updated
        assert result.committed_version == 0
        assert (result.accepted, result.excluded) == (0, 2 * len(draw))
        assert services.trainer.received_groups == []
        assert len(services.trainer.saved_states) == 1
        assert services.trainer.saved_states[0]["data_cursor"] == len(draw)
        assert not any(event[0] in {"publish", "verify", "probe"} for event in services.events)
        assert not (result.training_metrics or {}).get("stream/adaptive_decisions")

    asyncio.run(scenario())


def test_adaptive_rejects_async_group_ready_window():
    with pytest.raises(ValidationError, match="ready_window"):
        _make_config(
            schedule=_GROUP_SCHEDULE,
            environment=_environment(dataset_mode="stream"),
            stream_training=StreamTrainingConfig(dispatch="adaptive", ready_window=2),
        )


def test_adaptive_rejects_colocated_gpus():
    with pytest.raises(ValidationError, match="requires disjoint GPUs"):
        _make_config(resources=ColocatedGPUConfig(gpus=2), stream_training=_ADAPTIVE)


@pytest.mark.parametrize("diagnostics", [{"block_metrics": True}, {"logprob_ulp": True}])
def test_adaptive_rejects_incompatible_diagnostics(diagnostics):
    config = _make_config()
    with pytest.raises(ValidationError, match="stream_training requires train.logging.rl"):
        _make_config(
            train=config.train.model_copy(update={"logging": {"rl": diagnostics}}),
            stream_training=_ADAPTIVE,
        )
