import asyncio

import pytest

from tests.rl.test_pipelined_controller import _SAMPLES, _ZERO_VARIANCE_REWARDS, _controller, _run, _services
from titaninfra.config import AsyncConfig
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.scheduling.async_controller import AsyncController, AsyncDrainError
from titaninfra.rl.scheduling.controller import ControllerStateError, RunState


def make(s, state=None, **kwargs):
    algo = _controller(s)._algorithm.model_copy(update={"off_policy_correction": "ppo_clip"})
    return AsyncController(s.rollout, s.trainer, s.generator, algo, initial_state=state, config=AsyncConfig(**kwargs))


@pytest.mark.parametrize("window", [2, 3])
def test_overlap_and_barrier(window):
    async def scenario():
        s = _services()
        c = make(s, window_size=window)
        entered = asyncio.Event()
        release = asyncio.Event()
        original = s.rollout.run_group

        async def delayed(sample, gid, *args):
            if gid == "g2-0":
                entered.set()
                await release.wait()
            result = await original(sample, gid, *args)
            s.events.append(("done", gid))
            return result

        s.rollout.run_group = delayed
        s.trainer.train_entered = asyncio.Event()
        assert await c.submit_step(_SAMPLES) == 1
        assert await c.submit_step(_SAMPLES) == 2
        with pytest.raises(ControllerStateError):
            await c.submit_step(_SAMPLES)
        task = asyncio.create_task(c.commit_next())
        await entered.wait()
        await s.trainer.train_entered.wait()
        assert not task.done() and not any(e[0] == "pause" for e in s.events)
        release.set()
        assert (await task).policy_age == 0
        assert s.events.index(("done", "g2-1")) < s.events.index(("pause", "wait", True))
        saved = s.trainer.saved_states[0]
        assert saved["async_state"] == {
            "committed_batch_serial": 1,
            "in_flight": [{"batch_serial": 2, "behavior_version": 0, "sample_ids": ["s1", "s2"]}],
        }
        assert saved["step_serial"] == 1 and saved["data_cursor"] == 2
        await c.submit_step(_SAMPLES)
        assert (await c.commit_next()).policy_age == 1
        assert (await c.commit_next()).policy_age == 1
        await c.aclose()
        fresh = _services()
        restored = make(fresh, saved)
        assert restored.interrupted == saved["async_state"]["in_flight"] and restored.in_flight_count == 0
        assert await restored.submit_step(_SAMPLES) == 2
        assert (await restored.commit_next()).policy_age == 0
        assert fresh.trainer.saved_states[0]["data_cursor"] == 4
        await restored.aclose()

    _run(scenario())


@pytest.mark.parametrize("policy", ["drop", "correct"])
def test_stale(policy):
    async def scenario():
        s = _services()
        c = make(s, window_size=3, stale_policy=policy)
        for _ in range(3):
            await c.submit_step(_SAMPLES)
        results = [await c.commit_next() for _ in range(3)]
        assert [r.policy_age for r in results] == [0, 1, 2]
        last = results[-1]
        assert last.state is RunState.COMMITTED and last.accepted + last.excluded + last.pending == 4
        assert last.optimizer_updated == (policy == "correct")
        assert len(s.trainer.received_groups) == (2 if policy == "drop" else 3)
        if policy == "drop":
            assert last.dropped_stale and last.excluded == 4
            assert last.training_metrics == {"async/dropped_stale_batches": 1, "async/dropped_stale_rollouts": 4}
            assert s.trainer.saved_states[-1]["totals"] == dict(accepted=8, excluded=4, pending=0)
            assert ("save_checkpoint_start", 3, 2, False) in s.events
        await c.submit_step(_SAMPLES)
        assert (await c.commit_next()).optimizer_updated
        await c.aclose()

    _run(scenario())


def test_empty_timeout_close():
    async def scenario():
        s = _services(_ZERO_VARIANCE_REWARDS)
        c = make(s, max_policy_age=0)
        s.rollout.gate = asyncio.Event()
        await c.submit_step(_SAMPLES)
        with pytest.raises(ControllerStateError):
            await c.submit_step(_SAMPLES)
        assert await c.commit_next(timeout=0) is None
        s.rollout.gate.set()
        assert not (await c.commit_next()).optimizer_updated
        s.rollout.gate.clear()
        await c.submit_step(_SAMPLES)
        await c.aclose()
        await c.aclose()
        assert not c.in_flight_count

    _run(scenario())


def test_drain_failure_cancels_remaining():
    async def scenario():
        s = _services()
        c = make(s, window_size=3, max_policy_age=2)
        s.trainer.train_entered = asyncio.Event()
        cancelled = asyncio.Event()
        original = s.rollout.run_group

        async def failing(sample, gid, *args):
            if gid == "g2-0":
                await s.trainer.train_entered.wait()
                raise RuntimeError("broken rollout")
            if gid == "g3-0":
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return await original(sample, gid, *args)

        s.rollout.run_group = failing
        for _ in range(3):
            await c.submit_step(_SAMPLES)
        with pytest.raises(AsyncDrainError, match="broken rollout") as failure:
            await c.commit_next()
        result = failure.value.result
        assert isinstance(failure.value.__cause__, RuntimeError)
        assert result.state is RunState.FAILED and result.trained_version == 1
        assert result.published_version is result.checkpoint_saved is None
        assert result.training_metrics == {"loss": 1.5}
        assert result.committed_version == 0 and not result.optimizer_updated
        assert (result.accepted, result.excluded, result.pending) == (4, 0, 0)
        assert cancelled.is_set() and c.in_flight_count == 0
        assert not any(e[0] == "pause" for e in s.events)
        await c.aclose()

    _run(scenario())


@pytest.mark.parametrize("base", [0, 1], ids=["fresh", "restored"])
def test_drain_failure_journals_the_trained_head_once(tmp_path, base):
    import json
    from collections import defaultdict

    from tests.rl.test_rl_trainer import _FakeRuntime, _make_config, _only_run_dir, _run_trainer, _train

    config = _make_config(tmp_path, schedule=AsyncConfig(), train=_train(tmp_path, steps=base + 2))
    state = dict(
        policy_version=base,
        step_serial=base,
        data_cursor=base * 2,
        totals=dict(accepted=base * 3, excluded=base, pending=0),
    )
    services = _services(defaultdict(lambda: (1.0, 0.0)))
    services.trainer.train_entered = asyncio.Event()
    original = services.rollout.run_group

    async def failing(sample, gid, *args):
        if gid == f"g{base + 2}-0":
            await services.trainer.train_entered.wait()
            raise RuntimeError("next batch unavailable")
        return await original(sample, gid, *args)

    services.rollout.run_group = failing
    controller = AsyncController(
        services.rollout, services.trainer, services.generator, config.algorithm,
        initial_state=state, config=config.schedule,
    )

    class Runtime(_FakeRuntime):
        @property
        def in_flight_count(self):
            return controller.in_flight_count

        def submit_step(self, samples):
            return loop.run(controller.submit_step(samples))

        def commit_next(self, **options):
            return loop.run(asyncio.wait_for(controller.commit_next(**options), timeout=5))

        def aclose(self):
            loop.run(controller.aclose())

    with asyncio.Runner() as loop, pytest.raises(AsyncDrainError, match="next batch unavailable") as failure:
        _run_trainer(config, Runtime([], initial_state=state))

    assert isinstance(failure.value.__cause__, RuntimeError)
    root = _only_run_dir(tmp_path)
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["final_policy_version"] == base
    assert manifest["trained_version"] == base + 1
    assert manifest["published_version"] == manifest["last_durable_checkpoint"] == (base or None)
    assert manifest["totals"] == {"accepted": 4 + base * 3, "excluded": base, "pending": 0}
    assert len(manifest["failures"]) == 1
    step, = manifest["step_results"]
    events = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    event, = [row for row in events if row["event"] == "rl_step"]
    assert event["rl/step_serial"] == step["index"] == base
    assert event["state"] == step["state"] == "failed"
    assert event["admission"] == {"accepted": 4, "excluded": 0, "pending": 0}
    assert event["policy_age"] == step["policy_age"] == 0
    assert event["error"] == step["error"] == manifest["failures"][0]["error"]
    assert event["trained_version"] == step["trained_version"] == base + 1
    assert event["training_metrics"] == step["training_metrics"] == {"loss": 1.5}
    assert "trainer/step" not in event and "published_version" not in event
    assert not any(e[0] in ("pause", "publish", "save_checkpoint_start") for e in services.events)


def test_freeze_before_and_after_update():
    async def scenario():
        s = _services()
        c = make(s)
        before = await c.freeze_step(_SAMPLES)
        assert before.committed_version == 0 and not before.optimizer_updated
        assert before.rollout_metrics is not None
        assert (c._step_serial, c._version, c._data_cursor) == (0, 0, 0)
        assert not s.trainer.received_groups

        await c.submit_step(_SAMPLES)
        await c.submit_step(_SAMPLES)
        assert (await c.commit_next()).optimizer_updated
        after = await c.freeze_step(_SAMPLES, include_groups=True)
        assert after.committed_version == 1 and not after.optimizer_updated
        assert after.rollout_groups and all(r.policy_version == 1 for g in after.rollout_groups for r in g.rollouts)
        assert (c._step_serial, c._version, c._data_cursor, c.in_flight_count) == (2, 1, len(_SAMPLES), 1)
        assert len(s.trainer.received_groups) == 1
        await c.aclose()

    _run(scenario())


def test_freeze_during_commit():
    async def scenario():
        s = _services()
        c = make(s)
        s.trainer.train_entered = asyncio.Event()
        s.trainer.train_gate = asyncio.Event()
        await c.submit_step(_SAMPLES)
        commit = asyncio.create_task(c.commit_next())
        await s.trainer.train_entered.wait()
        try:
            with pytest.raises(ControllerStateError, match="freeze_step cannot run during an async commit"):
                await c.freeze_step(_SAMPLES)
        finally:
            s.trainer.train_gate.set()
            await commit
            await c.aclose()

    _run(scenario())


def test_wrong_version():
    async def scenario():
        s = _services()
        s.rollout.version_override = 8
        c = make(s)
        await c.submit_step(_SAMPLES)
        with pytest.raises(ControllerStateError, match="sibling 0.*policy_version mismatch") as failure:
            await c.commit_next()
        assert isinstance(failure.value.__cause__, RolloutPolicyError)
        assert not s.trainer.received_groups
        with pytest.raises(ControllerStateError):
            await c.submit_step(_SAMPLES)

    _run(scenario())


@pytest.mark.parametrize("saved", [True, False])
def test_async_checkpoint_receipt(saved):
    from unittest.mock import AsyncMock

    async def scenario():
        services = _services()
        services.trainer.save_checkpoint = AsyncMock(return_value=saved)
        controller = make(services, window_size=2)
        await controller.submit_step(_SAMPLES)
        result = await controller.commit_next()
        assert result.checkpoint_saved is saved
        assert result.trained_version == result.committed_version == 1
        await controller.aclose()

    _run(scenario())
