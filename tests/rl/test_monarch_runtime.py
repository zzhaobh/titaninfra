import asyncio
from types import SimpleNamespace

import pytest

from titaninfra.rl.runtime import monarch


def test_stuck_stop_leaves_sibling_time_to_finish(monkeypatch):
    async def run():
        finished = []

        async def stop():
            await asyncio.sleep(0.01)
            finished.append(True)

        stuck = SimpleNamespace(stop=asyncio.Event().wait)
        healthy = SimpleNamespace(stop=stop)
        deadline = asyncio.get_running_loop().time() + 0.1
        failures = await monarch.stop_meshes([stuck, healthy, healthy], deadline=deadline)
        assert finished == [True]
        assert len(failures) == 1 and failures[0][0] is stuck
        assert isinstance(failures[0][1], TimeoutError)

    monkeypatch.setattr(monarch, "_STOPPED_MESH_IDS", {})
    asyncio.run(asyncio.wait_for(run(), 1))


@pytest.mark.parametrize("existing", [False, True])
def test_trainer_releases_only_its_own_process_group(monkeypatch, existing):
    import inspect

    import torch.distributed as dist

    from titaninfra.rl.runtime.actors import TrainerActor

    events = []
    monkeypatch.setattr(dist, "is_initialized", lambda: existing or bool(events))
    monkeypatch.setattr(dist, "destroy_process_group", lambda: events.append("destroy"))

    async def initialize():
        events.append("initialize")

    async def close():
        events.append("close")

    actor = TrainerActor(SimpleNamespace(initialize=initialize, close=close))
    for method in ("initialize", "close", "close"):
        endpoint = inspect.getattr_static(TrainerActor, method)
        asyncio.run(inspect.unwrap(endpoint._method)(actor))
    assert events == ["initialize", "close"] + ([] if existing else ["destroy"])


def test_stop_uses_original_absolute_deadline_for_every_mesh(monkeypatch):
    async def run():
        clock = asyncio.get_running_loop().time
        deadline = clock() + 90
        observed = []
        bounded = monarch._await_with_deadline

        async def observe(awaitable, actual):
            observed.append(actual)
            return await bounded(awaitable, actual)

        async def stop():
            await asyncio.sleep(0)

        monkeypatch.setattr(monarch, "_STOPPED_MESH_IDS", {})
        monkeypatch.setattr(monarch, "_await_with_deadline", observe)
        meshes = [SimpleNamespace(stop=stop), SimpleNamespace(stop=stop)]
        assert await monarch.stop_meshes(meshes, deadline=deadline) == []
        assert observed == [deadline, deadline]

    asyncio.run(run())


def test_stop_honors_shared_shutdown_deadline_even_when_cancellation_is_slow():
    async def run():
        release = asyncio.Event()

        async def stop():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()

        mesh = SimpleNamespace(stop=stop)
        try:
            failures = await asyncio.wait_for(
                monarch.stop_meshes([mesh], deadline=asyncio.get_running_loop().time() + 0.05), 1
            )
            assert len(failures) == 1 and isinstance(failures[0][1], TimeoutError)
        finally:
            release.set()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["exception", "timeout"])
def test_teardown_closes_generator_replicas_concurrently_in_role_order(caplog, failure, monkeypatch):
    import sys
    from datetime import timedelta

    def get_duration(name):
        assert name == "proc_stop_max_idle"
        if failure == "timeout":
            raise KeyError(name)
        return timedelta(seconds=17.5)

    monkeypatch.setitem(sys.modules, "monarch.config", SimpleNamespace(get_duration=get_duration))

    async def run():
        events = []
        sibling_started = asyncio.Event()

        def actor(close):
            return SimpleNamespace(close=SimpleNamespace(call=close))

        async def record(role):
            events.append(role)

        async def first():
            events.append("generator[0]")
            await sibling_started.wait()
            events.append("generator[0] finished")

        async def second():
            assert events[:3] == ["controller", "rollout", "environment"]
            events.append("generator[1]")
            sibling_started.set()
            if failure == "exception":
                raise RuntimeError("server close failed")
            await asyncio.Event().wait()

        async def close_controller(_deadline):
            await record("controller")

        async def stop_trainer_mesh():
            await record("trainer mesh")
            raise RuntimeError("mesh stop failed")

        runtime = SimpleNamespace(
            _plan=SimpleNamespace(enabled=False),
            _serving_health=None,
            _rollout_actors=[actor(lambda: record("rollout"))],
            _environment_actor=actor(lambda: record("environment")),
            _generator_actors=[actor(first), actor(second)],
            _trainer_actor=actor(lambda: record("trainer")),
            _rollout_mesh=None,
            _environment_mesh=None,
            _generator_meshes=[],
            _trainer_mesh=SimpleNamespace(stop=stop_trainer_mesh),
            _close_controller=close_controller,
        )
        runtime._close_actors = lambda deadline: monarch.MonarchRuntime._close_actors(runtime, deadline)
        await monarch.MonarchRuntime._teardown_async(runtime, 0.1)
        assert events[:3] == ["controller", "rollout", "environment"]
        assert set(events[3:5]) == {"generator[0]", "generator[1]"}
        assert events[5:] == ["generator[0] finished", "trainer", "trainer mesh"]

    asyncio.run(run())
    assert "role=generator[1]" in caplog.text
    assert "mesh stop failed (isolated): role=trainer" in caplog.text
    assert "mesh_budget_s=" in caplog.text
    expected = "unavailable" if failure == "timeout" else "17.5"
    assert f"proc_stop_max_idle_s={expected}" in caplog.text
    assert "origin=mesh error_type=RuntimeError" in caplog.text


def test_stop_meshes_distinguishes_backend_timeout_from_driver_deadline():
    async def backend():
        raise TimeoutError("backend stopped")

    async def run():
        stalled = SimpleNamespace(stop=asyncio.Event().wait)
        failed = SimpleNamespace(stop=backend)
        errors = await monarch.stop_meshes([stalled, failed], deadline=asyncio.get_running_loop().time() + 0.05)
        assert len(errors) == 2
        assert isinstance(errors[0][1], monarch._TeardownDeadlineExpired)
        assert type(errors[1][1]) is TimeoutError

    asyncio.run(run())


def test_proc_stop_idle_matches_installed_monarch():
    config = pytest.importorskip("monarch.config")
    expected = config.get_duration("proc_stop_max_idle").total_seconds()
    assert float(monarch._proc_stop_idle_seconds()) == expected
