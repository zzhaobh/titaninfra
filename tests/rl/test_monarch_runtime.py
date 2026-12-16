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


def test_stop_caps_long_shutdown_budget_even_when_cancellation_is_slow(monkeypatch):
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
                monarch.stop_meshes([mesh], deadline=asyncio.get_running_loop().time() + 120), 1
            )
            assert len(failures) == 1 and isinstance(failures[0][1], TimeoutError)
        finally:
            release.set()

    monkeypatch.setattr(monarch, "_MESH_STOP_TIMEOUT_SECONDS", 0.05)
    asyncio.run(run())
