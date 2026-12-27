import asyncio
import inspect
import os
from types import SimpleNamespace

import psutil
import pytest

from titaninfra.rl.runtime.actors import GeneratorActor, VLLMServerProcess, VLLMServerProcessError
from titaninfra.rl.services.generator_pool import GeneratorPool


def _hibernate(actor):
    endpoint = inspect.getattr_static(type(actor), "hibernate")
    return inspect.unwrap(getattr(endpoint, "_method", endpoint))(actor)


class _Core:
    def __init__(self, pid, title="VLLM::EngineCore"):
        self.pid = pid
        self.title = title
        self.state = psutil.STATUS_RUNNING
        self.running = True

    def cmdline(self):
        return [self.title]

    def is_running(self):
        return self.running

    def status(self):
        return self.state


class _Sleep:
    def __init__(self):
        self.entered = asyncio.Event()
        self.finished = asyncio.Event()
        self.release = asyncio.Event()

    async def hibernate(self):
        self.entered.set()
        try:
            await self.release.wait()
        finally:
            self.finished.set()


async def _start_replica(monkeypatch, processes, pid, children):
    parent = SimpleNamespace(pid=pid, returncode=None)
    processes[pid] = children
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(children=lambda: processes[pid]))

    async def spawn(*args, **kwargs):
        return parent

    async def ready(url):
        return True

    server = VLLMServerProcess(["vllm"], port=54321, spawn=spawn, probe=ready)
    await server.start()
    service = _Sleep()
    actor = GeneratorActor(service, server)
    return SimpleNamespace(hibernate=lambda: _hibernate(actor)), parent, service


@pytest.mark.parametrize("exit_kind", ["child_gone", "zombie", "parent_exit", None])
def test_owned_process_exit_during_hibernate(monkeypatch, exit_kind):
    async def run():
        core = _Core(128)
        unrelated = _Core(129, "python")
        replica, parent, service = await _start_replica(monkeypatch, {}, 123, [core, unrelated])
        task = asyncio.create_task(GeneratorPool([replica]).hibernate())
        try:
            await asyncio.wait_for(service.entered.wait(), 2)
            if exit_kind == "child_gone":
                core.running = False
            elif exit_kind == "zombie":
                core.state = psutil.STATUS_ZOMBIE
            elif exit_kind == "parent_exit":
                parent.returncode = -15
            else:
                unrelated.running = False
                await asyncio.sleep(0.6)
                assert not task.done()
                service.release.set()
                await asyncio.wait_for(task, 2)
            if exit_kind:
                with pytest.raises(RuntimeError, match=r"generator-0 hibernate failed") as error:
                    await asyncio.wait_for(task, 2)
                assert isinstance(error.value.__cause__, VLLMServerProcessError)
                assert "pid=" in str(error.value.__cause__)
            assert service.finished.is_set()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_failed_replica_interrupts_sleep_while_healthy_replica_drains(monkeypatch):
    async def run():
        processes = {}
        core = _Core(128, "VLLM::EngineCore_DP0")
        broken, _, broken_service = await _start_replica(monkeypatch, processes, 123, [core])
        healthy, _, healthy_service = await _start_replica(monkeypatch, processes, 124, [_Core(129)])
        task = asyncio.create_task(GeneratorPool([broken, healthy]).hibernate())
        try:
            await asyncio.wait_for(broken_service.entered.wait(), 2)
            await asyncio.wait_for(healthy_service.entered.wait(), 2)
            core.running = False
            await asyncio.wait_for(broken_service.finished.wait(), 2)
            assert not healthy_service.finished.is_set()
            assert not task.done()
            healthy_service.release.set()
            with pytest.raises(RuntimeError, match=r"generator-0 hibernate failed") as error:
                await asyncio.wait_for(task, 2)
            assert isinstance(error.value.__cause__, VLLMServerProcessError)
            assert "EngineCore pid=128" in str(error.value.__cause__)
            assert healthy_service.finished.is_set()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("error", [psutil.AccessDenied(), OSError("procfs unavailable")])
def test_unreadable_engine_status_does_not_interrupt_slow_sleep(error):
    async def run():
        server = VLLMServerProcess(["vllm"], port=54321)
        server._process = SimpleNamespace(pid=123, returncode=None)
        server._pgid = 123

        def unavailable():
            raise error

        server._engine_processes = (SimpleNamespace(pid=129, is_running=unavailable),)
        completed = asyncio.Event()

        async def sleep():
            await asyncio.sleep(0)
            completed.set()

        await server.guard_hibernate(sleep)
        assert completed.is_set()

    asyncio.run(run())


def test_hibernate_cancellation_drains_request():
    async def run():
        server = VLLMServerProcess(["vllm"], port=54321)
        started = asyncio.Event()
        drained = asyncio.Event()

        async def sleep():
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                drained.set()

        task = asyncio.create_task(server.guard_hibernate(sleep))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert drained.is_set()

    asyncio.run(run())
