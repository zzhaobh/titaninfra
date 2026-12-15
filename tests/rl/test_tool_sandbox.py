import asyncio
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from titaninfra.rl.environments import (
    LocalToolEnv,
    SandboxExecutionError,
    SubprocessToolSandbox,
    ToolCallError,
)
from titaninfra.rl.types import RolloutStatus, Sample


def _tool(args):
    mode = args.get("mode")
    if mode == "reject":
        raise ToolCallError("division by zero")
    if mode == "fail":
        raise ValueError("broken")
    if mode == "loop":
        Path(args["path"]).write_text(str(os.getpid()))
        while True:
            time.sleep(0.1)
    if mode == "allocate":
        return str(len(bytearray(256 << 20)))
    return args["value"]


def test_path_and_context():
    with SubprocessToolSandbox(f"{__name__}:_tool") as sandbox:
        assert sandbox({"value": "42"}) == "42"
    sandbox.close()
    with pytest.raises(RuntimeError, match="^sandbox is closed$"):
        sandbox({})


def test_rejection():
    with SubprocessToolSandbox(_tool) as sandbox, pytest.raises(ToolCallError, match="^division by zero$"):
        sandbox({"mode": "reject"})


@pytest.mark.parametrize("mode,status", [("reject", RolloutStatus.ERROR_PARSE), ("fail", None)])
def test_local_tool_env(mode, status):
    async def run(sandbox):
        env = LocalToolEnv("test", sandbox)
        await env.init(Sample("s", ({"role": "user", "content": "test"},)))
        message = {"content": '{{"name":"test","arguments":{{"mode":"{}"}}}}'.format(mode)}
        try:
            if status is None:
                with pytest.raises(SandboxExecutionError, match="tool_error") as error:
                    await env.step(message)
                assert not isinstance(error.value, ToolCallError)
            else:
                step = await env.step(message)
                assert step.done and step.status == status
        finally:
            await env.close()

    with SubprocessToolSandbox(_tool) as sandbox:
        asyncio.run(run(sandbox))


def _assert_reaped(path):
    pid = int(path.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    if sys.platform == "linux":
        assert not Path(f"/proc/{pid}").exists()


def test_timeout(tmp_path):
    path = tmp_path / "pid"
    timeout = 0.75 if sys.platform == "linux" else 4.0
    with SubprocessToolSandbox(_tool, timeout_seconds=timeout) as sandbox:
        with pytest.raises(SandboxExecutionError, match="timeout"):
            sandbox({"mode": "loop", "path": str(path)})
        _assert_reaped(path)


def test_cancel(tmp_path):
    path = tmp_path / "pid"
    with ThreadPoolExecutor(1) as pool, SubprocessToolSandbox(_tool) as sandbox:
        job = pool.submit(sandbox, {"mode": "loop", "path": str(path)})
        deadline = time.monotonic() + 6
        while not (path.exists() and path.stat().st_size):
            assert not job.done() and time.monotonic() < deadline
            time.sleep(0.01)
        sandbox.close()
        _assert_reaped(path)
        with pytest.raises(SandboxExecutionError, match="cancel"):
            job.result(timeout=1)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux RLIMIT_AS")
def test_memory_limit():
    with SubprocessToolSandbox(_tool, max_memory_bytes=64 << 20) as sandbox:
        with pytest.raises(SandboxExecutionError, match="resource_limit"):
            sandbox({"mode": "allocate"})


@pytest.mark.parametrize("value", [42, "éé", float("nan"), {1: "bad key"}])
def test_protocol(value):
    with SubprocessToolSandbox(_tool, max_output_bytes=3) as sandbox:
        with pytest.raises(SandboxExecutionError, match="protocol_error"):
            sandbox({"value": value})


@pytest.mark.parametrize(
    "key", ["max_memory_bytes", "max_cpu_seconds", "max_processes", "max_output_bytes", "timeout_seconds"]
)
@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf"), "1"])
def test_invalid_limits(key, value):
    with pytest.raises(ValueError, match=key):
        SubprocessToolSandbox(_tool, **{key: value})


def test_unpicklable():
    with pytest.raises(TypeError):
        SubprocessToolSandbox(lambda _: "ok")
