"""Contracts for the pure per-session environment lifecycle service.

``EnvironmentSessionService`` owns one independent ``MessageEnv`` per session
ID behind a registry and per-session locks. Environment failures travel as
``EnvRemoteError`` values — never as raised remote types — and the structured
``rl_env`` lifecycle events are the Task 3 evidence source. Construction
configures the worker logger through the shared
:func:`~titaninfra.rl.services.worker_logging.configure_worker_logging` seam
(``rl_env ready`` fires exactly once per construction); under pytest the root
capture handler already exists, so these tests capture events with ``caplog``
and the clean-process handler behavior is pinned in a subprocess.

RED until ``titaninfra.rl.services.environment`` lands: the module import
lives inside the ``_service`` helper so every test fails as a missing-module
failure instead of a collection error.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from titaninfra.rl.environments.message import EnvInit, EnvStep
from titaninfra.rl.types import Sample

_LOGGER_NAME = "titaninfra.rl.services.environment"
_SERVICE_SOURCE = (
    Path(__file__).resolve().parents[2] / "titaninfra" / "rl" / "services" / "environment.py"
)


def _sample(sample_id="sample-1"):
    return Sample(
        sample_id=sample_id,
        messages=({"role": "user", "content": "hi"},),
    )


def _assistant(content):
    return {"role": "assistant", "content": content}


def _service(**env_kwargs):
    from titaninfra.rl.services.environment import EnvironmentSessionService

    factory = _Factory(**env_kwargs)
    return EnvironmentSessionService(factory), factory


def _remote_error():
    from titaninfra.rl.environments.actor import EnvRemoteError

    return EnvRemoteError


def _info_events(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _LOGGER_NAME and record.levelno == logging.INFO
    ]


class _RecordingEnv:
    """Small real MessageEnv double with an idempotent close counter."""

    def __init__(self, *, init_error=None, step_error=None, close_error=None):
        self.init_error = init_error
        self.step_error = step_error
        self.close_error = close_error
        self.init_gate = None
        self.step_gate = None
        self.init_calls = []
        self.step_calls = []
        self.close_calls = 0

    async def init(self, env_input):
        self.init_calls.append(env_input)
        if self.init_gate is not None:
            await self.init_gate.wait()
        if self.init_error is not None:
            raise self.init_error
        return EnvInit(messages=env_input.messages)

    async def step(self, assistant_message):
        self.step_calls.append(assistant_message)
        if self.step_gate is not None:
            await self.step_gate.wait()
        if self.step_error is not None:
            raise self.step_error
        return EnvStep(done=False)

    async def close(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class _Factory:
    """Fresh ``_RecordingEnv`` per session, with an optional create hook."""

    def __init__(self, **env_kwargs):
        self.env_kwargs = dict(env_kwargs)
        self.on_create = None
        self.envs = []

    def __call__(self):
        env = _RecordingEnv(**self.env_kwargs)
        if self.on_create is not None:
            self.on_create(env)
        self.envs.append(env)
        return env


def test_service_construction_emits_ready_once(caplog):
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        _service()
    assert _info_events(caplog) == [f"rl_env ready pid={os.getpid()}"]


def test_start_step_close_lifecycle_return_values_and_events(caplog):
    async def exercise():
        service, factory = _service()
        init = await service.start_session("req-1", _sample())
        assert isinstance(init, EnvInit)
        assert init.messages == _sample().messages
        first = await service.step_session("req-1", _assistant("a1"))
        assert isinstance(first, EnvStep)
        assert first.done is False
        second = await service.step_session("req-1", _assistant("a2"))
        assert isinstance(second, EnvStep)
        assert await service.close_session("req-1") is None
        return factory

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        factory = asyncio.run(exercise())

    assert len(factory.envs) == 1
    env = factory.envs[0]
    assert env.init_calls == [_sample()]
    assert env.step_calls == [_assistant("a1"), _assistant("a2")]
    assert env.close_calls == 1
    pid = os.getpid()
    assert _info_events(caplog) == [
        f"rl_env ready pid={pid}",
        f"rl_env started session=req-1 pid={pid}",
        f"rl_env stepped session=req-1 step=0 pid={pid}",
        f"rl_env stepped session=req-1 step=1 pid={pid}",
        f"rl_env closed session=req-1 steps=2 pid={pid}",
    ]


def test_duplicate_start_is_an_error_and_constructs_no_second_env():
    async def exercise():
        service, factory = _service()
        assert isinstance(await service.start_session("req-1", _sample()), EnvInit)

        duplicate = await service.start_session("req-1", _sample())
        assert isinstance(duplicate, _remote_error())
        assert duplicate.kind == "value_error"
        assert duplicate.type_name == "ValueError"
        assert "req-1" in duplicate.message
        assert len(factory.envs) == 1

        # The original session is untouched and keeps working.
        assert isinstance(await service.step_session("req-1", _assistant("a1")), EnvStep)
        assert await service.close_session("req-1") is None

    asyncio.run(exercise())


def test_duplicate_start_while_init_is_in_flight_is_rejected():
    async def exercise():
        service, factory = _service()
        gate = asyncio.Event()
        factory.on_create = lambda env: setattr(env, "init_gate", gate)

        first = asyncio.create_task(service.start_session("req-1", _sample()))
        while not factory.envs:
            await asyncio.sleep(0)
        duplicate = await asyncio.wait_for(
            service.start_session("req-1", _sample()), timeout=5
        )
        assert isinstance(duplicate, _remote_error())
        assert duplicate.kind == "value_error"
        gate.set()
        assert isinstance(await first, EnvInit)
        assert len(factory.envs) == 1

    asyncio.run(exercise())


def test_unknown_step_and_step_after_close_are_errors(caplog):
    async def exercise():
        service, factory = _service()
        unknown = await service.step_session("req-x", _assistant("a1"))
        assert isinstance(unknown, _remote_error())
        assert unknown.kind == "value_error"
        assert "req-x" in unknown.message

        await service.start_session("req-1", _sample())
        assert isinstance(await service.step_session("req-1", _assistant("a1")), EnvStep)
        assert await service.close_session("req-1") is None

        after_close = await service.step_session("req-1", _assistant("a2"))
        assert isinstance(after_close, _remote_error())
        assert after_close.kind == "value_error"
        # Neither error ever reached the environment.
        assert factory.envs[0].step_calls == [_assistant("a1")]

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    pid = os.getpid()
    assert _info_events(caplog) == [
        f"rl_env ready pid={pid}",
        f"rl_env started session=req-1 pid={pid}",
        f"rl_env stepped session=req-1 step=0 pid={pid}",
        f"rl_env closed session=req-1 steps=1 pid={pid}",
    ]


def test_unknown_close_is_an_idempotent_noop(caplog):
    async def exercise():
        service, factory = _service()
        assert await service.close_session("req-x") is None
        assert factory.envs == []

        await service.start_session("req-1", _sample())
        assert await service.close_session("req-1") is None
        # A repeated close is a no-op and never re-closes the environment.
        assert await service.close_session("req-1") is None
        assert factory.envs[0].close_calls == 1

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    pid = os.getpid()
    assert _info_events(caplog) == [
        f"rl_env ready pid={pid}",
        f"rl_env started session=req-1 pid={pid}",
        f"rl_env closed session=req-1 steps=0 pid={pid}",
    ]


def test_init_value_error_closes_the_partial_env_once_and_registers_nothing():
    async def exercise():
        service, factory = _service(init_error=ValueError("bad sample"))
        result = await service.start_session("req-1", _sample())
        assert isinstance(result, _remote_error())
        assert result.kind == "value_error"
        assert result.type_name == "ValueError"
        assert result.message == "bad sample"

        env = factory.envs[0]
        assert env.close_calls == 1
        # Nothing was registered: step is unknown and close is a no-op.
        assert isinstance(await service.step_session("req-1", _assistant("a1")), _remote_error())
        assert await service.close_session("req-1") is None
        assert env.close_calls == 1

        # The failed start left no placeholder: the ID can start again.
        factory.env_kwargs = {}
        assert isinstance(await service.start_session("req-1", _sample()), EnvInit)

    asyncio.run(exercise())


def test_init_generic_error_uses_the_error_envelope_kind():
    async def exercise():
        service, factory = _service(init_error=RuntimeError("factory state broken"))
        result = await service.start_session("req-1", _sample())
        assert isinstance(result, _remote_error())
        assert result.kind == "error"
        assert result.type_name == "RuntimeError"
        assert result.message == "factory state broken"
        assert factory.envs[0].close_calls == 1

    asyncio.run(exercise())


def test_init_failure_cleanup_close_error_is_logged_and_never_masks(caplog):
    async def exercise():
        service, factory = _service(
            init_error=ValueError("bad sample"),
            close_error=RuntimeError("stuck close"),
        )
        result = await service.start_session("req-1", _sample())
        assert isinstance(result, _remote_error())
        # The init error is the reported failure, not the cleanup error.
        assert result.kind == "value_error"
        assert result.message == "bad sample"
        assert factory.envs[0].close_calls == 1

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "req-1" in errors[0].getMessage()


def test_cancelled_init_closes_the_partial_env_once_and_propagates(caplog):
    async def exercise():
        service, factory = _service()
        gate = asyncio.Event()
        factory.on_create = lambda env: setattr(env, "init_gate", gate)

        task = asyncio.create_task(service.start_session("req-1", _sample()))
        while not factory.envs:
            await asyncio.sleep(0)
        task.cancel()
        # The original cancellation propagates; it is never enveloped.
        with pytest.raises(asyncio.CancelledError):
            await task

        env = factory.envs[0]
        # The partially created env was closed exactly once as best-effort
        # cleanup, and nothing was registered under the session ID.
        assert env.close_calls == 1
        assert await service.close_session("req-1") is None
        assert env.close_calls == 1

        # The placeholder was discarded: the same ID can start again.
        factory.on_create = None
        assert isinstance(await service.start_session("req-1", _sample()), EnvInit)
        assert await service.close_session("req-1") is None

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    pid = os.getpid()
    # No started/stepped/closed lifecycle events fire for the cancelled start.
    assert _info_events(caplog) == [
        f"rl_env ready pid={pid}",
        f"rl_env started session=req-1 pid={pid}",
        f"rl_env closed session=req-1 steps=0 pid={pid}",
    ]


def test_cancelled_init_cleanup_close_error_is_logged_and_never_masks_the_cancellation(caplog):
    async def exercise():
        service, factory = _service(close_error=RuntimeError("stuck close"))
        gate = asyncio.Event()
        factory.on_create = lambda env: setattr(env, "init_gate", gate)

        task = asyncio.create_task(service.start_session("req-1", _sample()))
        while not factory.envs:
            await asyncio.sleep(0)
        task.cancel()
        # The cleanup failure is logged; the cancellation still propagates
        # unchanged instead of being replaced by the close error.
        with pytest.raises(asyncio.CancelledError):
            await task
        assert factory.envs[0].close_calls == 1

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "req-1" in errors[0].getMessage()


def test_step_errors_use_envelopes_log_before_delegating_and_keep_the_session(caplog):
    async def exercise():
        service, factory = _service(step_error=ValueError("bad transition"))
        await service.start_session("req-1", _sample())
        result = await service.step_session("req-1", _assistant("a1"))
        assert isinstance(result, _remote_error())
        assert result.kind == "value_error"
        assert result.message == "bad transition"
        # The session is preserved so the runner's cleanup close still lands.
        assert await service.close_session("req-1") is None
        assert factory.envs[0].close_calls == 1

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    pid = os.getpid()
    # The zero-based step event precedes the delegation, so the failed step
    # is counted in the final closed event.
    assert _info_events(caplog) == [
        f"rl_env ready pid={pid}",
        f"rl_env started session=req-1 pid={pid}",
        f"rl_env stepped session=req-1 step=0 pid={pid}",
        f"rl_env closed session=req-1 steps=1 pid={pid}",
    ]


def test_step_generic_error_uses_the_error_envelope_kind():
    async def exercise():
        service, factory = _service(step_error=RuntimeError("tool blew up"))
        await service.start_session("req-1", _sample())
        result = await service.step_session("req-1", _assistant("a1"))
        assert isinstance(result, _remote_error())
        assert result.kind == "error"
        assert result.type_name == "RuntimeError"
        assert result.message == "tool blew up"

    asyncio.run(exercise())


def test_two_sessions_have_independent_environments_and_counters(caplog):
    async def exercise():
        service, factory = _service()
        await service.start_session("req-a", _sample("sample-a"))
        await service.start_session("req-b", _sample("sample-b"))
        assert len(factory.envs) == 2
        assert factory.envs[0] is not factory.envs[1]

        await service.step_session("req-a", _assistant("a1"))
        await service.step_session("req-b", _assistant("b1"))
        await service.step_session("req-b", _assistant("b2"))
        assert factory.envs[0].step_calls == [_assistant("a1")]
        assert factory.envs[1].step_calls == [_assistant("b1"), _assistant("b2")]

        await service.close_session("req-a")
        await service.close_session("req-b")

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    pid = os.getpid()
    assert _info_events(caplog) == [
        f"rl_env ready pid={pid}",
        f"rl_env started session=req-a pid={pid}",
        f"rl_env started session=req-b pid={pid}",
        f"rl_env stepped session=req-a step=0 pid={pid}",
        f"rl_env stepped session=req-b step=0 pid={pid}",
        f"rl_env stepped session=req-b step=1 pid={pid}",
        f"rl_env closed session=req-a steps=1 pid={pid}",
        f"rl_env closed session=req-b steps=2 pid={pid}",
    ]


def test_per_session_lock_serializes_steps():
    async def exercise():
        service, factory = _service()
        gate = asyncio.Event()
        factory.on_create = lambda env: setattr(env, "step_gate", gate)
        await service.start_session("req-1", _sample())
        env = factory.envs[0]

        first = asyncio.create_task(service.step_session("req-1", _assistant("a1")))
        while not env.step_calls:
            await asyncio.sleep(0)
        second = asyncio.create_task(service.step_session("req-1", _assistant("a2")))
        await asyncio.sleep(0.05)
        # The second step waits on the session lock instead of interleaving.
        assert env.step_calls == [_assistant("a1")]
        gate.set()
        first_result, second_result = await asyncio.gather(first, second)
        assert isinstance(first_result, EnvStep)
        assert isinstance(second_result, EnvStep)
        assert env.step_calls == [_assistant("a1"), _assistant("a2")]

    asyncio.run(exercise())


def test_close_waits_for_a_running_step_and_survives_its_cancellation():
    async def exercise():
        service, factory = _service()
        gate = asyncio.Event()
        factory.on_create = lambda env: setattr(env, "step_gate", gate)
        await service.start_session("req-1", _sample())
        env = factory.envs[0]

        step_task = asyncio.create_task(service.step_session("req-1", _assistant("a1")))
        while not env.step_calls:
            await asyncio.sleep(0)
        close_task = asyncio.create_task(service.close_session("req-1"))
        await asyncio.sleep(0.05)
        # Close cannot interleave the in-flight step.
        assert env.close_calls == 0

        # Cancelling the rollout-side step await releases the lock; the
        # pending close then completes exactly once.
        step_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await step_task
        assert await asyncio.wait_for(close_task, timeout=5) is None
        assert env.close_calls == 1
        assert await service.close_session("req-1") is None
        assert env.close_calls == 1

    asyncio.run(exercise())


def test_step_revalidates_the_session_inside_the_lock(caplog):
    async def exercise():
        service, factory = _service()
        await service.start_session("req-1", _sample())
        state = service._sessions["req-1"]
        real_lock = state.lock

        class _ClosingLock:
            """Proxy lock whose acquisition races a completed close.

            ``close_session`` pops the session from the registry before it
            waits on the session lock, so a step that already holds the state
            can observe the removal only after entering the lock.
            """

            async def __aenter__(self):
                service._sessions.pop("req-1", None)
                return await real_lock.__aenter__()

            async def __aexit__(self, *args):
                return await real_lock.__aexit__(*args)

        state.lock = _ClosingLock()
        result = await service.step_session("req-1", _assistant("a1"))
        assert isinstance(result, _remote_error())
        assert result.kind == "value_error"
        assert result.type_name == "ValueError"
        assert result.message == "unknown environment session 'req-1'"
        # The stale step never touched the environment or the counter.
        assert factory.envs[0].step_calls == []
        assert state.steps == 0
        # The ID stays unknown for a follow-up step.
        follow_up = await service.step_session("req-1", _assistant("a2"))
        assert isinstance(follow_up, _remote_error())
        assert follow_up.kind == "value_error"

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    pid = os.getpid()
    # No stepped event was emitted for the session removed before the lock.
    assert _info_events(caplog) == [
        f"rl_env ready pid={pid}",
        f"rl_env started session=req-1 pid={pid}",
    ]


def test_close_error_uses_the_envelope_and_still_removes_the_session(caplog):
    async def exercise():
        service, factory = _service(close_error=ValueError("close blew up"))
        await service.start_session("req-1", _sample())
        result = await service.close_session("req-1")
        assert isinstance(result, _remote_error())
        assert result.kind == "value_error"
        assert result.message == "close blew up"
        # Removed before the close ran: the ID is now unknown.
        assert await service.close_session("req-1") is None
        assert isinstance(await service.step_session("req-1", _assistant("a1")), _remote_error())
        assert factory.envs[0].close_calls == 1

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    pid = os.getpid()
    # No closed event is emitted for a close that failed.
    assert _info_events(caplog) == [
        f"rl_env ready pid={pid}",
        f"rl_env started session=req-1 pid={pid}",
    ]


def test_close_all_sessions_logs_failures_and_clears_everything(caplog):
    async def exercise():
        service, factory = _service()
        await service.start_session("req-a", _sample("sample-a"))
        await service.start_session("req-b", _sample("sample-b"))
        # The first registered session fails its close; cleanup must still
        # reach the second session.
        factory.envs[0].close_error = RuntimeError("stuck")

        removed = await service.close_all_sessions()
        assert removed == 2
        assert [env.close_calls for env in factory.envs] == [1, 1]

        # The registry is empty: closes are no-ops and steps are unknown.
        assert await service.close_session("req-a") is None
        assert isinstance(await service.step_session("req-b", _assistant("b1")), _remote_error())
        # A repeated teardown finds nothing and reports zero.
        assert await service.close_all_sessions() == 0

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    pid = os.getpid()
    assert _info_events(caplog) == [
        f"rl_env ready pid={pid}",
        f"rl_env started session=req-a pid={pid}",
        f"rl_env started session=req-b pid={pid}",
        f"rl_env closed_all remaining=2 pid={pid}",
        f"rl_env closed_all remaining=0 pid={pid}",
    ]
    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "req-a" in errors[0].getMessage()


def test_close_all_sessions_on_an_empty_registry_reports_zero(caplog):
    async def exercise():
        service, factory = _service()
        assert await service.close_all_sessions() == 0
        assert factory.envs == []

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        asyncio.run(exercise())
    pid = os.getpid()
    assert _info_events(caplog) == [
        f"rl_env ready pid={pid}",
        f"rl_env closed_all remaining=0 pid={pid}",
    ]


def test_service_module_has_no_backend_imports():
    tree = ast.parse(_SERVICE_SOURCE.read_text(encoding="utf-8"), filename=str(_SERVICE_SOURCE))
    banned = {"monarch", "torchstore", "verl", "vllm", "torch"}
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            violations.extend(
                alias.name for alias in node.names if alias.name.split(".")[0] in banned
            )
        elif isinstance(node, ast.ImportFrom) and not node.level:
            if node.module.split(".")[0] in banned:
                violations.append(node.module)
    assert violations == []


def test_service_construction_configures_worker_logging_once_in_a_clean_process():
    # An environment worker is a fresh process with no logging setup: simulate
    # it in a clean subprocess (under pytest the root logger always carries the
    # capture handler, so this path is only reachable out of process). Two
    # service constructions must still leave exactly one handler, and every
    # ready line must be emitted exactly once in the bare-message shape.
    root = Path(__file__).resolve().parents[2]
    code = (
        "import logging\n"
        "from titaninfra.rl.services import environment\n"
        "environment.EnvironmentSessionService(lambda: None)\n"
        "environment.EnvironmentSessionService(lambda: None)\n"
        "assert environment.logger.level == logging.INFO\n"
        "assert len(environment.logger.handlers) == 1\n"
        "assert environment.logger.propagate is False\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    # Exactly one ready line per construction, in the exact bare-message
    # bytes; the second construction added no duplicate handler, so nothing
    # is written twice.
    ready_lines = [line for line in result.stderr.splitlines() if "rl_env" in line]
    assert len(ready_lines) == 2
    assert all(re.fullmatch(r"rl_env ready pid=\d+", line) for line in ready_lines)


def test_service_construction_leaves_existing_handler_paths_untouched(caplog):
    # With a handler already present (here: pytest's root capture handler,
    # standing in for any application-configured root) construction must add
    # nothing and leave propagation alone, so caplog keeps working.
    from titaninfra.rl.services import environment

    logger = environment.logger
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        before_handlers = list(logger.handlers)
        before_propagate = logger.propagate
        _service()
        assert logger.handlers == before_handlers
        assert logger.propagate is before_propagate
    pid = os.getpid()
    assert _info_events(caplog) == [f"rl_env ready pid={pid}"]
