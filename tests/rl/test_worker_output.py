import asyncio
import json
import logging
import os
import pickle
import subprocess
import sys

import pytest

from tests.conftest import make_test_train_config
from tests.rl.worker_logging_fixture import WorkerFactory
from titaninfra.monitoring.lifecycle import resolve_lifecycle


@pytest.fixture(autouse=True)
def _fake_actor_rank_for_inprocess_tests(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr("monarch.actor.current_rank", lambda: SimpleNamespace(rank=0))


def _identity(tmp_path):
    return resolve_lifecycle(make_test_train_config(dump_folder=str(tmp_path)), inferred_task="rl")


def test_actor_build_failure_has_owned_logs_and_original_exception(tmp_path, monkeypatch):
    from titaninfra.rl.runtime.actors import EnvironmentActor

    identity = _identity(tmp_path)
    error = KeyboardInterrupt("build-primary")

    class Factory:
        run_identity = identity

        def build(self):
            assert list(identity.paths.workers.rglob("run.json"))
            raise error

    with pytest.raises(KeyboardInterrupt) as caught:
        EnvironmentActor(Factory())
    assert caught.value is error
    failures = list(identity.paths.failures.glob("*.json"))
    assert failures and "build-primary" in failures[0].read_text()


def test_worker_text_bare_exact_once_and_external_handlers_unchanged(tmp_path, monkeypatch):
    from titaninfra.monitoring.workers import WorkerLoggingOutput

    identity = _identity(tmp_path)
    logger = logging.getLogger("titaninfra.rl.services.environment")
    old_handlers, propagate, level = list(logger.handlers), logger.propagate, logger.level
    external = logging.NullHandler()
    logger.addHandler(external)
    logger.propagate = False
    try:
        with WorkerLoggingOutput(identity, role="environment", rank=2):
            logger.info("rl_env ready pid=123")
            logger.info("rl_session acquired session=s replica=0")
            logger.info("rl_group assigned group=g1-0 worker=0")
        assert logger.handlers == old_handlers + [external]
        assert logger.propagate is False
        files = list(identity.paths.workers.rglob("*.log"))
        assert len(files) == 1
        assert [line for line in files[0].read_text().splitlines() if line.startswith("rl_")] == [
            "rl_env ready pid=123", "rl_session acquired session=s replica=0", "rl_group assigned group=g1-0 worker=0"]
    finally:
        logger.handlers[:] = old_handlers
        logger.propagate, logger.level = propagate, level


def test_actor_close_failure_primary_and_retry(tmp_path):
    from titaninfra.rl.runtime.actors import EnvironmentActor

    identity = _identity(tmp_path)
    from tests.rl.test_monarch_actors import _call

    actor = EnvironmentActor(WorkerFactory(identity, fail_close=True))
    with pytest.raises(RuntimeError, match="fixture-close-failure"):
        asyncio.run(_call(actor, "close"))
    assert any("fixture-close-failure" in p.read_text() for p in identity.paths.failures.glob("*.json"))
    actor._service.fail_close = False
    asyncio.run(_call(actor, "close"))
    asyncio.run(_call(actor, "close"))


def test_worker_paths_pickle_changed_cwd_no_claim(tmp_path, monkeypatch):
    from titaninfra.monitoring.workers import WorkerLoggingOutput

    identity = pickle.loads(pickle.dumps(_identity(tmp_path)))
    original = identity.paths.attempt_root.stat().st_ino
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("titaninfra.monitoring.lifecycle.resolve_lifecycle", lambda *a, **kw: pytest.fail("worker claim"))
    with WorkerLoggingOutput(identity, role="generator", rank=0, replica_index=3) as output:
        output.server_ownership(pid=1234, pgid=1234, owned=True)
    states = [json.loads(p.read_text()) for p in identity.paths.workers.rglob("run.json")]
    assert len(states) == 1 and states[0]["replica_index"] == 3
    assert states[0]["server"] == {"pid": 1234, "pgid": 1234, "owned": True}
    assert identity.paths.attempt_root.stat().st_ino == original
    assert len(list(identity.paths.attempt_root.parent.glob("attempt-*"))) == 1


def test_real_monarch_cpu_roles_share_attempt_and_capture_remote_failure(tmp_path):
    identity = _identity(tmp_path)
    script = tmp_path / "mesh.py"
    script.write_text('''
import asyncio,json,os,sys
from pathlib import Path
from monarch.actor import this_host
from titaninfra.monitoring.lifecycle import RunIdentity
from titaninfra.rl.runtime.actors import EnvironmentActor,TrainerActor
from tests.rl.worker_logging_fixture import WorkerFactory
identity=RunIdentity.from_json(Path(sys.argv[1]).read_text())
async def main():
 meshes=[]
 try:
  host=this_host()
  for role,cls in [('environment',EnvironmentActor),('trainer',TrainerActor)]:
   mesh=host.spawn_procs(per_host={'workers':2});meshes.append(mesh)
   actors=mesh.spawn(role,cls,WorkerFactory(identity,native_markers=True))
   if role=='trainer':
    await asyncio.wait_for(actors.initialize.call(),20)
   else:
    await asyncio.wait_for(actors.start_session.call('cpu-session',{}),20)
    try:
     await asyncio.wait_for(actors.step_session.call('cpu-session',{}),20)
    except Exception as error:
     assert 'fixture-step-failure' in str(error)
    else:
     raise AssertionError('remote step unexpectedly succeeded')
   await asyncio.wait_for(actors.close.call(),20)
 finally:
  for mesh in reversed(meshes):
   await asyncio.wait_for(mesh.stop(),20)
asyncio.run(asyncio.wait_for(main(),90))
print('MONARCH_CPU_ROLES_PASS')
''')
    identity_file = tmp_path / "identity.json"
    identity_file.write_text(identity.to_json())
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parents[2])
    py_path = os.pathsep.join(p for p in [repo_root, os.environ.get("PYTHONPATH", "")] if p)
    result = subprocess.run([sys.executable, str(script), str(identity_file)],
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "PYTHONPATH": py_path},
                            capture_output=True, text=True, timeout=115)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MONARCH_CPU_ROLES_PASS" in result.stdout
    states = [json.loads(p.read_text()) for p in identity.paths.workers.rglob("run.json")]
    assert len(states) == 4
    assert {s["role"] for s in states} == {"environment", "trainer"}
    assert {s["rank"] for s in states} == {0, 1}
    assert len({s["pid"] for s in states}) == 4
    for state in states:
        native = state['native_console']
        assert native['closed'] and native['forwarding_complete']
        from pathlib import Path

        assert Path(native['stdout']).read_text() == f"NATIVE_ROLE_STDOUT pid={state['pid']}\n"
        assert Path(native['stderr']).read_text().splitlines().count(f"NATIVE_ROLE_STDERR pid={state['pid']}") == 1
        forwarded = result.stdout + result.stderr
        assert forwarded.count(f"NATIVE_ROLE_STDOUT pid={state['pid']}") == 1
        assert forwarded.count(f"NATIVE_ROLE_STDERR pid={state['pid']}") == 1
    assert all(s["run_id"] == identity.run_id and s["attempt"] == identity.attempt for s in states)
    assert len(list(identity.paths.workers.rglob("*.log"))) == 4
    records = [json.loads(line) for p in identity.paths.workers.rglob("*.jsonl") for line in p.read_text().splitlines()]
    assert len(records) == 4
    assert all(r["run_id"] == identity.run_id and r["attempt"] == identity.attempt for r in records)
    assert {r["rank"] for r in records} == {0, 1}
    assert {r["role"] for r in records} == {"environment", "trainer"}
    assert len(list(identity.paths.failures.glob("*.json"))) == 2
    for file in identity.paths.workers.rglob("*.log"):
        lines = file.read_text().splitlines()
        assert lines.count("rl_env closed_all remaining=0") == 1
    assert len(list(identity.paths.attempt_root.parent.glob("attempt-*"))) == 1


def test_runtime_factories_receive_only_picklable_identity(tmp_path, monkeypatch):
    from tests.rl.test_runtime import _actor_environment, _make_config, _make_runtime, _make_seams

    config = _make_config(environment=_actor_environment())
    identity = _identity(tmp_path)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    seams = _make_seams(config)
    runtime = _make_runtime(config, seams, run_identity=identity)
    try:
        for mesh in (seams.trainer_mesh, seams.generator_mesh, seams.rollout_mesh, seams.environment_mesh):
            factory = mesh.spawns[0][2][0]
            assert factory.run_identity is identity
            assert pickle.loads(pickle.dumps(factory)) == factory
        generator = seams.generator_mesh.spawns[0][2][0]
        assert generator.replica_index == 0
    finally:
        runtime.close()


def test_generator_server_cleanup_does_not_mask_start_or_close_primary(tmp_path):
    from types import SimpleNamespace

    from tests.rl.test_monarch_actors import _call
    from titaninfra.rl.runtime.actors import GeneratorActor

    first, second = RuntimeError("service-primary"), OSError("server-secondary")

    async def fail_service():
        raise first

    async def fail_server():
        raise second

    async def ready():
        return None

    actor = GeneratorActor(SimpleNamespace(start=fail_service, close=fail_service),
                           SimpleNamespace(start=ready, close=fail_server))
    for endpoint in ("start", "close"):
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(_call(actor, endpoint))
        assert caught.value is first


def test_worker_cancel_preserves_primary_when_log_close_also_fails(tmp_path, monkeypatch):
    from tests.rl.test_monarch_actors import _call
    from titaninfra.rl.runtime.actors import TrainerActor

    identity = _identity(tmp_path)
    actor = TrainerActor(WorkerFactory(identity))
    primary = asyncio.CancelledError("primary-cancel")

    async def cancelled():
        raise primary

    actor._service.initialize = cancelled
    original = actor._worker_output.close

    def broken_close():
        original()
        raise OSError("secondary-close")

    monkeypatch.setattr(actor._worker_output, "close", broken_close)
    with pytest.raises(asyncio.CancelledError) as caught:
        asyncio.run(_call(actor, "initialize"))
    assert caught.value is primary
    assert any("primary-cancel" in p.read_text() for p in identity.paths.failures.glob("*.json"))


def test_generator_failed_start_keeps_owned_pid_and_original_error(tmp_path):
    from types import SimpleNamespace

    from tests.rl.test_monarch_actors import _call
    from titaninfra.rl.runtime.actors import GeneratorActor

    identity = _identity(tmp_path)
    primary = RuntimeError("generator-born-failure")
    secondary = OSError("server-cleanup-failure")

    async def fail_service():
        raise primary

    async def fail_close():
        raise secondary

    async def ready():
        return None

    server = SimpleNamespace(start=ready, close=fail_close, _process=SimpleNamespace(pid=4321), _pgid=4321)

    class Factory:
        run_identity = identity
        replica_index = 2

        def build(self):
            return SimpleNamespace(start=fail_service), server

    actor = GeneratorActor(Factory())
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_call(actor, "start"))
    assert caught.value is primary
    state = json.loads(next(identity.paths.workers.rglob("run.json")).read_text())
    assert state["server"] == {"pid": 4321, "pgid": 4321, "owned": True}
    assert state["replica_index"] == 2


def test_vllm_readiness_primary_not_masked_by_cleanup(tmp_path, monkeypatch):
    from titaninfra.rl.runtime.actors import VLLMServerProcess

    primary, secondary = RuntimeError("readiness-primary"), OSError("cleanup-secondary")
    server = VLLMServerProcess(("unused",), port=12345)

    async def spawn():
        return object(), 123

    async def fail_ready():
        raise primary

    async def fail_close():
        raise secondary

    monkeypatch.setattr(server, "_spawn", spawn)
    monkeypatch.setattr(server, "_wait_until_ready", fail_ready)
    monkeypatch.setattr(server, "close", fail_close)
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(server.start())
    assert caught.value is primary


def test_worker_exception_formatter_keeps_traceback_stack_and_other_handler(tmp_path):
    import io

    from titaninfra.monitoring.workers import WorkerLoggingOutput

    identity = _identity(tmp_path)
    logger = logging.getLogger("titaninfra.rl.services.environment")
    old_handlers, old_propagate = list(logger.handlers), logger.propagate
    stream = io.StringIO()
    other = logging.StreamHandler(stream)
    other.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers = [other]
    logger.propagate = False
    prefix = "[actor=known] "

    class Prefix(logging.Filter):
        def filter(self, record):
            record.actor_prefix = prefix
            record.msg = prefix + record.msg
            return True

    inject = Prefix()
    logger.addFilter(inject)
    try:
        with WorkerLoggingOutput(identity, role="environment", rank=0):
            try:
                raise ValueError("real-env-close-error")
            except ValueError:
                logger.exception("close failed", stack_info=True)
            logger.info("rl_env closed_all remaining=0")
        text = next(identity.paths.workers.rglob("*.log")).read_text()
        assert "Traceback (most recent call last)" in text and "ValueError: real-env-close-error" in text
        assert "Stack (most recent call last)" in text
        assert "[actor=known] close failed" not in text and "close failed" in text
        assert text.splitlines().count("rl_env closed_all remaining=0") == 1
        assert stream.getvalue().startswith(prefix + "close failed")
        assert "Traceback (most recent call last)" in stream.getvalue()
        assert "Stack (most recent call last)" in stream.getvalue()
        assert logger.handlers == [other]
    finally:
        logger.removeFilter(inject)
        logger.handlers = old_handlers
        logger.propagate = old_propagate
        other.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_service_primary_survives_actual_owned_handler_close_failure(tmp_path, monkeypatch, cancel):
    from tests.rl.test_monarch_actors import _call
    from titaninfra.rl.runtime.actors import TrainerActor

    identity = _identity(tmp_path)
    actor = TrainerActor(WorkerFactory(identity))
    output = actor._worker_output
    primary = asyncio.CancelledError("service-primary-cancel") if cancel else ValueError("service-primary-error")
    secondary = OSError("actual-owned-file-close")
    original_close = output.handler.close

    async def fail():
        raise primary

    def broken_close():
        raise secondary

    actor._service.initialize = fail
    monkeypatch.setattr(output.handler, "close", broken_close)
    try:
        with pytest.raises(type(primary)) as caught:
            asyncio.run(_call(actor, "initialize"))
        assert caught.value is primary
        state = json.loads((output.directory / "run.json").read_text())
        assert state["status"] == ("cancelled" if cancel else "failed")
        failure_file = next(identity.paths.failures.glob("*.json"))
        evidence = json.loads(failure_file.read_text())
        assert evidence["error"] == str(primary)
        assert "in fail" in evidence["traceback"]
        assert evidence["secondary_failures"][0]["error"] == str(secondary)
        assert evidence["secondary_failures"][0]["error_type"] == "OSError"
    finally:
        monkeypatch.setattr(output.handler, "close", original_close)
        output.close()
    assert json.loads(failure_file.read_text())["error"] == str(primary)


def test_worker_final_persist_failure_retry_does_not_reclose_resources(tmp_path, monkeypatch):
    from titaninfra.monitoring.workers import WorkerLoggingOutput

    output = WorkerLoggingOutput(_identity(tmp_path), role="environment", rank=0)
    original_persist = output.persist
    original_handler_close = output.handler.close
    original_structured_close = output.structured.close
    failure = OSError("final-worker-persist")
    calls = []
    failed = False

    def persist():
        nonlocal failed
        if output.state["status"] == "closed" and not failed:
            failed = True
            original_persist()
            raise failure
        return original_persist()

    def handler_close():
        calls.append("file")
        original_handler_close()

    def structured_close():
        calls.append("structured")
        original_structured_close()

    monkeypatch.setattr(output, "persist", persist)
    monkeypatch.setattr(output.handler, "close", handler_close)
    monkeypatch.setattr(output.structured, "close", structured_close)
    with pytest.raises(OSError) as caught:
        output.close()
    assert caught.value is failure
    assert output.resources_closed and not output.closed
    assert json.loads((output.directory / "run.json").read_text())["status"] == "failed"
    evidence = json.loads(next(output.identity.paths.failures.glob("*.json")).read_text())
    assert evidence["error"] == "final-worker-persist"
    assert calls == ["structured", "file"]
    output.close()
    output.close()
    assert output.closed and calls == ["structured", "file"]
    assert json.loads((output.directory / "run.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("reported", ["0.35.0+cu132.local", None])
def test_generator_worker_records_only_verified_server_build(tmp_path, reported):
    from types import SimpleNamespace

    from tests.rl.test_monarch_actors import _call
    from titaninfra.config import ResourceMonitorConfig
    from titaninfra.rl.runtime.actors import GeneratorActor

    identity = _identity(tmp_path)

    async def ready():
        pass

    class Factory:
        run_identity = identity
        replica_index = 2
        monitor_config = ResourceMonitorConfig(enabled=True, vllm_scrape=True)

        def build(self):
            server = SimpleNamespace(
                start=ready, close=ready, _process=SimpleNamespace(pid=os.getpid()),
                _pgid=os.getpgid(0), _readiness_url="http://127.0.0.1:1/weight_info",
            )
            if reported is not None:
                server.server_version = reported
            return SimpleNamespace(start=ready, close=ready), server

    async def run():
        actor = GeneratorActor(Factory())
        try:
            await _call(actor, "start")
            state = json.loads(next(identity.paths.workers.rglob("run.json")).read_text())
            serving = actor._worker_output.monitor.serving
            if reported is not None:
                assert state["server"]["version"] == reported
                assert serving.version == reported
            else:
                assert "version" not in state["server"]
                assert serving is None
        finally:
            await _call(actor, "close")

    asyncio.run(run())


@pytest.mark.parametrize("execution_error", [None, "serving failed"])
def test_monitor_only_close_failure_keeps_worker_outcome(tmp_path, monkeypatch, execution_error):
    from titaninfra.config import ResourceMonitorConfig
    from titaninfra.monitoring.workers import WorkerLoggingOutput

    output = WorkerLoggingOutput(
        _identity(tmp_path), role="generator", rank=0, replica_index=0,
        monitor_config=ResourceMonitorConfig(enabled=True),
    )
    monitor = output.monitor
    close = monitor.close

    def fail_once():
        monkeypatch.setattr(monitor, "close", close)
        raise OSError("resource sink failed")

    monkeypatch.setattr(monitor, "close", fail_once)
    if execution_error:
        output.failure(RuntimeError(execution_error))
    try:
        output.close()
        assert monitor.closed
        state = json.loads((output.directory / "run.json").read_text())
        assert state["status"] == ("failed" if execution_error else "closed")
        assert state.get("primary_failure", {}).get("error") == execution_error
        assert "secondary_failures" not in state
        assert state["resource_health"]["available"] is False
        assert state["resource_health"]["first_error"]["reason"] == "resource sink failed"
    finally:
        close()
        output.close()
