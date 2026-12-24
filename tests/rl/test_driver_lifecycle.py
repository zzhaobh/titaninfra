import json
import logging
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.rl.test_rl_trainer import _committed, _FakeRuntime, _make_config
from titaninfra.rl import RLTrainer


def _attempt(config):
    paths = list((Path(config.train.dump_folder) / "logs/rl").glob("*/attempt-*"))
    assert len(paths) == 1
    assert paths[0].is_absolute()
    return paths[0]


def test_factory_failure_has_run_and_full_resolved_before_provisioning(tmp_path):
    config = _make_config(tmp_path)
    requested = config.model_dump(mode='json')
    primary = RuntimeError("runtime-model-startup")
    calls = []

    def factory(received, hf_path):
        calls.append((received, hf_path))
        root = _attempt(config)
        assert json.loads((root / "run.json").read_text())["status"] == "starting"
        resolved = json.loads((root / "resolved_config.json").read_text())
        assert resolved["algorithm"] == config.algorithm.model_dump()
        logging.getLogger(__name__).warning("driver-factory-start")
        raise primary

    with pytest.raises(RuntimeError) as caught:
        RLTrainer(config, runtime_factory=factory).run()
    assert caught.value is primary and len(calls) == 1
    assert config.model_dump(mode='json') == requested
    root = _attempt(config)
    state = json.loads((root / "run.json").read_text())
    resolved = json.loads((root / "resolved_config.json").read_text())
    assert state["status"] == "failed" and state["resolved_config_sha256"] == resolved["sha256"]
    assert "driver-factory-start" in (root / "console.log").read_text()
    assert list((root / "failures").glob("*.json"))
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["step_results"] == [] and manifest["failure_rate"] is None


@pytest.mark.parametrize("cancel", [False, True])
def test_midrun_error_and_cancel_keep_original_when_close_also_fails(tmp_path, cancel):
    config = _make_config(tmp_path)
    primary = KeyboardInterrupt("cancel") if cancel else RuntimeError("midrun")
    closed = []

    class Runtime:
        def run_step(self, samples):
            raise primary

        def close(self):
            closed.append(True)
            raise OSError("secondary-close")

    with pytest.raises(type(primary)) as caught:
        RLTrainer(config, runtime_factory=lambda config, path: Runtime()).run()
    assert caught.value is primary and closed == [True]
    state = json.loads((_attempt(config) / "run.json").read_text())
    assert state["status"] == ("cancelled" if cancel else "failed")
    assert json.loads((_attempt(config) / "manifest.json").read_text())["failures"]


def test_close_failure_does_not_report_completed_run(tmp_path):
    config = _make_config(tmp_path)
    primary = OSError("runtime-close")
    runtime = _FakeRuntime([_committed(1), _committed(2)])
    calls = []

    def close():
        calls.append(True)
        raise primary

    runtime.close = close
    with pytest.raises(OSError) as caught:
        RLTrainer(config, runtime_factory=lambda config, path: runtime).run()
    assert caught.value is primary and calls == [True]
    assert json.loads((_attempt(config) / "run.json").read_text())["status"] == "failed"
    manifest = json.loads((_attempt(config) / "manifest.json").read_text())
    assert manifest["final_policy_version"] == 2
    assert manifest["totals"]["pending"] == 0


def test_default_factory_receives_identity_custom_factory_stays_two_args(tmp_path, monkeypatch):
    import titaninfra.rl.trainer as facade

    config = _make_config(tmp_path)
    received = []

    def default(config, path, *, run_identity=None):
        assert run_identity is not None
        assert pickle.loads(pickle.dumps(run_identity)) == run_identity
        assert run_identity.paths.run_manifest.is_file()
        received.append(run_identity)
        return _FakeRuntime([_committed(1), _committed(2)])

    monkeypatch.setattr(facade, "_default_runtime_factory", default)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("titaninfra.rl.runtime.monarch._cuda_device_count", lambda: config.resources.allocated_gpu_count)
    result = RLTrainer(config).run()
    assert result.run_dir == str(received[0].paths.attempt_root)
    other = _make_config(tmp_path / "other")
    calls = []

    def custom(config, path):
        calls.append((config, path))
        return _FakeRuntime([_committed(1), _committed(2)])

    RLTrainer(other, runtime_factory=custom).run()
    assert len(calls) == 1


def test_custom_typeerror_is_not_retried(tmp_path):
    config = _make_config(tmp_path)
    error = TypeError("inside provisioning")
    calls = []

    def factory(config, path):
        calls.append(True)
        raise error

    with pytest.raises(TypeError) as caught:
        RLTrainer(config, runtime_factory=factory).run()
    assert caught.value is error and calls == [True]
    assert json.loads((_attempt(config) / "run.json").read_text())["status"] == "failed"


def test_double_run_changed_cwd_uses_new_attempt_and_does_not_touch_history(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    config.train.logging.run_id = "repeat"
    history = Path(config.train.dump_folder) / "rl_run_history"
    history.mkdir(parents=True)
    (history / "retained").write_text("history")
    count = []

    def factory(config, path):
        count.append(True)
        logging.getLogger(__name__).warning("driver-call-%s", len(count))
        return _FakeRuntime([_committed(1), _committed(2)])

    requested = config.model_dump(mode='json')
    trainer = RLTrainer(config, runtime_factory=factory)
    first = trainer.run()
    assert config.model_dump(mode='json') == requested
    monkeypatch.chdir(tmp_path)
    second = trainer.run()
    assert config.model_dump(mode='json') == requested
    assert Path(first.run_dir).is_absolute() and Path(second.run_dir).is_absolute()
    assert Path(first.run_dir).name == "attempt-0001" and Path(second.run_dir).name == "attempt-0002"
    assert first.ckpt_dir == second.ckpt_dir == config.train.ckpt_subdir
    assert "driver-call-2" not in (Path(first.run_dir) / "console.log").read_text()
    assert "driver-call-2" in (Path(second.run_dir) / "console.log").read_text()
    assert (history / "retained").read_text() == "history"


def test_final_metadata_failure_does_not_leave_completed_state(tmp_path, monkeypatch):
    from titaninfra.monitoring.output import RunOutput

    config = _make_config(tmp_path)
    original = RunOutput.persist
    error = OSError("rl-final-state")
    failed = False

    def persist(self):
        nonlocal failed
        original(self)
        if self.state["status"] == "completed" and not failed:
            failed = True
            raise error

    monkeypatch.setattr(RunOutput, "persist", persist)
    runtime = _FakeRuntime([_committed(1), _committed(2)])
    with pytest.raises(OSError) as caught:
        RLTrainer(config, runtime_factory=lambda config, path: runtime).run()
    assert caught.value is error and runtime.close_calls == 1
    assert json.loads((_attempt(config) / "run.json").read_text())["status"] == "failed"


def test_default_runtime_identity_seam_is_optional(tmp_path, monkeypatch):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle
    from titaninfra.rl.runtime import monarch

    config = _make_config(tmp_path)
    identity = resolve_lifecycle(config.train, inferred_task="rl")
    monkeypatch.setattr(monarch.MonarchRuntime, "_submit", lambda self, coro: (coro.close(), SimpleNamespace(result=lambda **kw: None))[1])
    import asyncio

    loop = asyncio.new_event_loop()
    try:
        runtime = monarch.build_runtime(config, None, loop=loop, run_identity=identity)
        assert runtime.run_identity is identity
        other = monarch.build_runtime(config, None, loop=loop)
        assert other.run_identity is None
    finally:
        loop.close()


def test_driver_output_factory_failure_records_claimed_attempt(tmp_path, monkeypatch):
    from titaninfra.monitoring import adapters

    config = _make_config(tmp_path)
    error = RuntimeError("driver-output-factory")
    factory_calls = []

    def failed_output(*a, **kw):
        assert (_attempt(config) / "run.json").is_file()
        raise error

    monkeypatch.setattr(adapters, "open_structured_logging", failed_output)
    with pytest.raises(RuntimeError) as caught:
        RLTrainer(config, runtime_factory=lambda *args: factory_calls.append(args)).run()
    assert caught.value is error and not factory_calls
    root = _attempt(config)
    assert json.loads((root / "run.json").read_text())["status"] == "failed"
    assert list((root / "failures").glob("*.json"))


def test_default_factory_forwards_identity_without_changing_legacy_call(tmp_path, monkeypatch):
    from titaninfra.monitoring.lifecycle import resolve_lifecycle
    from titaninfra.rl.runtime import monarch
    from titaninfra.rl.trainer import _default_runtime_factory

    config = _make_config(tmp_path)
    identity = resolve_lifecycle(config.train, inferred_task="rl")
    calls = []
    sentinel = object()

    def build(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(monarch, "build_runtime", build)
    assert _default_runtime_factory(config, None) is sentinel
    assert _default_runtime_factory(config, None, run_identity=identity) is sentinel
    assert calls == [((config, None), {}), ((config, None), {"run_identity": identity})]
