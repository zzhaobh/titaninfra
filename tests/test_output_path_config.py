import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_train_config
from titaninfra.monitoring.lifecycle import resolve_lifecycle


def _identity(tmp_path, **kwargs):
    train = make_test_train_config(dump_folder=str(tmp_path / "checkpoints"), **kwargs)
    return train, resolve_lifecycle(train, inferred_task="pretrain")


def test_existing_processor_uses_attempt_exporter_configs(tmp_path, monkeypatch):
    from torchtitan.observability.metrics import MetricsProcessor, TensorBoardLogger

    from titaninfra.monitoring.adapters import RunTensorBoardConfig, RunWandBConfig, RunWandBLogger
    from titaninfra.utils.wandb import build_metrics_config

    train, identity = _identity(tmp_path, enable_wandb=True)
    before = train.model_dump()
    config = build_metrics_config(train, run_paths=identity.paths)
    assert type(config) is MetricsProcessor.Config
    assert [type(c) for c in config.loggers] == [RunTensorBoardConfig, RunWandBConfig]
    calls = []
    for owner in (TensorBoardLogger, RunWandBLogger):
        monkeypatch.setattr(owner, "__init__", lambda self, config, **kw: calls.append(kw))
    for logger in config.loggers:
        logger.build(log_dir="legacy-dump/tb/minute", config_dict={"model": "same"})
    assert [c["log_dir"] for c in calls] == [str(identity.paths.tensorboard), str(identity.paths.attempt_root)]
    assert train.model_dump() == before


def test_tensorboard_from_real_metrics_config_writes_attempt(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from titaninfra.utils.wandb import build_metrics_config

    train, identity = _identity(tmp_path)
    config = build_metrics_config(train, run_paths=identity.paths)
    logger = config.loggers[0].build(log_dir=str(tmp_path / "wrong"))
    logger.log({"loss": 1.5}, 9)
    logger.close()
    rows = EventAccumulator(str(identity.paths.tensorboard)).Reload().Scalars("loss")
    assert [(r.step, r.value) for r in rows] == [(9, 1.5)]
    assert not (tmp_path / "wrong").exists()


def test_profiles_both_tools_remain_inside_attempt(tmp_path):
    from titaninfra.profiling import build_profiler_config

    train, identity = _identity(
        tmp_path,
        logging={"profiling": {
            "kineto": True, "memory_snapshot": True, "profile_export_dir": "/historical/absolute/traces"
        }},
    )
    config = build_profiler_config(train, run_paths=identity.paths)
    assert Path(config.trace.save_folder) == identity.paths.profiles / "traces"
    assert Path(config.memory_snapshot.save_folder) == identity.paths.profiles / "memory"
    assert train.logging.profiling.profile_export_dir == "/historical/absolute/traces"
    assert train.dump_folder == str(tmp_path / "checkpoints")


@pytest.mark.parametrize("source", ["legacy", "checkpoint", "parent_attempt"])
def test_resume_lineage_reads_old_state_writes_only_new_attempt(tmp_path, monkeypatch, source):
    from titaninfra.utils.wandb import WANDB_STATE_FILE, save_wandb_run_id, setup_wandb_env

    train, identity = _identity(tmp_path, enable_wandb=True)
    legacy, checkpoint, parent = (tmp_path / name for name in ("legacy", "checkpoint", "parent_attempt"))
    selected = {"legacy": legacy, "checkpoint": checkpoint, "parent_attempt": parent}[source]
    selected.mkdir()
    old = selected / WANDB_STATE_FILE
    old.write_text(json.dumps({"run_id": "old-id"}))
    monkeypatch.delenv("WANDB_RUN_ID", raising=False)
    setup_wandb_env(train, dump_folder=str(legacy), is_resume=True,
                    resume_folders=(str(checkpoint), str(parent)))
    import os

    assert os.environ["WANDB_RUN_ID"] == "old-id"
    fake = SimpleNamespace(run=SimpleNamespace(id="continued-id"))
    monkeypatch.setitem(sys.modules, "wandb", fake)
    save_wandb_run_id(str(legacy), run_paths=identity.paths)
    assert json.loads((identity.paths.attempt_root / WANDB_STATE_FILE).read_text()) == {"run_id": "continued-id"}
    assert json.loads(old.read_text()) == {"run_id": "old-id"}


def test_resume_explicit_id_and_legacy_first_priority(tmp_path, monkeypatch):
    from titaninfra.utils.wandb import WANDB_STATE_FILE, setup_wandb_env

    train, _ = _identity(tmp_path, enable_wandb=True)
    legacy, other = tmp_path / "legacy", tmp_path / "other"
    for path in (legacy, other):
        path.mkdir()
        (path / WANDB_STATE_FILE).write_text(json.dumps({"run_id": path.name}))
    setup_wandb_env(train, dump_folder=str(legacy), is_resume=True, resume_folders=(str(other),))
    import os

    assert os.environ["WANDB_RUN_ID"] == "legacy"
    train.wandb_run_id = "explicit"
    setup_wandb_env(train, dump_folder=str(legacy), is_resume=True, resume_folders=(str(other),))
    assert os.environ["WANDB_RUN_ID"] == "explicit"


@pytest.mark.parametrize("new_layout", [False, True])
def test_training_checks_explicit_attempt_and_legacy_readers(tmp_path, monkeypatch, new_layout):
    from titaninfra.diagnostics.training_checks import _read_wandb_summary, check_wandb_offline_metrics

    _, identity = _identity(tmp_path)
    root = identity.paths.attempt_root if new_layout else tmp_path / "legacy"
    file = root / "wandb/offline-run-a/files/wandb-summary.json"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps({"loss_metrics/global_avg_loss": 2.0}))
    monkeypatch.setenv("RANK", "0")
    assert _read_wandb_summary(str(root)) == {"loss_metrics/global_avg_loss": 2.0}
    check_wandb_offline_metrics(str(root), required_keys=["loss_metrics/global_avg_loss"])
    file.write_text("{}")
    with pytest.raises(AssertionError, match="loss_metrics"):
        check_wandb_offline_metrics(str(root), required_keys=["loss_metrics/global_avg_loss"])


@pytest.mark.parametrize("failure", ["write", "replace", "json"])
def test_explicit_state_failure_preserves_identity_content_and_cleans_temp(tmp_path, monkeypatch, failure):
    from titaninfra.utils import wandb as helpers

    _, identity = _identity(tmp_path)
    current = identity.paths.attempt_root / helpers.WANDB_STATE_FILE
    current.write_text('{"run_id":"current"}')
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    old = legacy / helpers.WANDB_STATE_FILE
    old.write_text('{"run_id":"legacy"}')
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(run=SimpleNamespace(id="new")))
    error = OSError(28, "injected disk full") if failure != "json" else TypeError("injected JSON failure")

    def fail(*args, **kwargs):
        raise error

    if failure == "replace":
        monkeypatch.setattr(helpers.os, "replace", fail)
    elif failure == "json":
        monkeypatch.setattr(helpers.json, "dump", fail)
    else:
        real_dump = helpers.json.dump

        def broken_dump(payload, stream):
            class BrokenStream:
                write = staticmethod(fail)
            return real_dump(payload, BrokenStream())

        monkeypatch.setattr(helpers.json, "dump", broken_dump)
    with pytest.raises(type(error)) as caught:
        helpers.save_wandb_run_id(str(legacy), run_paths=identity.paths)
    assert caught.value is error
    assert current.read_text() == '{"run_id":"current"}'
    assert old.read_text() == '{"run_id":"legacy"}'
    assert sorted(p.name for p in identity.paths.attempt_root.iterdir()) == [helpers.WANDB_STATE_FILE]


def test_explicit_state_replace_is_atomic_same_directory(tmp_path, monkeypatch):
    from titaninfra.utils import wandb as helpers

    _, identity = _identity(tmp_path)
    current = identity.paths.attempt_root / helpers.WANDB_STATE_FILE
    current.write_text('{"run_id":"current"}')
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(run=SimpleNamespace(id="new")))
    replace = helpers.os.replace
    calls = []

    def checked(source, target):
        assert Path(source).parent == Path(target).parent == identity.paths.attempt_root
        assert current.read_text() == '{"run_id":"current"}'
        assert json.loads(Path(source).read_text()) == {"run_id": "new"}
        calls.append((source, target))
        return replace(source, target)

    monkeypatch.setattr(helpers.os, "replace", checked)
    helpers.save_wandb_run_id(str(tmp_path / "legacy"), run_paths=identity.paths)
    assert len(calls) == 1
    assert json.loads(current.read_text()) == {"run_id": "new"}
    assert sorted(p.name for p in identity.paths.attempt_root.iterdir()) == [helpers.WANDB_STATE_FILE]


def test_legacy_state_write_failure_warns_and_returns(tmp_path, monkeypatch, caplog):
    from titaninfra.utils import wandb as helpers

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(run=SimpleNamespace(id="new")))
    error = PermissionError("legacy denied")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(helpers.json, "dump", fail)
    assert helpers.save_wandb_run_id(str(tmp_path)) is None
    assert "legacy denied" in caplog.text


@pytest.mark.parametrize("primary_phase", ["write", "flush", None])
def test_explicit_state_close_failure_preserves_primary(tmp_path, monkeypatch, primary_phase):
    from titaninfra.utils import wandb as helpers

    _, identity = _identity(tmp_path)
    current = identity.paths.attempt_root / helpers.WANDB_STATE_FILE
    current.write_text('{"run_id":"current"}')
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(run=SimpleNamespace(id="new")))
    primary = OSError("primary write or flush")
    secondary = OSError("secondary close")
    real_temporary = helpers.tempfile.NamedTemporaryFile
    replacements = []

    class Stream:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.name = wrapped.name

        def write(self, value):
            if primary_phase == "write":
                raise primary
            return self.wrapped.write(value)

        def flush(self):
            if primary_phase == "flush":
                raise primary
            return self.wrapped.flush()

        def fileno(self):
            return self.wrapped.fileno()

        def close(self):
            self.wrapped.close()
            raise secondary

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(helpers.tempfile, "NamedTemporaryFile", lambda **kw: Stream(real_temporary(**kw)))
    monkeypatch.setattr(helpers.os, "replace", lambda *args: replacements.append(args))
    with pytest.raises(OSError) as caught:
        helpers.save_wandb_run_id(str(tmp_path / "legacy"), run_paths=identity.paths)
    assert caught.value is (primary if primary_phase is not None else secondary)
    assert not replacements
    assert current.read_text() == '{"run_id":"current"}'
    assert sorted(p.name for p in identity.paths.attempt_root.iterdir()) == [helpers.WANDB_STATE_FILE]
