import io
import json
import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields

import pytest

from tests.conftest import make_test_train_config
from titaninfra.monitoring.config import LoggingConfig
from titaninfra.monitoring.logging import LocalLoggingSink
from titaninfra.monitoring.run import claim_run_paths, resolve_run_paths


def paths_for(tmp_path, **kwargs):
    return resolve_run_paths(
        LoggingConfig(log_root=str(tmp_path)), dump_folder="unused",
        inferred_task="rl", run_id=kwargs.get("run_id", "run-a"), attempt=kwargs.get("attempt", 1),
    )


@pytest.mark.parametrize("task", ["pretrain", "sft", "cpt", "rl"])
def test_all_tasks_share_one_layout(tmp_path, task):
    paths = resolve_run_paths(LoggingConfig(log_root=str(tmp_path)), dump_folder="unused",
                              inferred_task=task, run_id="run-a", attempt=1)
    assert paths.attempt_root == tmp_path / task / "run-a" / "attempt-0001"
    expected = {"run_manifest": "run.json", "resolved_config": "resolved_config.json",
                "console": "console.log", "metrics": "metrics.jsonl", "workers": "workers",
                "resources": "resources", "failures": "failures", "tensorboard": "tensorboard",
                "wandb": "wandb", "profiles": "profiles"}
    for name, suffix in expected.items():
        assert getattr(paths, name) == paths.attempt_root / suffix
    assert not paths.attempt_root.exists()
    with pytest.raises(FrozenInstanceError):
        paths.console = tmp_path


def test_relative_paths_resolved_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = resolve_run_paths(LoggingConfig(), dump_folder="outputs", inferred_task="cpt", run_id="a", attempt=2)
    monkeypatch.chdir(tmp_path.parent)
    assert paths.attempt_root == tmp_path / "outputs/logs/cpt/a/attempt-0002"
    assert paths.project is None
    assert all(getattr(paths, f.name).is_absolute() for f in fields(paths) if f.name != "project")


def test_explicit_config_identity_overrides_fallback(tmp_path):
    cfg = LoggingConfig(log_root=str(tmp_path), task="sft", run_id="provided", attempt=3)
    paths = resolve_run_paths(cfg, dump_folder="unused", inferred_task="rl", run_id="fallback", attempt=1)
    assert paths.attempt_root == tmp_path / "sft/provided/attempt-0003"


@pytest.mark.parametrize("run_id", ["", ".", "..", "../escape", "/absolute", "a/b", "a\\b", "a\n", "a\x00"])
def test_reject_unsafe_identity(tmp_path, run_id):
    with pytest.raises(ValueError):
        paths_for(tmp_path, run_id=run_id)
    with pytest.raises(ValueError):
        LoggingConfig(run_id=run_id)


@pytest.mark.parametrize("attempt", [True, False, 0, -1, 1.0, "1", None])
def test_reject_invalid_attempt(tmp_path, attempt):
    with pytest.raises(ValueError):
        paths_for(tmp_path, attempt=attempt)
    if attempt is not None:
        with pytest.raises(ValueError):
            LoggingConfig(attempt=attempt)


def test_invalid_task(tmp_path):
    with pytest.raises(ValueError):
        LoggingConfig(task="other")
    with pytest.raises(ValueError):
        resolve_run_paths(LoggingConfig(), dump_folder=tmp_path, inferred_task="../rl", run_id="a", attempt=1)


def test_claim_refuses_reuse_and_preserves_data(tmp_path):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    paths.console.write_text("original")
    with pytest.raises(FileExistsError):
        claim_run_paths(paths)
    assert paths.console.read_text() == "original"


def test_concurrent_claim_has_exactly_one_winner(tmp_path):
    paths = paths_for(tmp_path)

    def claim(_):
        try:
            claim_run_paths(paths)
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(claim, range(16))) == 1


def test_claim_rejects_symlink_parent(tmp_path):
    paths = paths_for(tmp_path / "root")
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "root").mkdir()
    (tmp_path / "root/rl").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        claim_run_paths(paths)
    assert list(outside.iterdir()) == []


def test_sink_preserves_bare_stream_and_idempotent_handlers(tmp_path):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    logger = logging.Logger("task1", level=logging.INFO)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    with LocalLoggingSink(paths, logger=logger) as sink:
        sink.attach()
        sink.attach()
        logger.info("rl_session acquired session=s1")
        sink.emit({"step": 1, "ranks": [{"rank": 0, "loss": float("nan")},
                                        {"rank": 1, "loss": float("inf"), "min": -float("inf")} ]})
        with pytest.raises(FileExistsError):
            LocalLoggingSink(paths, logger=logger)
    sink.close()
    assert logger.handlers == [handler]
    assert stream.getvalue() == "rl_session acquired session=s1\n"
    assert paths.console.read_text() == stream.getvalue()
    lines = paths.metrics.read_text().splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0], parse_constant=lambda value: pytest.fail(value))
    assert event == {"step": 1, "ranks": [{"rank": 0, "loss": {"nonfinite": "nan"}},
                                          {"rank": 1, "loss": {"nonfinite": "+inf"},
                                           "min": {"nonfinite": "-inf"}}]}
    with pytest.raises(ValueError, match="closed"):
        sink.emit({"step": 2})


def test_sink_switches_and_append_after_close(tmp_path):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    with LocalLoggingSink(paths, text=False, metrics=False) as sink:
        sink.emit({"ignored": 1})
    assert not paths.console.exists() and not paths.metrics.exists()
    for step in (1, 2):
        with LocalLoggingSink(paths) as sink:
            sink.emit({"step": step})
    assert [json.loads(line) for line in paths.metrics.read_text().splitlines()] == [{"step": 1}, {"step": 2}]


def test_sink_path_errors_visible(tmp_path):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    paths.metrics.mkdir()
    with pytest.raises(OSError):
        LocalLoggingSink(paths)


def test_sink_rejects_unsupported_json_without_partial_record(tmp_path):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    with LocalLoggingSink(paths) as sink:
        for event in ({"value": object()}, {1: "ambiguous key"}):
            with pytest.raises(TypeError):
                sink.emit(event)
    assert paths.metrics.read_text() == ""


def test_failure_capture_preserves_business_exception(tmp_path, monkeypatch):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    original = RuntimeError("business failed")
    sink = LocalLoggingSink(paths)

    def fail(_):
        raise OSError("disk failed")

    monkeypatch.setattr(sink, "emit", fail)
    with pytest.warns(RuntimeWarning, match="disk failed"), pytest.raises(RuntimeError) as caught:
        with sink:
            raise original
    assert caught.value is original


def test_failure_capture_records_exception(tmp_path):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    with pytest.raises(RuntimeError, match="business failed"), LocalLoggingSink(paths):
        raise RuntimeError("business failed")
    event = json.loads(paths.metrics.read_text())
    assert event["event"] == "failure" and event["error_type"] == "RuntimeError"
    assert "business failed" in event["traceback"]


def test_config_default_independent_and_no_io(tmp_path):
    first = make_test_train_config(dump_folder=str(tmp_path / "untouched"))
    second = make_test_train_config()
    assert isinstance(first.logging, LoggingConfig)
    assert first.logging.model_dump() == LoggingConfig().model_dump()
    first.logging.run_id = "changed"
    assert second.logging.run_id is None
    assert not (tmp_path / "untouched").exists()
    assert make_test_train_config(logging={"task": "cpt", "attempt": 2}).logging.task == "cpt"


def test_lightweight_imports():
    subprocess.run([sys.executable, "-c", "import sys; import titaninfra.monitoring.config; "
                    "import titaninfra.monitoring.run; import titaninfra.monitoring.logging; "
                    "assert not any(x in sys.modules for x in ('torch', 'monarch', 'wandb'))"], check=True)


def test_sink_refuses_symlinked_attempt_parent(tmp_path):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    run = paths.attempt_root.parent
    moved = run.with_name("moved")
    run.rename(moved)
    run.symlink_to(moved, target_is_directory=True)
    with pytest.raises((ValueError, OSError)):
        LocalLoggingSink(paths)
    assert list((moved / "attempt-0001").iterdir()) == []


def test_sink_permission_errors_are_not_suppressed(tmp_path, monkeypatch):
    import os

    paths = paths_for(tmp_path)
    claim_run_paths(paths)

    def denied(*args, **kwargs):
        raise PermissionError("explicit denied")

    monkeypatch.setattr(os, "open", denied)
    with pytest.raises(PermissionError, match="explicit denied"):
        LocalLoggingSink(paths)


@pytest.mark.parametrize("text,metrics", [(True, False), (False, True)])
def test_independent_sink_switches(tmp_path, text, metrics):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    logger = logging.Logger("switches", level=logging.INFO)
    with LocalLoggingSink(paths, logger=logger, text=text, metrics=metrics) as sink:
        logger.info("bare")
        sink.emit({"step": 1})
    assert paths.console.exists() == text
    assert paths.metrics.exists() == metrics


def test_sink_serializes_concurrent_events(tmp_path):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    with LocalLoggingSink(paths) as sink, ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda step: sink.emit({"step": step}), range(100)))
    assert sorted(json.loads(line)["step"] for line in paths.metrics.read_text().splitlines()) == list(range(100))


def test_sink_exclusion_across_processes(tmp_path):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    code = (
        "from titaninfra.monitoring.config import LoggingConfig; "
        "from titaninfra.monitoring.run import resolve_run_paths; "
        "from titaninfra.monitoring.logging import LocalLoggingSink; "
        f"p=resolve_run_paths(LoggingConfig(log_root={str(tmp_path)!r}), "
        "dump_folder='unused', inferred_task='rl', run_id='run-a', attempt=1); "
        "LocalLoggingSink(p)"
    )
    with LocalLoggingSink(paths):
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode != 0 and "FileExistsError" in result.stderr


def test_lazy_plugin_exports_preserved():
    import titaninfra.monitoring as monitoring
    from titaninfra.monitoring.moe_health import MoEHealthPlugin
    from titaninfra.monitoring.sv_entropy import SVEntropyPlugin

    assert monitoring.MoEHealthPlugin is MoEHealthPlugin
    assert monitoring.SVEntropyPlugin is SVEntropyPlugin
    with pytest.raises(AttributeError):
        _ = monitoring.not_an_export


def test_text_close_waits_for_inflight_logger_emit(tmp_path, monkeypatch):
    from threading import Event

    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    logger = logging.Logger("shutdown", level=logging.INFO)
    sink = LocalLoggingSink(paths, logger=logger)
    handler = sink._handler
    entered, release, detached, closed = (Event() for _ in range(4))
    original_remove = logger.removeHandler

    class BlockingFormatter(logging.Formatter):
        def format(self, record):
            entered.set()
            assert release.wait(5)
            return record.getMessage()

    def remove(target):
        original_remove(target)
        detached.set()

    def close():
        try:
            sink.close()
        finally:
            closed.set()

    handler.setFormatter(BlockingFormatter())
    monkeypatch.setattr(logger, "removeHandler", remove)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(logger.info, "inflight")
        assert entered.wait(5)
        closer = pool.submit(close)
        try:
            assert detached.wait(5)
            assert not closed.wait(0.2), "close must wait for the in-flight text writer"
            assert not handler.stream.closed
        finally:
            release.set()
        writer.result(timeout=5)
        closer.result(timeout=5)
    assert paths.console.read_text() == "inflight\n"


def test_retained_text_handler_skips_after_sink_close(tmp_path):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    sink = LocalLoggingSink(paths)
    handler = sink._handler
    sink.close()
    record = logging.LogRecord("retained", logging.INFO, "", 0, "late", (), None)
    handler.handle(record)
    handler.emit(record)
    handler.close()
    assert paths.console.read_text() == ""


def test_text_io_failure_remains_visible(tmp_path, monkeypatch):
    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    logger = logging.Logger("io-failure", level=logging.INFO)
    with LocalLoggingSink(paths, logger=logger) as sink:
        def fail(message):
            raise OSError("real text I/O failure")

        monkeypatch.setattr(sink._handler.stream, "write", fail)
        with pytest.raises(OSError, match="real text I/O failure"):
            logger.info("must fail")


def test_metrics_text_and_close_do_not_deadlock(tmp_path):
    from threading import Barrier

    paths = paths_for(tmp_path)
    claim_run_paths(paths)
    logger = logging.Logger("mixed-close", level=logging.INFO)
    sink = LocalLoggingSink(paths, logger=logger)
    handler = sink._handler
    barrier = Barrier(3)

    def text():
        barrier.wait(timeout=5)
        for i in range(100):
            handler.handle(logging.LogRecord("mixed", logging.INFO, "", 0, "text %s", (i,), None))

    def metrics():
        barrier.wait(timeout=5)
        for i in range(100):
            try:
                sink.emit({"step": i})
            except ValueError as error:
                assert str(error) == "sink is closed"
                return

    def close():
        barrier.wait(timeout=5)
        sink.close()

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fn) for fn in (text, metrics, close)]
        for future in futures:
            future.result(timeout=5)
    for line in paths.metrics.read_text().splitlines():
        assert isinstance(json.loads(line)["step"], int)
    assert all(line.startswith("text ") for line in paths.console.read_text().splitlines())


def test_local_sink_batch_is_ordered_and_flushes_once(tmp_path):
    from types import SimpleNamespace

    from titaninfra.monitoring.logging import LocalLoggingSink

    paths = SimpleNamespace(attempt_root=tmp_path, metrics=tmp_path / "metrics.jsonl")
    sink = LocalLoggingSink(paths, text=False)
    original = sink._metrics

    class Counting:
        def __init__(self):
            self.flushes = 0

        def write(self, value):
            return original.write(value)

        def flush(self):
            self.flushes += 1
            original.flush()

    counting = Counting()
    sink._metrics = counting
    sink.emit_many([{"step": 1}, {"step": 2}])
    assert counting.flushes == 1
    assert [json.loads(line) for line in paths.metrics.read_text().splitlines()] == [{"step": 1}, {"step": 2}]
    sink.close()


def test_archive_manifest(tmp_path):
    from titaninfra.monitoring.output import RunOutput

    cfg = make_test_train_config(logging={"log_root": str(tmp_path), "experiment_name": "probe"})
    with RunOutput(cfg, lambda: {}, inferred_task="pretrain", role="trainer") as output:
        paths = output.paths
    manifest = json.loads(paths.run_manifest.read_text())
    assert manifest["project"] == "titaninfra" and manifest["experiment_name"] == "probe"
    assert manifest["run_id"] == output.identity.run_id and manifest["attempt"] == 1
    assert manifest["paths"]["metrics"] == str(paths.metrics)
    assert manifest["paths"]["trackio_dir"] == str(tmp_path / "trackio")
    assert manifest["paths"]["log_root"] == str(tmp_path)
    assert not paths.trackio_dir.exists()
