"""Destination switches, mandatory journals and cleanup under the resolved logging policy."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.conftest import make_test_train_config
from titaninfra.config import (
    CheckpointSchedule,
    LoggingConfig,
    MetricsConfig,
    PeriodicDiagnosticsConfig,
    ProfilingConfig,
    ResourceMonitorConfig,
    TensorBoardConfig,
    TrackioConfig,
    WandbConfig,
)
from titaninfra.config.schedule import resolve_schedule
from titaninfra.monitoring import experiment
from titaninfra.monitoring.output import RunOutput


def _disabled(tmp_path):
    return make_test_train_config(
        dump_folder=str(tmp_path),
        logging=LoggingConfig(
            enabled=False,
            metrics=MetricsConfig(enabled=True, interval=3),
            diagnostics=PeriodicDiagnosticsConfig(resources=ResourceMonitorConfig(enabled=True, training_memory=True)),
            profiling=ProfilingConfig(kineto=True),
            wandb=WandbConfig(enabled=True),
            trackio=TrackioConfig(enabled=True),
            checkpoint=CheckpointSchedule(enabled=True, interval=7),
        ),
    )


@pytest.mark.parametrize("task", ["sft", "pretrain", "cpt"])
def test_disabled_ordinary_preserves_checkpoint_identity_and_cleanup(tmp_path, monkeypatch, task):
    train = _disabled(tmp_path)
    requested = train.model_dump(mode="json")
    forbidden = Mock(side_effect=AssertionError("disabled observer initialized"))
    monkeypatch.setattr("titaninfra.monitoring.output.LocalLoggingSink", forbidden)
    monkeypatch.setattr("titaninfra.monitoring.resources.ResourceJournal", forbidden)
    monkeypatch.setattr("titaninfra.monitoring.memory.install_training_memory_observer", forbidden)
    from titaninfra.monitoring.evidence import bind_engine_evidence
    from titaninfra.monitoring.ordinary import OrdinaryRunOutput

    model = SimpleNamespace(model_dump=lambda **kwargs: {})
    with OrdinaryRunOutput(model, train, [], stage=task, hf_ckpt_path=None, task_name=None) as output:
        engine = SimpleNamespace(checkpointer=SimpleNamespace(), model_parts=[])
        bind_engine_evidence(output, engine)
        assert engine.checkpointer.event_observer == output.observe_checkpoint
        assert output.monitor is output.metrics_sink is None
        assert not output.monitor_config.enabled and not output.monitor_config.training_memory
        assert not output.schedule.profiling.kineto
        assert output.schedule.due(7).checkpoint and not output.schedule.due(3).metrics
        assert not any((output.schedule.wandb, output.schedule.trackio, output.schedule.tensorboard))
        assert output.state["save_weights"] and output.state["resource_journal"] is None
        assert json.loads(output.paths.resolved_config.read_text())["train"] == requested
    forbidden.assert_not_called()
    assert not output.paths.metrics.exists()
    assert train.model_dump(mode="json") == requested
    state = json.loads(output.paths.run_manifest.read_text())
    assert state["status"] == "completed"
    assert state["logging_schedule"] == resolve_schedule(train).model_dump(mode="json")


def test_disabled_rl_keeps_journal_and_failed_attempt(tmp_path, monkeypatch):
    train = _disabled(tmp_path)
    cleanup = Mock()
    monkeypatch.setattr("titaninfra.monitoring.resources.ResourceJournal", Mock(side_effect=AssertionError))
    with pytest.raises(RuntimeError, match="test primary"):
        with RunOutput(train, train.model_dump, inferred_task="rl", role="driver", rank=0) as output:
            output.resource = cleanup
            assert output.schedule == resolve_schedule(train, rl=True)
            assert output.monitor is None
            output.metrics_sink.emit({"event": "rl_step", "step": 1})
            output.metrics_sink.emit({"event": "rl_evaluation", "step": 1})
            raise RuntimeError("test primary")
    cleanup.close.assert_called_once_with()
    records = [json.loads(line) for line in output.paths.metrics.read_text().splitlines()]
    assert [row["event"] for row in records] == ["rl_step", "rl_evaluation"]
    assert json.loads(output.paths.run_manifest.read_text())["status"] == "failed"
    (failure,) = output.paths.failures.glob("*.json")
    assert json.loads(failure.read_text())["error"] == "test primary"


def test_scalars_off_without_observers_opens_no_ordinary_metrics_file(tmp_path):
    train = make_test_train_config(
        dump_folder=str(tmp_path),
        logging=LoggingConfig(metrics=MetricsConfig(enabled=False), wandb=WandbConfig(), trackio=TrackioConfig()),
    )
    with RunOutput(train, train.model_dump, inferred_task="pretrain", role="trainer") as output:
        assert output.metrics_sink is None
        assert not any((output.schedule.tensorboard, output.schedule.trackio, output.schedule.wandb))
    assert not output.paths.metrics.exists()


def test_journal_only_skips_sdk_queue_and_projection(tmp_path, monkeypatch):
    train = make_test_train_config(
        dump_folder=str(tmp_path),
        logging=LoggingConfig(
            metrics=MetricsConfig(interval=2),
            tensorboard=TensorBoardConfig(enabled=False),
            wandb=WandbConfig(enabled=False),
            trackio=TrackioConfig(enabled=False),
        ),
    )
    forbidden = Mock(side_effect=AssertionError("unexpected optional projection"))
    monkeypatch.setattr("titaninfra.rl.diagnostics.metric_queue.QueuedLogger", forbidden)
    monkeypatch.setattr(experiment, "TrackioProjection", forbidden)
    monkeypatch.setattr(experiment, "finite_scalars", forbidden)
    with RunOutput(train, train.model_dump, inferred_task="sft", role="trainer") as output:
        assert output.schedule.has_metrics
        assert not any((output.schedule.tensorboard, output.schedule.trackio, output.schedule.wandb))
        projection = experiment.OrdinaryProjection(output, {}, None, output.schedule.trackio)
        projection.log({"lr/0": 0.01, "mtp/loss": 0.45}, 2)
        projection.finish()
    forbidden.assert_not_called()
    event = json.loads(output.paths.metrics.read_text())
    assert event["trainer/step"] == 2 and event["scalars"] == {"train/lr/0": 0.01, "mtp/loss": 0.45}


def test_failed_trackio_setup_closes_previous_writer(monkeypatch):
    wandb = Mock()
    monkeypatch.setattr(experiment, "TrackioProjection", Mock(side_effect=ValueError("setup")))
    with pytest.raises(ValueError, match="setup"):
        experiment.OrdinaryProjection(SimpleNamespace(), {}, wandb, True)
    wandb.close.assert_called_once_with()


def test_sdk_schedule_excludes_profiler_path():
    train = make_test_train_config(
        logging=LoggingConfig(
            metrics=MetricsConfig(interval=3), profiling=ProfilingConfig(profile_export_dir="sensitive/dir")
        )
    )
    assert "sensitive/dir" in train.model_dump_json()
    values = experiment.selected_hparams(None, train)
    assert values["schedule"]["metrics"]["interval"] == 3
    assert "sensitive/dir" not in json.dumps(values)
