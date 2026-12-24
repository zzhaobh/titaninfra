"""Independent driver journals, reporting clocks, SDKs and resource drains."""

import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.rl.test_rl_trainer import _committed, _empty_step, _FakeRuntime, _make_config, _run_trainer, _train
from titaninfra.config.schedule import resolve_schedule
from titaninfra.rl import metrics_export as export
from titaninfra.rl.diagnostics import metrics_projection as projection
from titaninfra.rl.scheduling.controller import RunState

_DRAFT = {"mtp/loss": [0.125, 0.125], "mtp/depth-1/count": [4, 4], "mtp/updated": [1, 1]}


def _forbidden(*args, **kwargs):
    pytest.fail("disabled telemetry was accessed")


def _recording(tmp_path, logging, *, sdk=True):
    events, rows = [], []
    writer = SimpleNamespace(log=lambda metrics, axis: rows.append((metrics, axis)), close=lambda: None)
    exporter = export.RLMetricsExporter(
        sink=SimpleNamespace(emit=events.append),
        loggers=[writer] if sdk else [],
        task="rl",
        run_id="x",
        attempt=2,
        schedule=resolve_schedule(_train(tmp_path, logging=logging), rl=True),
    )
    return exporter, events, rows


def _step(version):
    return replace(_committed(version), training_metrics={"loss": 0.5, **_DRAFT}, rollout_metrics={"num_rollouts": 4})


def test_master_off_preserves_driver_records_and_checkpoint(tmp_path, monkeypatch):
    from titaninfra.monitoring import experiment, resources
    from titaninfra.rl.diagnostics import metric_queue, parquet
    from titaninfra.utils import wandb

    config = _make_config(
        tmp_path,
        train=_train(
            tmp_path,
            steps=1,
            logging={
                "enabled": False,
                "metrics": {"enabled": True, "interval": 1},
                "wandb": {"enabled": True},
                "trackio": {"enabled": True},
                "rl": {
                    "record_rollouts": True,
                    "rollout_parquet": True,
                    "metric_queue": {},
                    "block_metrics": True,
                    "logprob_ulp": True,
                },
                "diagnostics": {"resources": {"enabled": True}},
                "checkpoint": {"enabled": True, "interval": 1},
            },
        ),
    )
    for owner, name in (
        (export.RunTensorBoardConfig, "build"),
        (export.RLRunWandBConfig, "build"),
        (experiment, "TrackioProjection"),
        (experiment, "selected_hparams"),
        (wandb, "setup_wandb_env"),
        (metric_queue, "QueuedLogger"),
        (resources, "ResourceEventReader"),
        (resources, "ResourceJournal"),
        (parquet, "RolloutParquetWriter"),
        (projection, "train_scalars"),
        (projection, "reward_scalars"),
        (projection, "rollout_scalars"),
        (projection, "status_counts"),
        (projection, "admission_scalars"),
    ):
        monkeypatch.setattr(owner, name, _forbidden)
    runtime = _FakeRuntime([replace(_step(1), checkpoint_saved=True, trained_version=1, published_version=1)])
    result, factory = _run_trainer(config, runtime)
    assert runtime.run_step_include_groups == [False] and runtime.close_calls == 1
    assert resolve_schedule(factory.calls[0][0].train, rl=True).due(1).checkpoint
    root = Path(result.run_dir)
    state = json.loads((root / "run.json").read_text())
    assert state["status"] == "completed" and not state["wandb"]["enabled"]
    journal = [json.loads(s) for s in (root / "metrics.jsonl").read_text().splitlines()]
    (step,) = [e for e in journal if e.get("event") == "rl_step"]
    assert step["trainer/step"] == step["trained_version"] == step["published_version"] == 1
    assert step["checkpoint_saved"] is True and step["training_metrics"]["mtp/loss"] == [0.125, 0.125]
    assert "mtp/loss" not in step and not (root / "rollouts.jsonl").exists()


def test_distinct_absolute_clocks_resume_empty_failure_and_eval(tmp_path):
    writer, events, rows = _recording(tmp_path, {"metrics": {"interval": 2}})
    writer.export_step(serial=4, result=_step(2))
    writer.export_step(serial=5, result=_empty_step(2))
    writer.export_step(serial=6, result=_step(3))
    writer.export_step(serial=7, result=replace(_step(4), state=RunState.FAILED, error="publish failed"))
    writer.export_evaluation({"status": "ok", "policy_version": 3, "mean_reward": 1.0, "num_prompts": 2})
    assert [(projection.axis_for_metrics(row), n) for row, n in rows] == [
        ("trainer/step", 2),
        ("rl/step_serial", 5),
        ("rl/step_serial", 7),
        ("eval/policy_version", 3),
    ]
    assert len(events) == 5 and events[0]["mtp/loss"] == 0.125
    assert events[2]["trainer/step"] == 3 and all("mtp/loss" not in e for e in events[1:])
    assert events[3]["error"] == "publish failed" and "trainer/step" not in events[3]


def test_no_sdk_reads_only_due_journal_draft(tmp_path, monkeypatch):
    writer, events, rows = _recording(tmp_path, {"metrics": {"interval": 2}}, sdk=False)
    for name in (
        "train_scalars",
        "admission_scalars",
        "reward_scalars",
        "rollout_scalars",
        "eval_scalars",
        "status_counts",
    ):
        monkeypatch.setattr(projection, name, _forbidden)
    writer.export_step(serial=0, result=_step(1))
    writer.export_step(serial=1, result=_step(2))
    writer.export_evaluation({"status": "ok", "policy_version": 2})
    assert not rows and len(events) == 3
    assert "mtp/loss" not in events[0] and events[1]["mtp/loss"] == 0.125


@pytest.mark.parametrize("enabled", [False, True])
def test_independent_probes_do_not_export_other_scalars(tmp_path, monkeypatch, enabled):
    writer, events, rows = _recording(
        tmp_path, {"metrics": {"enabled": enabled, "interval": 4}, "rl": {"block_metrics": True, "logprob_ulp": True}}
    )
    monkeypatch.setattr(projection, "logprob_ulp_scalars", lambda data: {"train/logprob_abs_diff_max": data[0]})
    monkeypatch.setattr(projection, "reward_scalars", _forbidden)
    result = replace(
        _step(1),
        training_metrics={"rl_block_tokens/text": [4, 3], "diagnostics/logprob_ulp": [0.1], "loss": 0.5, **_DRAFT},
        rollout_metrics={"block_metrics": {"tools/calls_per_rollout": 2}, "num_rollouts": 4},
    )
    writer.export_step(serial=0, result=result)
    assert rows == [
        ({"tools/calls_per_rollout": 2}, 0),
        ({"rl_block_tokens/text": 7, "train/logprob_abs_diff_max": 0.1}, 1),
    ]
    assert "mtp/loss" not in events[0]


def test_no_groups_without_artifact_request(tmp_path):
    writer, events, rows = _recording(tmp_path, {})

    class NoRawGroups:
        def __getattr__(self, name):
            if name == "rollout_groups":
                _forbidden()
            return getattr(_step(1), name)

    writer.export_step(serial=0, result=NoRawGroups())
    assert len(rows) == 2 and events[0]["trainer/step"] == 1


@pytest.mark.parametrize("target", ["tensorboard", "wandb", "trackio", None])
def test_only_selected_sdk_is_built(tmp_path, monkeypatch, target):
    from titaninfra.monitoring import experiment, resources
    from titaninfra.utils import wandb

    logging = {name: {"enabled": name == target} for name in ("tensorboard", "wandb", "trackio")}
    config = _make_config(tmp_path, train=_train(tmp_path, logging=logging))
    built, closed = [], []

    def build(name):
        built.append(name)
        return SimpleNamespace(close=lambda: closed.append(name), wandb=SimpleNamespace(run=SimpleNamespace(id="w")))

    monkeypatch.setattr(export.RunTensorBoardConfig, "build", lambda *a, **kw: build("tensorboard"))
    monkeypatch.setattr(export.RLRunWandBConfig, "build", lambda *a, **kw: build("wandb"))
    monkeypatch.setattr(experiment, "TrackioProjection", lambda *a, **kw: build("trackio"))
    monkeypatch.setattr(resources, "ResourceEventReader", _forbidden)
    monkeypatch.setattr(
        wandb, "setup_wandb_env", lambda *a, **kw: None if target == "wandb" and kw["rl"] else _forbidden()
    )
    monkeypatch.setattr(wandb, "save_wandb_run_id", lambda *a, **kw: None if target == "wandb" else _forbidden())
    with ExitStack() as stack:
        output = SimpleNamespace(
            identity=SimpleNamespace(task="rl", run_id="x", attempt=1),
            paths=SimpleNamespace(attempt_root=tmp_path, tensorboard=tmp_path),
            state={"wandb": {}},
            metrics_sink=None,
            stack=stack,
            resume_folders=(),
            monitor=None,
            persist=lambda: None,
        )
        writer = export.build_rl_metrics_exporter(config, output)
        writer.close()
        writer.close()
    assert built == closed == ([] if target is None else [target])


@pytest.mark.parametrize("failed", [False, True])
def test_resources_finish_before_sdk_close_once_even_on_error(tmp_path, monkeypatch, failed):
    writer, events, rows = _recording(
        tmp_path, {"metrics": {"enabled": False}, "diagnostics": {"resources": {"enabled": True}}}
    )
    monkeypatch.setattr(projection, "eval_scalars", _forbidden)
    order = []

    class Reader:
        def read(self, *, force):
            if not order:
                return []
            order.append(("read", force))
            if failed:
                raise RuntimeError("drain failed")
            return [{"system/sample_time": 7.5, "scalars": {"resources/gpu/test": 3}}] if force else []

        def close(self):
            order.append("reader")

    writer.resource_reader = Reader()
    writer._monitor = SimpleNamespace(close=lambda: order.append("monitor"))
    writer._loggers[0].close = lambda: order.append("sdk")
    writer.export_step(serial=0, result=_step(1))
    writer.export_evaluation({"status": "ok", "policy_version": 1})
    assert not rows and len(events) == 2
    if failed:
        with pytest.raises(RuntimeError, match="drain failed"):
            writer.finish_resources()
    else:
        writer.finish_resources()
        assert rows == [({"resources/gpu/test": 3}, 7.5)]
    writer.close()
    writer.close()
    assert order == ["monitor", ("read", True), *([("read", False)] if not failed else []), "reader", "sdk"]


def test_disable_block_ids_preserves_weights_and_masks():
    import numpy as np

    from titaninfra.rl.training import rollout_to_training_documents
    from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn

    completion = Completion(
        token_ids=(3, 4),
        behavior_logprobs=(-0.3, -0.4),
        finish_reason="stop",
        policy_version=0,
        message={"role": "assistant", "content": "ok"},
        request_id="x",
    )
    turn = Turn(completion=completion, prompt_token_ids=(1, 2), token_scales=(0.5, 0.0), block_spans=((0, 2, "text"),))
    rollout = Rollout("sample", 0, RolloutStatus.COMPLETED, (turn,))

    def pack(active):
        (sample,) = rollout_to_training_documents(
            rollout, 1.0, group_index=0, rollout_index=0, collect_block_ids=active
        )
        return sample

    on, off = pack(True), pack(False)
    assert on.block_ids is not None and off.block_ids is None
    for key in ("loss_mask", "loss_weight", "advantage", "logprobs", "token_ids"):
        np.testing.assert_array_equal(getattr(on, key), getattr(off, key))
