"""Observe real Grain CE windows at journal and validation boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.test_grain_block_metrics import _validate_blocks
from tests.test_grain_monitoring_switches import _run, _settings
from titaninfra.engine import grain


@pytest.mark.parametrize("scalars", [False, True])
@pytest.mark.parametrize("failure", ["record", None], ids=["journal_failure", "success"])
def test_block_reduction_follows_durable_journal(tmp_path, monkeypatch, scalars, failure):
    record = grain.record
    committed = []
    reductions = []
    loss_group = object()

    def durable(trainer, *args, **kwargs):
        record(trainer, *args, **kwargs)
        committed.append(trainer)

    def reduce(sums, *, group):
        assert group is loss_group
        reductions.append((len(committed), sums[0, 1:].tolist()))

    monkeypatch.setattr(grain, "record", durable)
    monkeypatch.setattr(grain, "_loss_group", lambda context: loss_group)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    settings = _settings(scalars=scalars, blocks=True)
    rows, (_, snapshots, _, _) = _run(tmp_path, monkeypatch, settings, fail=failure)
    if failure:
        assert len(committed) == 1 and not reductions and not rows
        # Inspect the local accumulator only. The failed trainer cannot run again.
        previous = committed[0]._grain_blocks.flush()
        assert previous["tokens_block/text"] == 1
        assert previous["loss_block/text"] == pytest.approx(snapshots[0][0])
    else:
        assert reductions == [(2, [2, 0, 0, 0])]
        assert len(rows) == 1
        step, values = rows[0]
        assert step == 2 and values["tokens_block/text"] == 2
        assert values["loss_block/text"] == pytest.approx(sum(loss for loss, _ in snapshots) / 2)


def test_training_blocks_start_fresh_after_native_validation(tmp_path, monkeypatch):
    from torchtitan.observability import metrics

    update = grain.update
    sink = Mock()

    def validate_after_first(trainer, *args):
        update(trainer, *args)
        if trainer.engine.num_completed_steps != 1:
            return
        # Only the native validation logger may advance step_last_log.
        processor = trainer.metrics_processor
        processor.log_validation = metrics.MetricsProcessor.log_validation.__get__(processor)
        processor._window_start = 0.0
        processor.parallelism_context = SimpleNamespace(non_data_parallel_size=1)
        processor.device_memory_monitor = Mock()
        processor.device_memory_monitor.get_peak_stats.return_value = SimpleNamespace(
            max_active_gib=0.0, max_active_pct=0.0, max_reserved_gib=0.0, max_reserved_pct=0.0,
        )
        processor.color = metrics.NoColor()
        with monkeypatch.context() as validation:
            validation.setattr(metrics, "_record_time", lambda: 1.0)
            validation.setattr(processor, "loggers", [sink])
            assert _validate_blocks(validation, processor, dp_cp=True, step=1) == [3]
        assert processor.step_last_log == 1

    monkeypatch.setattr(grain, "update", validate_after_first)
    rows, (_, snapshots, _, _) = _run(tmp_path, monkeypatch, _settings(scalars=True, blocks=True))
    sink.log.assert_called_once()
    validation, step = sink.log.call_args.args
    assert step == 1 and validation["eval_tokens_block/text"] == 3
    assert "tokens_block/text" not in validation
    assert len(rows) == 1
    step, report = rows[0]
    assert step == 2 and "eval_tokens_block/text" not in report
    assert report["tokens_block/text"] == report["grain/window_labels"] == 1
    assert report["loss_block/text"] == pytest.approx(snapshots[1][0])
