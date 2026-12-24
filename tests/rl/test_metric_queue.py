from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from titaninfra.config import MetricQueueConfig, RLDiagnosticsConfig
from titaninfra.rl.diagnostics.metric_queue import QueuedLogger
from titaninfra.rl.metrics_export import RLMetricsExporter
from titaninfra.rl.scheduling.controller import RunState, StepResult


def test_queue_binds_worker_settings_before_first_write_only():
    writer = Mock()
    queue = QueuedLogger(writer, MetricQueueConfig())
    receipt = {"execution_source": "trainer_config"}
    try:
        queue.bind_trainer_performance(receipt)
        writer.bind_trainer_performance.assert_called_once_with(receipt)
        writer.log.assert_not_called()
        queue.log({"train/loss": 1.2}, 1)
        with pytest.raises(RuntimeError, match="before queuing"):
            queue.bind_trainer_performance(receipt)
    finally:
        queue.close()
    writer.log.assert_called_once_with({"train/loss": 1.2}, 1)
    writer.bind_trainer_performance.assert_called_once()


def test_queue_config_roundtrip():
    assert "metric_queue" not in RLDiagnosticsConfig().model_dump()
    config = RLDiagnosticsConfig(metric_queue={"max_items": 3})
    assert RLDiagnosticsConfig.model_validate_json(config.model_dump_json()).metric_queue.max_items == 3
    for invalid in ({"max_items": True}, {"max_bytes": 0}, {"timeout_seconds": float("inf")}):
        with pytest.raises(ValueError):
            RLDiagnosticsConfig(metric_queue=invalid)


def test_slow_sink_preserves_journal_order_and_immutable_payloads():
    entered, release = Event(), Event()
    rows, events = [], []

    def slow(metrics, step):
        entered.set()
        assert release.wait(3)
        rows.append((metrics, step))

    sink = SimpleNamespace(log=slow, close=Mock())
    logger = QueuedLogger(sink, MetricQueueConfig(max_items=5))
    exporter = RLMetricsExporter(
        sink=SimpleNamespace(emit=events.append), loggers=[logger], task="rl", run_id="trial", attempt=1
    )
    try:
        for step in (1, 2):
            result = StepResult(RunState.COMMITTED, step, 1, 0, 0, True,
                                checkpoint_saved=False, training_metrics={"loss": 0.25})
            exporter.export_step(serial=step + 3, result=result)
        payload = {"train/loss": 3.0}
        logger.log(payload, 3)
        payload["train/loss"] = -1
        assert entered.wait(1) and not rows
        assert [row["trainer/step"] for row in events] == [1, 2]
        assert all(row["checkpoint_saved"] is False for row in events)
    finally:
        release.set()
        exporter.close()
    assert [step for _, step in rows] == [4, 1, 5, 2, 3]
    assert rows[-1][0]["train/loss"] == 3.0
    sink.close.assert_called_once()


@pytest.mark.parametrize("items,capacity", [(1, 1024), (10, 16)])
def test_inflight_counts_towards_both_budgets(items, capacity):
    entered, release = Event(), Event()

    def blocked(*args):
        entered.set()
        assert release.wait(3)

    sink = SimpleNamespace(log=blocked, close=Mock())
    logger = QueuedLogger(sink, MetricQueueConfig(max_items=items, max_bytes=capacity, timeout_seconds=0.1))
    try:
        logger.log({"x": 1}, 1)
        assert entered.wait(1)
        logger.log({"x": 2}, 2)
        with pytest.raises(TimeoutError, match="shutdown"):
            logger.close()
        sink.close.assert_not_called()
    finally:
        release.set()
    with pytest.raises(RuntimeError, match="1 unconfirmed") as error:
        logger.close()
    assert isinstance(error.value.__cause__, TimeoutError)
    sink.close.assert_called_once()


def test_failed_sink_leaves_training_and_journal_intact():
    sink = Mock()
    sink.log.side_effect = OSError("offline W&B error")
    logger = QueuedLogger(sink, MetricQueueConfig())
    events = []
    healthy = Mock()
    exporter = RLMetricsExporter(
        sink=SimpleNamespace(emit=events.append), loggers=[logger, healthy], task="rl", run_id="trial", attempt=1
    )
    for step in (1, 2, 3):
        result = StepResult(RunState.COMMITTED, step, 1, 0, 0, True, training_metrics={"loss": step})
        exporter.export_step(serial=step, result=result)
    with pytest.raises(RuntimeError, match="6 unconfirmed") as error:
        exporter.close()
    assert isinstance(error.value.__cause__, OSError)
    assert [row["trainer/step"] for row in events] == [1, 2, 3]
    assert healthy.log.call_count == 6
    healthy.close.assert_called_once()
    sink.close.assert_called_once()


@pytest.mark.parametrize("interval", [0, -1, True, float("nan"), float("inf"), "2"])
def test_invalid_flush_target(interval):
    with pytest.raises(ValueError, match="flush_interval_seconds"):
        QueuedLogger(Mock(), MetricQueueConfig(), flush_interval_seconds=interval)


def test_flush_dirty_tensorboard_then_wait_without_polling(monkeypatch):
    from threading import current_thread

    clean_wait = Event()
    calls = []
    sink = SimpleNamespace(
        log=lambda *_: calls.append(("log", current_thread())),
        writer=SimpleNamespace(flush=lambda: calls.append(("flush", current_thread()))),
        close=lambda: calls.append(("close", current_thread())),
    )
    logger = QueuedLogger(sink, MetricQueueConfig(), flush_interval_seconds=0.01)
    original_wait = logger._condition.wait

    def observe_wait(timeout=None):
        if timeout is None and calls and calls[-1][0] == "flush":
            clean_wait.set()
        return original_wait(timeout)

    monkeypatch.setattr(logger._condition, "wait", observe_wait)
    try:
        logger.log({"train/loss": 1.0}, 3)
        assert clean_wait.wait(3)
    finally:
        logger.close()
    assert calls == [(name, logger._worker) for name in ("log", "flush", "close")]


def test_continuous_backlog_flushes_at_deadlines_and_drains_tail(monkeypatch):
    from titaninfra.rl.diagnostics import metric_queue

    now = 0
    events = []

    def write(metrics, step):
        nonlocal now
        events.append(step)
        now += 1

    monkeypatch.setattr(metric_queue, "monotonic", lambda: now)
    sink = SimpleNamespace(
        log=write, flush=lambda: events.append("flush"), close=lambda: events.append("close"), writer=Mock()
    )
    logger = QueuedLogger(sink, MetricQueueConfig(), flush_interval_seconds=2)
    # Fill the queue before the worker can take the first item.
    with logger._condition:
        for step in range(1, 6):
            logger.log({"train/loss": 1.0}, step)
    logger.close()
    assert events == [1, 2, "flush", 3, 4, "flush", 5, "flush", "close"]
    sink.writer.flush.assert_not_called()


def test_flush_failure_accounts_for_dirty_and_unprocessed_batches(monkeypatch):
    from titaninfra.rl.diagnostics import metric_queue

    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(metric_queue, "monotonic", lambda: clock.now)
    sink = SimpleNamespace(
        log=Mock(side_effect=lambda metrics, step: setattr(clock, "now", step)),
        flush=Mock(side_effect=OSError("disk unavailable")),
        close=Mock(),
    )
    logger = QueuedLogger(sink, MetricQueueConfig(), flush_interval_seconds=2)
    with logger._condition:
        for step in (1, 2, 3):
            logger.log({"x": step}, step)
    with pytest.raises(RuntimeError, match="3 unconfirmed") as error:
        logger.close()
    assert isinstance(error.value.__cause__, OSError)
    assert sink.log.call_count == 2
    sink.flush.assert_called_once()
    sink.close.assert_called_once()


def test_stalled_flush_does_not_hold_queue_lock_and_close_is_bounded():
    entered, release = Event(), Event()

    def flush():
        entered.set()
        assert release.wait(5)

    sink = SimpleNamespace(log=Mock(), flush=flush, close=Mock())
    logger = QueuedLogger(sink, MetricQueueConfig(timeout_seconds=0.2), flush_interval_seconds=0.01)
    try:
        logger.log({"x": 1}, 1)
        assert entered.wait(3)
        logger.log({"x": 2}, 2)
        with pytest.raises(TimeoutError, match="shutdown"):
            logger.close()
        sink.close.assert_not_called()
    finally:
        release.set()
        logger.close()
    assert sink.log.call_count == 2
    sink.close.assert_called_once()


def test_legacy_and_non_flushable_sinks_never_set_deadlines(monkeypatch):
    from titaninfra.rl.diagnostics import metric_queue

    clock = Mock(side_effect=AssertionError("unexpected timer"))
    monkeypatch.setattr(metric_queue, "monotonic", clock)
    legacy = Mock()
    plain = SimpleNamespace(log=Mock(), close=Mock())
    for sink, interval in ((legacy, None), (plain, 1)):
        logger = QueuedLogger(sink, MetricQueueConfig(), flush_interval_seconds=interval)
        logger.log({"x": 1}, 1)
        logger.close()
        sink.close.assert_called_once()
    legacy.flush.assert_not_called()
    clock.assert_not_called()
