"""Scalar policy, transactional CE counters and the final partial window."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import LoggingConfig, MetricsConfig, StreamConfig
from titaninfra.monitoring import stream_loss
from titaninfra.monitoring.stream_loss import (
    STREAM_SUMS,
    StreamLossWindow,
    active_stream_window,
    emit_stream_metrics,
    resolve_stream_loss,
    stream_sums,
)


@pytest.mark.parametrize("bad", [0, 1, "false", [], {}])
def test_switch_is_strict_even_on_nested_edits(bad):
    logging = LoggingConfig(metrics=MetricsConfig())
    with pytest.raises(ValidationError, match="stream_loss"):
        logging.model_copy(update={"metrics": {"stream_loss": bad}})
    assert logging.metrics.stream_loss is None
    assert logging.model_dump()["metrics"] == {}


def test_loader_order_and_independent_validation(monkeypatch):
    model = make_test_model_config(name="qwen3/0.6B")
    streams = [StreamConfig(local="train/z"), StreamConfig(local="train/y", stream_id="a")]
    train = make_test_train_config(data_loading="streaming", val_streams=[StreamConfig(local="eval/y")], eval_steps=1)
    monkeypatch.setattr(stream_loss, "_AUTO_PATHS", frozenset())
    assert resolve_stream_loss(streams, train, model).reason
    monkeypatch.setattr(stream_loss, "_AUTO_PATHS", {("streaming", False), ("streaming", True)})
    assert resolve_stream_loss(streams, train, model).ids == ("z", "a")
    assert resolve_stream_loss(streams, train, model, validation=True).reason == "single stream"
    train = train.model_copy(update={"logging": {"metrics": {"stream_loss": True}}})
    assert resolve_stream_loss(streams, train, model, validation=True).ids == ("y",)
    with pytest.raises(ValueError, match="stream_id"):
        resolve_stream_loss([*streams, StreamConfig(local="second/z")], train, model)


@pytest.mark.parametrize(
    "config",
    [
        {"enabled": False, "metrics": {"stream_loss": True}},
        {"metrics": {"enabled": False, "stream_loss": True}},
        {"metrics": {"stream_loss": False}},
    ],
)
def test_disabled_never_binds_names_or_allocates(config, monkeypatch):
    train = make_test_train_config(logging=config)
    model = make_test_model_config(name="qwen3/0.6B")
    monkeypatch.setattr(torch, "zeros", Mock(side_effect=AssertionError))
    policy = resolve_stream_loss([Mock(spec=[]), Mock(spec=[])], train, model)
    assert not policy.enabled and policy.reason


def test_graph_replay_requires_explicit_off_when_auto_would_capture():
    train = make_test_train_config(data_loading="full_preload", logging={"metrics": {"stream_loss": True}})
    streams = [StreamConfig(local="books")]
    model = make_test_model_config(name="qwen3/0.6B")
    with pytest.raises(ValueError, match="accelerator_graph"):
        resolve_stream_loss(streams, train, model)
    assert resolve_stream_loss(streams, train.model_copy(update={"accelerator_graph": "off"}), model).enabled


@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
def test_explicit_grain_replay_can_bind_two_streams(mode):
    train = make_test_train_config(
        steps=4, grain_end_policy="infinite", accelerator_graph=mode, logging={"metrics": {"stream_loss": True}}
    )
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    streams = [StreamConfig(local="books"), StreamConfig(local="code")]
    assert resolve_stream_loss(streams, train, model).ids == ("books", "code")
    assert stream_loss.stream_loss_skip_reason(train, model, validation=True)
    default = make_test_train_config(steps=4, grain_end_policy="infinite", accelerator_graph=mode)
    assert not resolve_stream_loss(streams, default, model).enabled


def test_unweighted_chunk_masks_shared_ce_once_and_preserves_distinct_weights():
    from torch.utils._python_dispatch import TorchDispatchMode

    operations = []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            operations.append(func)
            return func(*args, **(kwargs or {}))

    ids = torch.tensor([0, 0, 1, -1], dtype=torch.int32)
    labels = torch.tensor([1, -100, 2, -100])
    ce = torch.tensor([2.0, torch.nan, 3.0, torch.inf], requires_grad=True)
    with Observe():
        sums = stream_sums(ids, ce, ce, labels, count=2)
    assert operations.count(torch.ops.aten.masked_fill.Scalar) == 1
    assert operations.count(torch.ops.aten.bitwise_not.default) == 1
    assert torch.ops.aten._local_scalar_dense.default not in operations
    assert not sums.requires_grad and sums.dtype == torch.float64
    assert sums.tolist() == [[1, 1, 0, 0], [2, 3, 0, 0], [2, 3, 0, 0], [2, 1, 1, 0]]
    assert ce[1].isnan() and ce[3].isinf()
    # A distinct objective tensor must still be honored even without an explicit weight mask.
    distinct = stream_sums(ids, ce, ce * 2, labels, count=2)
    assert distinct[2].tolist() == [4, 6, 0, 0] and not distinct.requires_grad


def test_replay_consumes_native_chunk_sums_once_before_buffer_reuse():
    from torchtitan.components.loss import combine_loss_metrics

    window = StreamLossWindow(("a", "b"), device="cpu", replay=True)
    ids = torch.tensor([0, 1, -1, 1])
    labels = torch.tensor([1, 2, -100, 1])
    ce = torch.tensor([2.0, 4.0, 99.0, 6.0], requires_grad=True)
    chunks = [
        {STREAM_SUMS: stream_sums(ids[s], ce[s], ce[s], labels[s], count=2)}
        for s in (slice(0, 2), slice(2, 4))
    ]
    first = combine_loss_metrics(chunks)
    second = {**chunks[0], "other/mean": torch.tensor(3.0)}
    window.consume_replay([[first], [second]], groups=2)
    first[STREAM_SUMS].fill_(float("nan"))
    second[STREAM_SUMS].zero_()
    window.commit(7)
    metrics = window.flush()
    assert metrics["tokens_stream/a"] == 2 and metrics["tokens_stream/b"] == 3
    assert metrics["loss_stream/a"] == 2 and metrics["loss_stream/b"] == pytest.approx(14 / 3)
    assert metrics["loss_contribution_stream/a"] == pytest.approx(4 / 7)
    assert metrics["loss_contribution_stream/b"] == pytest.approx(14 / 7)
    assert STREAM_SUMS not in metrics and window.flush() == {}


def test_replay_rejects_partial_or_malformed_results_without_pending_counts():
    window = StreamLossWindow(("a", "b"), device="cpu", replay=True)
    row = {STREAM_SUMS: torch.ones(4, 4, dtype=torch.float64)}
    for bad in (None, [], [row, row], [None], [{}], [{STREAM_SUMS: None}], [{STREAM_SUMS: row[STREAM_SUMS][:, :1]}]):
        with pytest.raises(ValueError, match="stream"):
            window.consume_replay([[row], bad], groups=2)
        assert not window._pending.any()
    with pytest.raises(ValueError, match="groups"):
        window.consume_replay([[row]], groups=2)
    with pytest.raises(ValueError, match="groups"):
        window.consume_replay([], groups=0)
    with pytest.raises(RuntimeError, match="replay"):
        StreamLossWindow(("a", "b"), device="cpu").consume_replay([[row]], groups=1)
    with pytest.raises(RuntimeError, match="replay"):
        window.observe(None, None, None, None)


def test_failed_capture_is_discarded_and_validation_does_not_consume_training():
    train = StreamLossWindow(("a", "b"), device="cpu")
    val = StreamLossWindow(("dev",), device="cpu")
    ce = torch.tensor([3.0, 1.0], requires_grad=True)
    ids = torch.tensor([0, 1], dtype=torch.int32)
    labels = torch.tensor([1, 2])
    with train.capture():
        train.observe(ids, ce, ce * 2, labels, torch.full_like(ce, 2))
        train.commit(torch.tensor(4))
        with val.capture():
            assert active_stream_window() is val
            val.observe(ids * 0, ce, ce, labels)
            val.commit(0)
        assert active_stream_window() is train
    assert active_stream_window() is None
    with pytest.raises(RuntimeError, match="abort"):
        with train.capture():
            train.observe(ids, ce, ce, labels)
            raise RuntimeError("abort")
    assert val.flush(validation=True) == {"eval_loss_stream/dev": 2}
    train.observe(ids, ce, ce, torch.tensor([1, -100]))
    train.commit(1)
    assert not train._sums.requires_grad
    assert train.flush() == {
        "loss_stream/a": 3,
        "loss_stream/b": 1,
        "tokens_stream/a": 2,
        "tokens_stream/b": 1,
        "ratio_stream/a": 2 / 3,
        "ratio_stream/b": 1 / 3,
        "input_ratio_stream/a": 0.5,
        "input_ratio_stream/b": 0.5,
        "loss_contribution_stream/a": 9 / 5,
        "loss_contribution_stream/b": 2 / 5,
    }
    assert train.flush() == {}


def test_compiled_stream_sums_are_consumed_before_reusing_the_output():
    measure = torch.compile(stream_sums, backend="eager", fullgraph=True)
    window = StreamLossWindow(("books", "chat"), device="cpu")

    def run(ids, ce, labels, weights):
        ce = torch.tensor(ce, requires_grad=True)
        weights = torch.tensor(weights)
        return measure(torch.tensor(ids), ce, ce * weights, torch.tensor(labels), weights, count=2)

    with window.capture():
        # Warmup is never handed to the window.
        run([0] * 6, [42.0] * 6, [1] * 6, [1.0] * 6)
        buffer = run(
            [0, 1, 1, -1, 0, 0], [2.0, 4, 7, 8, 11, 3], [7, 3, -100, -100, 4, 2], [1.0, 0.5, 1, 0, 0, 2]
        )
        assert buffer.shape == (4, 4) and buffer.dtype == torch.float64 and not buffer.requires_grad
        window.add_sums(buffer)
        buffer.copy_(run(
            [1, 1, 0, 0, -1, -1], [1.0, 3, 8, 2, 0, 0], [4, -100, 1, -100, -100, -100], [2.0, 1, 0.5, 1, 0, 0]
        ))
        window.add_sums(buffer)
        buffer.fill_(float("nan"))
    window.commit(8)
    assert window.flush() == pytest.approx({
        "tokens_stream/books": 3, "tokens_stream/chat": 2,
        "loss_stream/books": 13 / 3, "loss_stream/chat": 5 / 2,
        "loss_contribution_stream/books": 12 / 8, "loss_contribution_stream/chat": 4 / 8,
        "ratio_stream/books": 3 / 5, "ratio_stream/chat": 2 / 5,
        "input_ratio_stream/books": 5 / 9, "input_ratio_stream/chat": 4 / 9,
    })


def test_stream_sums_abort_and_reject_incompatible_buffers():
    window = StreamLossWindow(("a", "b"), device="cpu")
    with pytest.raises(ValueError, match="stream sums"):
        window.add_sums(torch.ones(4, 1, dtype=torch.float64))
    with pytest.raises(ValueError, match="stream sums"):
        window.add_sums(torch.ones(4, 4, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="abort"):
        with window.capture():
            window.add_sums(torch.ones(4, 4, dtype=torch.float64))
            raise RuntimeError("abort")
    window.commit(0)
    assert window.flush() == {"tokens_stream/a": 0, "tokens_stream/b": 0}


def test_one_collective_includes_empty_peer_and_counts_denominator_once(monkeypatch):
    owner, empty = (StreamLossWindow(("a", "b"), device="cpu") for _ in range(2))
    labels = torch.tensor([1, -100, 1])
    ids = torch.tensor([0, -1, 1])
    ce = torch.tensor([3.0, 0.0, 1.0])
    owner.observe(ids, ce, ce, labels, torch.tensor([1.0, 1.0, 0.0]))
    owner.commit(2)
    empty.commit(2)
    group = object()
    reduce = Mock(side_effect=lambda sums, group: sums.add_(owner._sums))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    metrics = empty.flush(group=group)
    assert reduce.call_count == 1 and reduce.call_args.kwargs == {"group": group}
    assert metrics["loss_contribution_stream/a"] == 1.5
    assert metrics["loss_contribution_stream/b"] == metrics["ratio_stream/b"] == metrics["tokens_stream/b"] == 0
    assert "loss_stream/b" not in metrics
    empty.commit(0)
    assert empty.flush() == {"tokens_stream/a": 0, "tokens_stream/b": 0}


def test_missing_ce_is_not_reported_as_an_empty_stream():
    window = StreamLossWindow(("a",), device="cpu")
    window.commit(4)
    with pytest.raises(RuntimeError, match="no main CE"):
        window.flush()


def test_invalid_owner_and_shape_are_not_silently_dropped():
    window = StreamLossWindow(("a",), device="cpu")
    ce = torch.tensor([1.0])
    with pytest.raises(ValueError, match="stream_ids"):
        window.observe(torch.tensor([0, 0]), ce, ce, torch.tensor([1]))
    window.observe(torch.tensor([-1]), ce, ce, torch.tensor([1]))
    window.commit(1)
    with pytest.raises(ValueError, match="stream_ids"):
        window.flush()


def test_partial_window_reaches_each_existing_scalar_owner_once():
    loggers = [Mock() for _ in range(3)]
    processor = SimpleNamespace(loggers=loggers)
    values = {"loss_stream/books": 1.2}
    emit_stream_metrics(processor, values, 13)
    emit_stream_metrics(processor, {}, 13)
    for logger in loggers:
        logger.log.assert_called_once_with(values, 13)
