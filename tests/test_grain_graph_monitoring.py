"""Grain execution receipts and stream ownership at recipe and worker binding."""

from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from titaninfra.config import StreamConfig
from titaninfra.config._execution import grain_graph_schedule, resolve_execution
from titaninfra.monitoring.experiment import performance_hparams
from titaninfra.monitoring.stream_loss import resolve_stream_loss, stream_loss_skip_reason


def _inputs(*, cumulative=False, **overrides):
    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    train = recipe(
        steps=4, seq_len=128, grain_end_policy="infinite",
        grain_budget_policy="cumulative" if cumulative else "exact", **overrides,
    )
    packing = dict(pack_strategy="sentence_boundary", sentence_end_tokens=["."]) if cumulative else {}
    streams = [StreamConfig(local=f"train/{name}", tokenizer_name="qwen3", **packing) for name in ("books", "code")]
    return model, train, streams


def test_grain_pending_auto_does_not_report_eager_flags():
    model, train, _ = _inputs()
    pending = resolve_execution(train, model)
    assert pending.pending
    for config in (None, SimpleNamespace(training=pending)):
        record = performance_hparams(model, train, trainer_config=config)
        assert record["execution_source"] == "recipe"
        assert record["requested"]["accelerator_graph"] == "auto"
        assert record["resolved"].keys().isdisjoint({
            "accelerator_graph", "disable_accelerator_graphs", "accelerator_graph_per_microbatch_group",
        })
    blocked = train.model_copy(update={"preprocess_microbatch_groups_lazily": True})
    assert performance_hparams(model, blocked)["resolved"]["accelerator_graph"] == "off"


@pytest.mark.parametrize("cumulative,mode", [(False, "all_groups"), (True, "per_group")])
def test_grain_auto_monitoring_distinguishes_old_eager_cursor_from_new_capture(cumulative, mode):
    model, train, streams = _inputs(cumulative=cumulative, logging={"metrics": {"stream_loss": True}})
    before = train.model_dump_json()
    for saved, expected in ((None, mode), ({}, "off")):
        execution = resolve_execution(train, model, streams=streams, graphs_supported=True, saved_schedule=saved)
        assert not execution.pending and execution.mode == expected
        record = performance_hparams(model, train, trainer_config=SimpleNamespace(training=execution))
        assert record["execution_source"] == "trainer_config"
        assert record["requested"]["accelerator_graph"] == "auto"
        assert record["resolved"]["accelerator_graph"] == expected
        assert resolve_stream_loss(streams, train, model, execution=execution).ids == ("books", "code")
    assert train.model_dump_json() == before


@pytest.mark.parametrize("mode", ["all_groups", "per_group"])
@pytest.mark.parametrize("request_mode", ["auto", "explicit"])
def test_grain_bound_replay_keeps_stream_loss_opt_in(monkeypatch, mode, request_mode):
    requested = mode if request_mode == "explicit" else "auto"
    model, train, streams = _inputs(accelerator_graph=requested)
    enabled = train.model_copy(update={"logging": {"metrics": {"stream_loss": True}}})
    original = train.model_copy(update={"accelerator_graph": mode})
    saved = grain_graph_schedule(original, model, dp=1, target=train.global_batch_size * train.seq_len)
    execution = resolve_execution(train, model, streams=streams, graphs_supported=True, saved_schedule=saved)
    assert not execution.pending and execution.mode == mode
    config = SimpleNamespace(training=execution)

    def unexpected(*args, **kwargs):
        pytest.fail("bound monitoring must reuse the worker's decision")

    monkeypatch.setattr("titaninfra.config._execution.resolve_execution", unexpected)
    record = performance_hparams(model, train, trainer_config=config)
    assert record["requested"]["accelerator_graph"] == requested
    assert record["resolved"]["accelerator_graph"] == mode
    assert not resolve_stream_loss(streams, train, model, execution=execution).enabled
    assert resolve_stream_loss(streams, enabled, model, execution=execution).ids == ("books", "code")
    assert stream_loss_skip_reason(enabled, model, validation=True, execution=execution)
