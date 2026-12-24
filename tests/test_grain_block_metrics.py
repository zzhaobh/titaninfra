import json
from contextlib import closing
from pathlib import Path

import pytest
import torch

from titaninfra.config import BlockMetricsConfig, StreamConfig


def test_blocks(tmp_path):
    from titaninfra.data.block_metrics import BlockWindow
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.data.sft.dispatch import tokenize_sample
    from titaninfra.engine.grain import Processor

    options = BlockMetricsConfig(enabled=True)
    root = Path(__file__).parent / "fixtures/tokenizers/qwen3"
    factory = Processor(str(root), True)
    tok = factory()
    row = dict(
        messages=[
            dict(role="user", content="hello"),
            dict(
                role="assistant",
                blocks=[
                    dict(type="thinking", text="why"),
                    dict(type="text", text="done"),
                    dict(type="tool_use", name="foo", id="a", input={}, weight=0.5),
                ],
            ),
        ]
    )
    path = tmp_path / "chat.jsonl"
    path.write_text((json.dumps(row) + "\n") * 2)
    ref = tokenize_sample(row, tok, family="qwen3", sft_mask_mode="manual")
    n = len(ref.input_ids)
    size = 2 * n - 1
    stream = StreamConfig(
        local=str(path),
        stream_id="x",
        data_type="messages",
        tokenizer_name="qwen3",
        pack_strategy="full_sample",
        sft_mask_mode="manual",
    )

    def build(opt):
        cfg = GrainLoader.Config(
            streams=[stream],
            processors=[factory],
            asset_files=[(str(root / "tokenizer.json"),)],
            steps=1,
            shuffle=False,
            label_vocab_size=151936,
            pad_id=tok.pad_token_id,
            weighted=True,
            block_metrics=opt,
        )
        return cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=size,
            num_tokens_per_microbatch=size,
        )

    with closing(build(None)) as off, closing(build(options)) as on:
        u = on.prepare_step()
        assert u == off.prepare_step()
        b = next(iter(on))
        a = next(iter(off))
        for key in ("input", "labels", "positions", "padding_mask"):
            assert torch.equal(getattr(a, key), getattr(b, key))
        kw = b.to_input_dict("cpu")["loss_kwargs"]
        ids = kw["block_type_ids"]
        assert ids.dtype == torch.uint8 and torch.equal(ids > 0, b.labels != -100)
        for word, k in [("why", 2), ("done", 1), ("<tool_call>", 3), ("<|im_end|>", 4)]:
            matches = [i for i, x in enumerate(b.labels.tolist()) if x == tok.convert_tokens_to_ids(word)]
            assert len(matches) == 2 and all(ids[i] == k for i in matches)
        on.commit(0)
        off.commit(0)
        assert off.state_dict() == on.state_dict()
    window = BlockWindow(options)
    loss = WeightedCELoss(None)
    pred = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 1.0]], requires_grad=True)
    labels = torch.tensor([0, 0, 1, -100])
    weights = torch.tensor([1.0, 0.5, 1.0, 0.0])
    expected = torch.nn.functional.cross_entropy(pred, labels, reduction="none")
    gold = (expected * weights).sum() / 3
    with window.capture():
        actual = sum(
            loss(
                pred[sl], labels[sl], 3, weights[sl], block_type_ids=torch.tensor([1, 3, 1, 0], dtype=torch.uint8)[sl]
            )[0]
            for sl in [slice(1), slice(1, None)]
        )
    torch.testing.assert_close(torch.autograd.grad(actual, pred)[0], torch.autograd.grad(gold, pred)[0])
    torch.testing.assert_close(actual, gold)
    stats = window.flush()
    assert stats["loss_block/text"] == pytest.approx(float(expected.detach()[[0, 2]].mean()))
    assert stats["token_ratio/text"] == pytest.approx(2 / 3)
    assert stats["loss_contribution/tool_use"] == pytest.approx(float(expected.detach()[1]) / 6)
    assert "loss_block/stop" not in stats and stats["tokens_block/stop"] == 0


@pytest.mark.parametrize("scalars", [True, False])
def test_validation_log(scalars):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from titaninfra.data.grain_workers import Group
    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.engine.grain import DenseValidator

    class Model(torch.nn.Linear):
        def preprocess_inputs(self, batch, **kwargs):
            return batch["x"], batch["y"], {}, batch["loss_kwargs"]

    model = Model(2, 2, bias=False)
    model.weight.data.copy_(torch.eye(2))

    class Loader:
        group = Group()
        index = 0

        def __iter__(self):
            for n in [1, 2]:
                self.info = NS(global_input_tokens=n, global_loss_tokens=n)
                self.index += 1
                yield NS(
                    to_input_dict=lambda device, n=n: dict(
                        x=torch.zeros(n, 2),
                        y=torch.zeros(n, dtype=torch.long),
                        loss_kwargs=dict(loss_weights=torch.ones(n), block_type_ids=torch.ones(n, dtype=torch.uint8)),
                    )
                )

        def close(self):
            pass

    logger = Mock(scalars_enabled=scalars)
    validator = NS(
        dl_config=NS(build=lambda **kwargs: Loader(), block_metrics=BlockMetricsConfig(enabled=True)),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        seq_len=2,
        num_tokens_per_microbatch=2,
        vision_processor=None,
        metrics_processor=logger,
        parallelism_context=NS(activate_spmd=nullcontext),
        parallelism=None,
        loss_fn=WeightedCELoss(None),
        config=NS(steps=2),
    )
    DenseValidator.validate(validator, [model], 7)
    assert model.training
    if scalars:
        logger.log_validation.assert_called_once()
        logger.log_blocks.assert_not_called()
        extra = logger.log_validation.call_args.kwargs["extra_metrics"]
    else:
        logger.reset.assert_not_called()
        logger.log_validation.assert_not_called()
        logger.log_blocks.assert_called_once()
        extra, step = logger.log_blocks.call_args.args
        assert step == 7 and "validation_metrics/weight_sum" not in extra
    assert extra["eval_tokens_block/text"] == 3
    assert extra["eval_loss_block/text"] == pytest.approx(0.69314718)


@pytest.mark.parametrize("trim", [False, True])
def test_train_log_async_flushes_after_forward_before_optimization(monkeypatch, trim):
    import json
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from titaninfra.data.grain_workers import Group
    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.engine.grain import dense_step

    events = []
    logger = Mock(spec_set=["step_last_log", "should_log", "reset", "flush", "log_async", "_pending"])
    logger._pending = None
    logger.step_last_log = 0
    logger.should_log.side_effect = [False, True]
    logger.flush.side_effect = lambda: events.append("flush")

    def queue(*args, **kwargs):
        logger._pending = object()
        events.append("log_async")

    logger.log_async.side_effect = queue
    optim = Mock(ema=None, _is_first_step_call=False)
    optim.optimizers.step.side_effect = lambda: events.append("optimizer")
    optim.parallelism_context.get_optional_mesh.return_value = None
    optim.gradient_clipper.clip_grad_norm_.return_value = torch.tensor(1.0)
    ce = WeightedCELoss(None)

    def forward_backward(microbatch_groups, global_loss_token_counts, **kwargs):
        n = int(global_loss_token_counts)
        assert kwargs["global_routing_token_counts"].tolist() == [n + 1]
        assert getattr(microbatch_groups[0][0], "trimmed", False) == trim
        pred = torch.zeros(n, 2, requires_grad=True)
        loss, _ = ce(
            pred,
            torch.zeros(n, dtype=torch.long),
            global_loss_token_counts,
            torch.ones(n),
            block_type_ids=torch.full((n,), 3, dtype=torch.uint8),
        )
        loss.backward()
        events.append("forward_backward")
        return NS(loss=loss.detach(), num_flops=1)

    engine = NS(
        num_completed_steps=0,
        forward_backward=forward_backward,
        device=torch.device("cpu"),
        optim=optim,
        loss=torch.tensor(1.0),
        checkpointer=Mock(),
    )
    trainer = NS(
        engine=engine,
        metrics_processor=logger,
        dataloader=NS(group=Group(), cfg=NS(block_metrics=BlockMetricsConfig(enabled=True))),
    )
    if trim:
        from titaninfra.data import grain_trim

        def shorten(groups, *, loader, update, alignment):
            assert loader is trainer.dataloader and alignment == 128
            assert len(groups) == 1 and groups[0][0].loss_token_counts == update.global_loss_tokens
            return [[NS(trimmed=True)]], {"executed_slots_per_rank": 4}

        trainer.grain_trim_alignment = 128
        monkeypatch.setattr(grain_trim, "trim_microbatch_groups", shorten)
    committed = 0
    trainer.dataloader.state_dict = lambda: {
        "data_plan": json.dumps({"planner": {"trained": {"chat": [committed, committed, 0]}}}).encode()
    }
    for i, n in enumerate([1, 3]):
        u = NS(
            step=i,
            gas=1,
            global_input_tokens=n + 1,
            global_loss_tokens=n,
            rank_inputs=[n + 1],
            rank_losses=[n],
            physical_slots=6,
        )
        batch = NS(loss_token_counts=n, routing_token_counts=torch.tensor([n + 1]))
        dense_step(trainer, iter([batch]), u, {})
        committed += n + 1
        assert engine.num_completed_steps == i + 1
    assert events == [
        "forward_backward",
        "optimizer",
        "forward_backward",
        "optimizer",
        "log_async",
    ]
    logger.log_async.assert_called_once()
    step, avg, maximum, norm = logger.log_async.call_args.args
    assert all(torch.is_tensor(value) for value in (avg, maximum, norm))
    assert step == 2
    assert float(avg) == pytest.approx(0.69314718)
    assert float(maximum) == pytest.approx(0.69314718)
    assert float(norm) == 1.0
    logged = logger.log_async.call_args.kwargs
    assert logged["num_flops"] == 2
    assert int(logged["trace_scalars"]["global_valid_tokens"]) == 3
    metrics = logged["extra_metrics"]
    assert metrics["n_tokens_seen"] == 6
    assert metrics["tokens_block/tool_use"] == 4 and metrics["loss_block/tool_use"] == pytest.approx(0.69314718)

    assert metrics["grain/window_inputs"] == 6
    assert metrics["grain/window_labels"] == 4
    assert metrics["grain/window_slots"] == 12
    assert metrics["grain/window_steps"] == 2
    assert metrics["grain/fill_ratio"] == 0.5
    if trim:
        assert metrics["grain/window_executed_slots"] == 8
        assert metrics["grain/executed_fill_ratio"] == 0.75
        assert metrics["grain/trimmed_slots"] == 4
    else:
        assert "grain/window_executed_slots" not in metrics

    # Simulate the next window after the processor has recorded step two.
    logger.step_last_log = 2
    logger.should_log.side_effect = [True]
    dense_step(trainer, iter([batch]), u, {})
    assert events[-4:] == ["forward_backward", "flush", "optimizer", "log_async"]
    next_window = logger.log_async.call_args.kwargs["extra_metrics"]
    assert next_window["grain/window_steps"] == 1
    assert next_window["grain/window_inputs"] == 4
    assert next_window["grain/window_labels"] == 3
    assert next_window["grain/window_slots"] == 6
    if trim:
        assert next_window["grain/window_executed_slots"] == 4
        assert next_window["grain/executed_fill_ratio"] == 1.0


def test_grain_throughput_uses_the_original_async_window():
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from titaninfra.monitoring.ordinary import GrainThroughput

    sink = Mock()
    observer = GrainThroughput(NS(task="sft", run_id="local", attempt=3), sink)
    observer.log({"validation_metrics/loss": 0.1}, 2)
    sink.emit.assert_not_called()
    metrics = {
        "throughput(tps)": 50.0,
        "time_metrics/end_to_end(s)": 0.5,
        "grain/window_steps": 2,
        "grain/window_inputs": 100,
        "grain/window_labels": 20,
        "grain/window_slots": 400,
        "grain/fill_ratio": 0.25,
    }
    observer.log(metrics, 4)
    assert metrics["throughput(tps)"] == 50.0
    assert metrics["grain/inputs_per_second"] == 100
    assert metrics["grain/labels_per_second"] == 20
    assert metrics["grain/slots_per_second"] == 400
    row = sink.emit.call_args.args[0]
    assert row["step"] == 4 and row["attempt"] == 3
    assert row["scalars"]["grain/window_seconds"] == 1.0
    assert row["scalars"]["grain/fill_ratio"] == 0.25
    assert row["scalars"]["grain/labels_per_second"] == 20
