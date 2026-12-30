import json
from contextlib import closing
from pathlib import Path

import pytest
import torch

from titaninfra.config import BlockMetricsConfig, StreamConfig


def test_no_block_work_outside_a_live_window(monkeypatch):
    from titaninfra.data import block_metrics

    def unexpected(*args):
        pytest.fail("disabled monitoring ran the block counter")

    monkeypatch.setattr(block_metrics, "_scatter_block_sums", unexpected)
    block_metrics.observe(None, None, None, None, None)


def test_block_sums_reuse_abort_and_weighted_denominator():
    from titaninfra.data.block_metrics import BlockWindow, block_sums, observe

    window = BlockWindow(BlockMetricsConfig(enabled=True))
    ids = torch.tensor([1, 2, 3, 4, 4, 0], dtype=torch.uint8)
    labels = torch.tensor([1, 1, 1, -100, 1, -100])
    weights = torch.tensor([1.0, 0.5, 0.0, 1.0, 2.0, 0.0])
    ce = torch.tensor([1.0, 2, 3, 9, 11, 4], requires_grad=True)
    args = (ids, ce, ce * weights, labels, weights)
    with pytest.raises(RuntimeError, match="abort"):
        with window.capture():
            observe(*args)
            raise RuntimeError("abort")
    assert window.sums is None

    measure = torch.compile(block_sums, backend="eager", fullgraph=True)
    with window.capture():
        buffer = measure(*args)
        assert buffer.shape == (3, 5) and buffer.dtype == torch.float64 and not buffer.requires_grad
        window.add_sums(buffer)
        buffer.zero_()
    with pytest.raises(RuntimeError, match="abort"):
        with window.capture():
            window.add_sums(measure(*args))
            raise RuntimeError("abort")
    with pytest.raises(ValueError, match="block sums"):
        window.add_sums(buffer[:, :1])
    with pytest.raises(ValueError, match="block sums"):
        window.add_sums(buffer.float())
    with window.capture():
        buffer.copy_(measure(ids, ce, ce * weights, torch.full_like(labels, -100), weights))
        window.add_sums(buffer)
        buffer.fill_(float("nan"))
    stats = window.flush()
    assert stats["tokens_block/text"] == stats["tokens_block/thinking"] == stats["tokens_block/stop"] == 1
    assert stats["tokens_block/tool_use"] == 0 and "loss_block/tool_use" not in stats
    assert stats["loss_block/thinking"] == 2
    assert stats["loss_contribution/thinking"] == pytest.approx(1 / 3)
    assert stats["loss_contribution/stop"] == pytest.approx(22 / 3)


def test_checkpoint_recomputation_does_not_recount_returned_ce_sums():
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

    from titaninfra.data.block_metrics import BlockWindow, block_sums
    from titaninfra.monitoring.stream_loss import StreamLossWindow, stream_sums

    stream = StreamLossWindow(("left", "right"), device="cpu")
    blocks = BlockWindow(BlockMetricsConfig(enabled=True))
    logits = torch.tensor([[1.0, 3], [2.0, 1], [2.0, 5], [4.0, 2]], requires_grad=True)
    owners = torch.tensor([0, 1, 0, -1], dtype=torch.int32)
    ids = torch.tensor([1, 2, 4, 0], dtype=torch.uint8)
    labels = torch.tensor([1, 0, 1, -100])
    weights = torch.tensor([1.0, 0.5, 0.0, 0.0])
    calls = 0

    def objective(scores):
        nonlocal calls
        ce = torch.nn.functional.cross_entropy(scores, labels, reduction="none")
        weighted = ce * weights
        streams = stream_sums(owners, ce, weighted, labels, weights, count=2)
        groups = block_sums(ids, ce, weighted, labels, weights)
        calls += 1
        return weighted.sum() / 4, streams, groups

    with stream.capture(), blocks.capture():
        with set_checkpoint_early_stop(False):
            loss, streams, groups = checkpoint(objective, logits, use_reentrant=False)
        loss.backward()
        assert calls == 2
        stream.add_sums(streams)
        blocks.add_sums(groups)
    stream.commit(4)
    measured, by_block = stream.flush(), blocks.flush()

    ref = logits.detach().clone().requires_grad_()
    expected = -ref.log_softmax(-1)[[0, 1], [1, 0]]
    gold = (expected[0] + 0.5 * expected[1]) / 4
    gold.backward()
    torch.testing.assert_close(logits.grad, ref.grad)
    torch.testing.assert_close(loss, gold)
    assert measured["tokens_stream/left"] == measured["tokens_stream/right"] == 1
    assert by_block["tokens_block/text"] == by_block["tokens_block/thinking"] == 1
    assert measured["loss_stream/right"] == pytest.approx(expected[1].item())
    assert measured["loss_contribution_stream/right"] == pytest.approx(expected[1].item() / 8)
    assert by_block["loss_contribution/thinking"] == pytest.approx(expected[1].item() / 4)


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


def _block_context(monkeypatch, *, dp_cp):
    """TP replicas see the same labels. Only the loss mesh has distinct token shards."""
    from contextlib import nullcontext
    from types import SimpleNamespace as NS

    loss_group = object()
    mesh = NS(get_group=lambda: loss_group) if dp_cp else None
    counts = []

    def get_mesh(name):
        assert name == "loss"
        return mesh

    def reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None):
        assert dp_cp and group is loss_group, "block counts must exclude TP replicas"
        if op == torch.distributed.ReduceOp.MIN:
            return  # The optimizer votes on finite loss and gradient norm.
        assert op == torch.distributed.ReduceOp.SUM
        counts.append(int(tensor[0, 1:].sum()))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    return NS(activate_spmd=nullcontext, tp_enabled=not dp_cp, cp_enabled=dp_cp, get_optional_mesh=get_mesh), counts


def _validate_blocks(monkeypatch, logger, *, dp_cp, step):
    from types import SimpleNamespace as NS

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
                    labels=torch.zeros(n, dtype=torch.long),
                    to_input_dict=lambda device, n=n: dict(
                        x=torch.zeros(n, 2),
                        y=torch.zeros(n, dtype=torch.long),
                        loss_kwargs=dict(loss_weights=torch.ones(n), block_type_ids=torch.ones(n, dtype=torch.uint8)),
                    )
                )

        def close(self):
            pass

    context, counts = _block_context(monkeypatch, dp_cp=dp_cp)
    validator = NS(
        dl_config=NS(build=lambda **kwargs: Loader(), block_metrics=BlockMetricsConfig(enabled=True)),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        seq_len=2,
        num_tokens_per_microbatch=2,
        vision_processor=None,
        metrics_processor=logger,
        parallelism_context=context,
        parallelism=None,
        loss_fn=WeightedCELoss(None),
        config=NS(steps=2),
    )
    DenseValidator.validate(validator, [model], step)
    assert model.training
    return counts


@pytest.mark.parametrize("dp_cp", [False, True], ids=["tp", "dp_cp"])
@pytest.mark.parametrize("scalars", [True, False])
def test_validation_log(monkeypatch, scalars, dp_cp):
    from unittest.mock import Mock

    logger = Mock(scalars_enabled=scalars)
    counts = _validate_blocks(monkeypatch, logger, dp_cp=dp_cp, step=7)
    assert counts == ([3] if dp_cp else [])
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


@pytest.mark.parametrize("dp_cp", [False, True], ids=["tp", "dp_cp"])
@pytest.mark.parametrize("trim", [False, True])
@pytest.mark.parametrize("native_scalar", [False, True])
def test_train_log_async_flushes_after_forward_before_optimization(monkeypatch, trim, native_scalar, dp_cp):
    import json
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from titaninfra.data.grain_workers import Group
    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.engine import grain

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
    optim.lr_schedulers.get_metrics.return_value = {}
    optim.optimizers.step.side_effect = lambda: events.append("optimizer")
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
        scalar = loss.detach()
        if native_scalar:
            engine.loss = scalar
        return NS(loss=scalar, num_flops=1)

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
        config=NS(training=NS(steps=4)),
    )
    optim.parallelism_context, counts = _block_context(monkeypatch, dp_cp=dp_cp)
    if trim:
        from titaninfra.data import grain_trim

        def shorten(groups, *, loader, update, alignment):
            assert loader is trainer.dataloader and alignment == 128
            assert len(groups) == 1 and groups[0][0].loss_token_counts == update.global_loss_tokens
            return [[NS(trimmed=True)]], {"executed_slots_per_rank": 4}

        trainer.grain_trim_alignment = 128
        monkeypatch.setattr(grain_trim, "trim_microbatch_groups", shorten)
    committed = 0
    trainer.dataloader.prepare_step = lambda: u
    trainer.dataloader.state_dict = lambda: {
        "data_plan": json.dumps({"planner": {"trained": {"chat": [committed, committed, 0]}}}).encode()
    }

    def commit(current, loader, update, lr):
        nonlocal committed
        assert current is trainer and loader is trainer.dataloader and update is u and lr == {}
        assert events[-1] == "optimizer"
        assert logger.log_async.call_count == (0, 0, 1, 2)[update.step]
        if not getattr(current.metrics_processor, "scalars_enabled", True):
            current.update_dispatch.stage_blocks.assert_not_called()
        committed += update.global_input_tokens
        events.append("commit")

    monkeypatch.setattr(grain, "_commit_update", commit)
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
        grain.update(trainer, grain.dense_step, iter([batch]))
        assert logger.log_async.call_count == i
        assert engine.num_completed_steps == i + 1
    assert events == [
        "forward_backward",
        "optimizer",
        "commit",
        "forward_backward",
        "optimizer",
        "commit",
        "log_async",
    ]
    logger.log_async.assert_called_once()
    step, avg, maximum, norm = logger.log_async.call_args.args
    if native_scalar:
        assert avg is maximum and avg.data_ptr() == engine.loss.data_ptr()
    else:
        assert avg.dtype == maximum.dtype == torch.float64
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
    u.step = 2
    grain.update(trainer, grain.dense_step, iter([batch]))
    assert logger.log_async.call_count == 2
    assert counts == ([4, 3] if dp_cp else [])
    assert events[-5:] == ["forward_backward", "flush", "optimizer", "commit", "log_async"]
    next_window = logger.log_async.call_args.kwargs["extra_metrics"]
    assert next_window["n_tokens_seen"] == 10
    assert next_window["grain/window_steps"] == 1
    assert next_window["grain/window_inputs"] == 4
    assert next_window["grain/window_labels"] == 3
    assert next_window["grain/window_slots"] == 6
    if trim:
        assert next_window["grain/window_executed_slots"] == 4
        assert next_window["grain/executed_fill_ratio"] == 1.0

    # With ordinary scalars off, diagnostics publish through a different call site.
    trainer.metrics_processor = NS(scalars_enabled=False, step_last_log=3)
    trainer.update_dispatch = NS(schedule=NS(metrics=NS(interval=2)), stage_blocks=Mock())
    u.step = 3
    grain.update(trainer, grain.dense_step, iter([batch]))
    trainer.update_dispatch.stage_blocks.assert_called_once()
    step, staged = trainer.update_dispatch.stage_blocks.call_args.args
    assert step == 4 and staged["tokens_block/tool_use"] == 3
    assert counts == ([4, 3, 3] if dp_cp else [])


def test_grain_wait_uses_local_update_samples_in_milliseconds():
    from titaninfra.monitoring.ordinary import grain_data_wait

    assert grain_data_wait([]) == {}
    assert grain_data_wait([0.005]) == {"grain/local_data_wait_p50_ms": 5, "grain/local_data_wait_p95_ms": 5}
    # Twenty completed updates distinguish nearest-rank P95 from the maximum.
    samples = [ms / 1000 for ms in range(20, 0, -1)]
    assert grain_data_wait(samples) == {"grain/local_data_wait_p50_ms": 10, "grain/local_data_wait_p95_ms": 19}
    assert samples[0] == 0.020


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
