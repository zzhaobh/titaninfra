import json
from contextlib import closing
from pathlib import Path

import pytest
import torch


def test_blocks(tmp_path):
    import titaninfra
    from titaninfra.data.block_metrics import BlockWindow
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.data.sft.dispatch import tokenize_sample
    from titaninfra.engine.grain import Processor

    options = titaninfra.BlockMetricsConfig(enabled=True)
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
    stream = titaninfra.StreamConfig(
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


def test_validation_log():
    from contextlib import nullcontext
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from titaninfra import BlockMetricsConfig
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

    logger = Mock()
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
    logger.log_validation.assert_called_once()
    extra = logger.log_validation.call_args.kwargs["extra_metrics"]
    assert extra["eval_tokens_block/text"] == 3
    assert extra["eval_loss_block/text"] == pytest.approx(0.69314718)


def test_train_log():
    import json
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from titaninfra import BlockMetricsConfig
    from titaninfra.data.grain_workers import Group
    from titaninfra.data.loss import WeightedCELoss
    from titaninfra.engine.grain import dense_step

    logger = Mock(step_last_log=0)
    logger.should_log.side_effect = [False, True]
    optim = Mock(ema=None, _is_first_step_call=False)
    optim.parallelism_context.get_optional_mesh.return_value = None
    optim.gradient_clipper.clip_grad_norm_.return_value = torch.tensor(1.0)
    ce = WeightedCELoss(None)

    def forward_backward(microbatch_groups, global_loss_token_counts, **kwargs):
        n = int(global_loss_token_counts)
        pred = torch.zeros(n, 2, requires_grad=True)
        loss, _ = ce(
            pred,
            torch.zeros(n, dtype=torch.long),
            global_loss_token_counts,
            torch.ones(n),
            block_type_ids=torch.full((n,), 3, dtype=torch.uint8),
        )
        loss.backward()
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
    committed = 0
    trainer.dataloader.state_dict = lambda: {
        "data_plan": json.dumps({"planner": {"trained": {"chat": [committed, committed, 0]}}}).encode()
    }
    for i, n in enumerate([1, 3]):
        u = NS(step=i, gas=1, global_input_tokens=n, global_loss_tokens=n, rank_inputs=[n], rank_losses=[n])
        batch = NS(loss_token_counts=n, routing_token_counts=torch.tensor([n]))
        dense_step(trainer, iter([batch]), u, {})
        committed += n
        assert engine.num_completed_steps == i + 1
    logger.log.assert_called_once()
    metrics = logger.log.call_args.kwargs["extra_metrics"]
    assert metrics["n_tokens_seen"] == 4
    assert metrics["tokens_block/tool_use"] == 4 and metrics["loss_block/tool_use"] == pytest.approx(0.69314718)
