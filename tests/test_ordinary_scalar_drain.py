"""Local scalar read boundaries with real message encoders and a tiny binary head."""

import json
import math
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch
from torchtitan import trainer as native
from torchtitan.observability import metrics

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import StreamConfig
from titaninfra.data.grain_documents import _document
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.loss import WeightedCELoss
from titaninfra.engine import grain
from titaninfra.engine.train_step import OfflineTrainer
from titaninfra.monitoring.ordinary import OrdinaryRunOutput
from titaninfra.monitoring.update_dispatch import install_dispatch
from titaninfra.utils.wandb import build_metrics_config


def _messages(tmp_path, family):
    root = Path(__file__).parent / "fixtures" / "tokenizers" / family
    path = tmp_path / "chat.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "blocks": [{"type": "text", "text": "Repeat the letter " + letter}]},
                {"role": "assistant", "weight": weight, "blocks": [{"type": "text", "text": letter}]},
            ]
        }
        for letter, weight in (("A", 0.25), ("B", 0.75))
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows * 2))
    stream = StreamConfig(
        local=str(path),
        stream_id="chat",
        family=family,
        data_type="messages",
        pack_strategy="full_sample",
        sft_mask_mode="manual",
    )
    processor = grain.Processor(str(root), True, family)
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[processor],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=262144,
        mode="infinite",
        budget_policy="cumulative",
        steps=2,
        shuffle=False,
        spatial_merge_size=1,
    )
    tokenizer = processor()
    # Each exact-width row contains both documents and one next-token shift.
    tokens = [token for i, row in enumerate(rows) for token in _document(row, stream, tokenizer, 1024, i)][1:]
    assert {0.25, 0.75}.issubset({t[2] for t in tokens})
    return cfg, len(tokens), sum(t[1] != -100 for t in tokens), sum(t[2] for t in tokens)


class _BinaryHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.validation_batches = 0

    def preprocess_inputs(self, batch, **kwargs):
        labels = batch["labels"]
        return batch["input"], labels.masked_fill(labels != -100, 0), {}, batch["loss_kwargs"]

    def forward(self, inputs):
        if not self.training:
            assert not torch.is_grad_enabled()
            self.validation_batches += 1
        return torch.stack((self.bias, self.bias.new_zeros(()))).expand(inputs.numel(), 2)


def _observe(monkeypatch, engine, *, packed):
    counts = Counter()
    for name in ("_copy_to_host", "_read"):
        method = getattr(metrics, name)

        def observed(value, original=method, key=name):
            if isinstance(value, torch.Tensor):
                counts[key, value.dtype] += 1
                loss = getattr(engine, "reported_loss", None)
                if key == "_copy_to_host" and loss is not None and value.is_set_to(loss):
                    counts["staged_loss"] += 1
            return original(value)

        monkeypatch.setattr(metrics, name, observed)
    evaluate = grain.eval_loss
    cpu, scalar, item = torch.Tensor.cpu, torch.Tensor.__float__, torch.Tensor.item

    def read_loss(tensor):
        if tensor is getattr(engine, "reported_loss", None):
            counts["reported_loss"] += 1
        return scalar(tensor)

    def read_item(tensor):
        if tensor is getattr(engine, "reported_loss", None):
            counts["loss_item"] += 1
        return item(tensor)

    def validate(*args):
        def copied(tensor):
            counts["validation", tuple(tensor.shape)] += 1
            return cpu(tensor)

        with monkeypatch.context() as patch:
            # Exercise the packing branch on CPU only during weighted validation.
            if packed:
                patch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
            patch.setattr(torch.Tensor, "cpu", copied)
            patch.setattr(torch.Tensor, "__float__", copied_scalar)
            patch.setattr(torch.Tensor, "item", lambda _: pytest.fail("individual validation item"))
            return evaluate(*args)

    def copied_scalar(tensor):
        counts["validation", tuple(tensor.shape)] += 1
        return scalar(tensor)

    monkeypatch.setattr(torch.Tensor, "__float__", read_loss)
    monkeypatch.setattr(torch.Tensor, "item", read_item)
    monkeypatch.setattr(grain, "eval_loss", validate)
    return counts


@pytest.mark.parametrize("name", ["qwen3/0.6B", "inkling2_loop/Mini"])
@pytest.mark.parametrize("mode", ["off", "cpu", "packed", "packed-save-error", "distinct-loss"])
def test_ordinary_scalar_drain(tmp_path, monkeypatch, name, mode):
    enabled = mode != "off"
    failing = mode == "packed-save-error"
    packed = mode.startswith("packed")
    distinct = mode == "distinct-loss"
    cfg, width, valid, weight = _messages(tmp_path, name.split("/")[0])
    train = make_test_train_config(
        dump_folder=str(tmp_path),
        data_loading="streaming",
        seq_len=width,
        grain_end_policy=cfg.mode,
        grain_budget_policy=cfg.budget_policy,
        steps=2,
        scheduler={"warmup_steps": 0},
        logging={
            "enabled": enabled,
            "metrics": {"interval": 2},
            "tensorboard": {"enabled": False},
            "checkpoint": {"interval": 2, "save_first": False, "save_last": False},
        },
    )
    monkeypatch.setattr(native, "torch", NS(distributed=NS(get_rank=lambda: 1)))
    monkeypatch.setattr(native, "dist_utils", MagicMock())
    monkeypatch.setattr(native, "sl", MagicMock())
    monkeypatch.setattr(metrics.utils, "get_peak_flops", lambda _: None)
    monkeypatch.setattr(metrics, "sl", MagicMock())
    context = NS(activate_spmd=nullcontext, non_data_parallel_size=1, get_optional_mesh=lambda _: None)
    memory = MagicMock(device_name="cpu")
    memory.get_peak_stats.return_value = metrics.DeviceMemStats(0, 0, 0, 0, 0, 0)
    processor = build_metrics_config(train).build(parallelism_context=context, device_memory_monitor=memory)
    model = _BinaryHead()
    optim = torch.optim.SGD(model.parameters(), lr=0.125)
    loss_fn = WeightedCELoss(None)
    engine = NS(
        num_completed_steps=0,
        device=torch.device("cpu"),
        model_parts=[model],
        parallelism_context=context,
        checkpointer=MagicMock(load_only=False),
        close=MagicMock(),
        load_checkpoint=MagicMock(),
        start_profiler=MagicMock(),
        step_profiler=MagicMock(),
        close_profiler=MagicMock(),
    )
    engine.optim = NS(
        _is_first_step_call=False,
        parameters=list(model.parameters()),
        config=NS(max_norm=1.0),
        optimizers=optim,
        lr_schedulers=NS(step=MagicMock(), get_metrics=lambda: {"lr/main": 0.125}),
        ema=None,
        parallelism_context=context,
        gradient_clipper=NS(clip_grad_norm_=lambda p, n, **kw: torch.nn.utils.clip_grad_norm_(p, n)),
    )
    counts = _observe(monkeypatch, engine, packed=packed)

    def forward(*, microbatch_groups, global_loss_token_counts, **kwargs):
        ((batch,),) = microbatch_groups
        assert model.training
        optim.zero_grad()
        x, y, _, kw = model.preprocess_inputs(batch.as_input_dict())
        loss, _ = loss_fn(model(x), y, global_loss_token_counts, **kw)
        loss.backward()
        engine.loss = loss.detach()
        # Only the exact scalar checked before the update qualifies for delayed reporting.
        engine.reported_loss = engine.loss.clone() if distinct else engine.loss
        return NS(loss=engine.reported_loss, num_flops=32)

    engine.forward_backward = forward
    trainer = object.__new__(OfflineTrainer)
    trainer.engine, trainer.metrics_processor = engine, processor
    trainer.config = NS(
        training=NS(steps=2, num_tokens_per_microbatch_per_dp_rank=width),
        model=NS(max_context_length=width),
        validator=True,
        comm=NS(train_timeout_seconds=60),
    )
    data = dict(dp_world_size=1, dp_rank=0, tokenizer=None, num_tokens_per_microbatch=width, vision_processor=None)
    validator = NS(
        **data,
        seq_len=width,
        dl_config=cfg.for_validation(2),
        config=NS(steps=2),
        parallelism_context=context,
        parallelism=None,
        metrics_processor=processor,
        loss_fn=loss_fn,
    )
    trainer.validator = NS(
        should_validate=lambda step: step == 1,
        validate=lambda parts, step: grain.DenseValidator.validate(validator, parts, step),
    )
    trainer.train_step = lambda it: grain.update(trainer, grain.dense_step, it)
    install_dispatch(trainer, train)
    journal = tmp_path / "grain.jsonl"
    model_config = make_test_model_config(name=name, ac_mode="full")
    output = OrdinaryRunOutput(model_config, train, cfg.streams, stage="sft", hf_ckpt_path=None, task_name=None)
    saves = []

    def save(*, last_step):
        step = engine.num_completed_steps
        if output.schedule.due(step, final=last_step).checkpoint:
            saves.append(step)
            if enabled:
                assert processor._pending.step == 2
                assert not any(k[0] == "_read" for k in counts)
                assert counts["reported_loss"] == int(distinct)
                assert counts["staged_loss"] == (0 if distinct else 2)
            if failing:
                raise OSError("injected save failure")

    engine.save_checkpoint = save
    outcome = pytest.raises(OSError, match="injected save failure") if failing else nullcontext()
    with outcome, output, journal.open("x") as trainer.events:
        trainer.output = output
        trainer.transaction = NS(run=output.identity.run_id, selection=NS(info=None), seen={})
        output.trainer = trainer
        output.connect_metrics()
        trainer.dataloader = cfg.build(max_context_length=width, **data)
        trainer.train()
        assert getattr(processor, "_pending", None) is None

    assert model.training and model.validation_batches == 2
    assert engine.num_completed_steps == 2 and saves == [2]
    assert getattr(processor, "_pending", None) is None
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    assert [(r["step"], r["weight_sum"], r["global_loss_tokens"]) for r in rows] == [
        (0, weight, valid),
        (1, weight, valid),
    ]
    manifest = json.loads(output.paths.run_manifest.read_text())
    assert manifest["status"] == ("failed" if failing else "completed")
    assert manifest["latest_effective_update"] == 2 and manifest["last_durable_checkpoint"] is None
    # Both updates see the same shifted labels. Check SGD even without an optional loss window.
    bias1 = 0.125 * weight / (2 * valid)
    grad2 = weight / (valid * (1 + math.exp(bias1)))
    assert model.bias.item() == pytest.approx(bias1 + 0.125 * grad2)
    if not enabled:
        assert not counts and not output.paths.metrics.exists()
        return

    expected = Counter({("validation", (2,) if packed else ()): 2 if packed else 4})
    if distinct:
        expected["reported_loss"] = 1
    else:
        expected["staged_loss"] = 2
    for op in ("_copy_to_host", "_read"):
        # The single-rank path stages the same FP32 loss for average and maximum.
        # The fallback reads one loss and queues both host statistics as FP64.
        if distinct:
            expected[op, torch.float64] = 2
        expected[op, torch.float32] = 1 if distinct else 3  # Always includes the norm.
        expected[op, torch.int64] = 1  # Valid-token trace.
    assert counts == expected
    # The rank-local trace and ordinary logger must publish the same host
    # observations, including the final flush on a failed checkpoint save.
    trace = metrics.sl.log_trace_scalar.call_args
    assert trace.kwargs["step"] == 2
    events = [json.loads(line) for line in output.paths.metrics.read_text().splitlines()]
    assert [e["event"] for e in events] == ["train_metrics", "grain_throughput", "train_metrics"]
    validation, throughput, last = events
    for key in ("grain/local_data_wait_p50_ms", "grain/local_data_wait_p95_ms"):
        assert trace.args[0][key] == throughput["scalars"][key] == last["scalars"][key]
    assert [validation["trainer/step"], last["trainer/step"]] == [1, 2]
    assert validation["scalars"]["validation_metrics/weight_sum"] == 2 * weight
    assert validation["scalars"]["validation_metrics/throughput(tps)"] > 0
    reference = math.log1p(math.exp(-bias1)) * weight / valid
    assert validation["scalars"]["validation_metrics/loss"] == pytest.approx(reference)
    assert last["scalars"]["loss_metrics/global_avg_loss"] == pytest.approx(reference)
    assert last["scalars"]["loss_metrics/global_max_loss"] == pytest.approx(reference)
    assert last["scalars"]["grad_norm"] == pytest.approx(grad2)


def test_packed_wholly_nonfinite_rank(monkeypatch):
    from titaninfra.rl.diagnostics.train_metrics import combine_microbatch_scalars

    groups = [[{"loss/mean": torch.tensor(v), "local": torch.tensor(v)} for v in (math.nan, -math.inf)]]
    reference = combine_microbatch_scalars(iter(groups))
    cpu, copies = torch.Tensor.cpu, []
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))

    def capture(tensor):
        copies.append(tuple(tensor.shape))
        return cpu(tensor)

    monkeypatch.setattr(torch.Tensor, "cpu", capture)
    monkeypatch.setattr(torch.Tensor, "item", lambda _: pytest.fail("individual RL read"))
    assert (
        combine_microbatch_scalars(groups)
        == reference
        == ({"loss/mean": None, "local": None}, ["local", "loss/mean"], ["local"])
    )
    assert copies == [(4,)]
