"""CPU checks against the pinned Trainer and Validator loops with a tiny token classifier."""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torchtitan.components import validator as validator_module
from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.validator import Validator
from torchtitan.trainer import Trainer

from tests.mtp_spmd import mtp_mesh as mtp_mesh
from titaninfra.engine._preload_stream_loss import PreloadStreamLoss, _verify_stream_axes
from titaninfra.engine.pretrain import _wire_stream_loss
from titaninfra.monitoring.stream_loss import active_stream_window

_TRAIN = ("a", "b", "absent")
_EVAL = ("heldout", "new")
_CE0 = math.log(4)
_CE1 = math.log(4 / 3)


def _batch(labels, owners):
    y = torch.tensor(labels)
    return TokenizedTrainingMicrobatch(
        input=torch.zeros_like(y),
        labels=y,
        positions=torch.arange(y.numel()),
        padding_mask=torch.tensor(owners).eq(-1),
        loss_token_counts=y.ne(-100).sum(),
        routing_token_counts=torch.tensor([y.numel()]),
        model_kwargs={"loss_kwargs": {"stream_ids": torch.tensor(owners, dtype=torch.int32)}},
    )


@dataclass
class _ValidationData:
    batches: list
    repeat: bool = False
    max_num_documents: int | None = None

    def build(self, **kwargs):
        class Rows(list):
            def close(self):
                pass

        return Rows(self.batches)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor([0.0, math.log(3)]))
        self.calls = 0

    def preprocess_inputs(self, batch, **kwargs):
        # A changed local token order simulates a CP sharding transform.
        ids = batch["loss_kwargs"]["stream_ids"].flip(0)
        return batch["input"].flip(0), batch["labels"].flip(0), {}, {"stream_ids": ids}

    def forward(self, tokens):
        self.calls += 1
        return self.logits.expand(tokens.numel(), -1)


def _trainer(validation_batches):
    processor = SimpleNamespace(
        log_validation=Mock(), log_async=Mock(), loggers=[Mock()], reset=Mock(), flush=Mock(),
        step_last_log=0, ntokens_since_last_log=0, should_log=lambda step: step % 2 == 0,
    )
    context = SimpleNamespace(
        dp_enabled=False, pp_enabled=False, dp_cp_enabled=False,
        activate_spmd=nullcontext, get_optional_mesh=lambda _: None,
    )
    engine = SimpleNamespace(
        device=torch.device("cpu"), num_completed_steps=0, ntokens_seen=0, parallelism_context=context,
        loss_fn=CrossEntropyLoss(CrossEntropyLoss.Config()), model=_Model(), fail=False,
        optim=SimpleNamespace(lr_schedulers=SimpleNamespace(get_metrics=lambda: {"lr": 0.01})),
    )

    def forward_backward(*, microbatch_groups, global_loss_token_counts, global_routing_token_counts):
        denominator = global_loss_token_counts.reshape(-1)[0]
        total = 0
        for (batch,) in microbatch_groups:
            pred = engine.model(batch.input)
            value, _ = engine.loss_fn(pred, batch.labels, denominator, **batch.model_kwargs["loss_kwargs"])
            value.backward()
            total += value.detach()
        return SimpleNamespace(loss=total, loss_metrics=[[{}] for _ in microbatch_groups], num_flops=1)

    def optim_step():
        if engine.fail:
            raise RuntimeError("failed optimizer")
        engine.num_completed_steps += 1
        return engine.model.logits.grad.norm()

    engine.forward_backward = forward_backward
    engine.optim_step = optim_step
    validator = Validator(
        Validator.Config(dataloader=_ValidationData(validation_batches)),
        dp_world_size=1, dp_rank=0, parallelism=SimpleNamespace(), parallelism_context=context, tokenizer=None,
        loss_fn=engine.loss_fn, metrics_processor=processor, seq_len=3, num_tokens_per_microbatch=3,
    )
    return SimpleNamespace(
        engine=engine, validator=validator, metrics_processor=processor,
        gradient_accumulation_steps=2, num_pp_microbatches=1, _local_num_flops_since_last_log=0,
    )


def test_preload_trainer_and_validation_keep_independent_windows(mtp_mesh, monkeypatch):
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    validation = [_batch([0, -100, 1], [0, -1, 1]), _batch([1, 1, -100], [0, 0, -1])]
    trainer = _trainer(validation)
    engine, validator, processor = trainer.engine, trainer.validator, trainer.metrics_processor
    training_log, validation_log = processor.log_async, processor.log_validation
    _wire_stream_loss(trainer, _TRAIN, _EVAL)
    monitor = PreloadStreamLoss(trainer, _TRAIN, _EVAL)
    mixed = _batch([0, 1, -100], [0, 1, -1])
    one = _batch([1, -100, -100], [0, 1, -1])
    empty = _batch([-100] * 3, [-1] * 3)
    Trainer.train_step(trainer, iter([mixed, one]))
    training_log.assert_not_called()

    original_loss = validator.loss_fn
    validator.validate([engine.model], 1)
    assert validator.loss_fn is original_loss and engine.model.training
    assert active_stream_window() is None
    logged = validation_log.call_args.kwargs
    assert logged["loss"] == pytest.approx((_CE0 + 3 * _CE1) / 4)
    assert logged["extra_metrics"] == pytest.approx({
        "eval_loss_stream/heldout": (_CE0 + 2 * _CE1) / 3,
        "eval_loss_stream/new": _CE1,
    })

    Trainer.train_step(trainer, iter([one, empty]))
    assert engine.model.calls == 6  # Two training microbatches per step and two validation batches.
    logged = training_log.call_args
    assert logged.args[0] == 2 and logged.args[1].item() == pytest.approx(_CE1)
    assert logged.kwargs["trace_scalars"]["global_valid_tokens"].item() == 1
    metrics = logged.kwargs["extra_metrics"]
    assert metrics["lr"] == 0.01
    assert metrics["tokens_stream/a"] == 3 and metrics["tokens_stream/b"] == 1
    assert metrics["tokens_stream/absent"] == 0 and "loss_stream/absent" not in metrics
    assert metrics["ratio_stream/a"] == 0.75
    assert metrics["loss_stream/a"] == pytest.approx((_CE0 + 2 * _CE1) / 3)
    assert metrics["loss_stream/b"] == pytest.approx(_CE1)
    assert metrics["loss_contribution_stream/a"] == pytest.approx((_CE0 + 2 * _CE1) / 4)
    assert metrics["loss_contribution_stream/b"] == pytest.approx(_CE1 / 4)
    assert all(not key.startswith("eval_") for key in metrics)
    monitor.finish()
    processor.loggers[0].log.assert_not_called()


def test_preload_partial_window_commits_main_count_after_success_only(mtp_mesh):
    trainer = _trainer([])
    engine, processor = trainer.engine, trainer.metrics_processor
    engine.num_completed_steps = 8
    _wire_stream_loss(trainer, _TRAIN, ())
    monitor = PreloadStreamLoss(trainer, _TRAIN, ())
    monitor.finish()
    processor.loggers[0].log.assert_not_called()
    engine.fail = True
    with pytest.raises(RuntimeError, match="failed optimizer"):
        Trainer.train_step(trainer, iter([_batch([0], [0]), _batch([1], [1])]))
    assert active_stream_window() is None
    engine.fail = False
    batches = [_batch([1], [1]), _batch([1], [1])]
    for batch in batches:
        batch.loss_token_counts = torch.tensor([1, 7])
    Trainer.train_step(trainer, iter(batches))
    monitor.finish()
    monitor.finish()
    logger = processor.loggers[0]
    logger.log.assert_called_once()
    values, step = logger.log.call_args.args
    assert step == 9
    assert values["tokens_stream/a"] == 0 and values["tokens_stream/b"] == 2
    assert values["loss_contribution_stream/b"] == pytest.approx(_CE1)


def test_preload_validation_failure_restores_loss_and_discards_staged_counts(mtp_mesh, monkeypatch):
    monkeypatch.setattr(validator_module.utils, "device_type", "cpu")
    bad = _batch([0], [1])
    bad.model_kwargs["loss_kwargs"].clear()
    batches = [_batch([0], [0]), bad]
    trainer = _trainer(batches)
    callback = trainer.metrics_processor.log_validation
    original = trainer.engine.loss_fn
    _wire_stream_loss(trainer, (), _EVAL)
    monitor = PreloadStreamLoss(trainer, (), _EVAL)
    assert monitor.training is None and trainer.engine.loss_fn is original
    validator = trainer.validator
    loss = validator.loss_fn
    with pytest.raises(KeyError, match="stream_ids"):
        validator.validate([trainer.engine.model], 5)
    assert validator.loss_fn is loss and trainer.engine.model.training and active_stream_window() is None
    batches[:] = [_batch([1], [1])]
    validator.validate([trainer.engine.model], 6)
    callback.assert_called_once()
    assert callback.call_args.kwargs["extra_metrics"] == pytest.approx({"eval_loss_stream/new": _CE1})


def test_preload_axes_are_checked_before_window_collectives(monkeypatch):
    group = SimpleNamespace(size=lambda: 2)
    peer = None

    def gather(out, local, *, group):
        nonlocal peer
        if peer is None:
            peer = local.clone()
        out.view(group.size(), -1).copy_(torch.stack([local, peer]))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    _verify_stream_axes(_TRAIN, _EVAL, group, torch.device("cpu"))
    for train, validation in ((_TRAIN[::-1], _EVAL), (_TRAIN, _EVAL[::-1]), (_TRAIN[:-1], _EVAL), (_TRAIN, ())):
        with pytest.raises(ValueError, match="across ranks"):
            _verify_stream_axes(train, validation, group, torch.device("cpu"))
