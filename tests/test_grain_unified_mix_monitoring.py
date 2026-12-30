"""Exercise ordinary Grain reporting and native DCP with a tiny CPU token model."""

import json
import math
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.distributed.spmd_types import set_current_spmd_mesh

from tests.grain_train_support import recipe
from tests.mtp_spmd import mtp_mesh as mtp_mesh
from tests.test_grain_unified_mix import IDS, build, messages
from titaninfra.checkpointing import grain as ck
from titaninfra.checkpointing.manager import TitanInfraCheckpointManager
from titaninfra.data.grain_exposure import grain_exposure
from titaninfra.data.loss import WeightedCELoss
from titaninfra.engine._pretrain_helpers import _build_optimizer_config
from titaninfra.engine.grain import DenseValidator, resume_options, update
from titaninfra.optimizers.resume import LRSchedulersContainer as LR
from titaninfra.utils.resume import CheckpointSetup


class _Engine(NS):
    def state_dict(self):
        return {"step": self.num_completed_steps, "ntokens_seen": 0}

    def load_state_dict(self, state):
        self.num_completed_steps = state["step"]


class _TokenModel(torch.nn.Module):
    """Compress only vocab IDs. The Grain positions, owners, masks and weights are untouched."""

    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(31, 31)
        self.observations = []

    def preprocess_inputs(self, batch, **kwargs):
        labels = batch["labels"]
        labels = torch.where(labels.eq(-100), labels, labels % 31).long()
        loss = batch["loss_kwargs"]
        probe = (labels, batch["padding_mask"], loss)
        return batch["input"] % 31, labels, {"probe": probe}, loss

    def forward(self, inputs, *, probe):
        logits = self.table(inputs.long())
        labels, padding, kwargs = probe
        if "stream_ids" in kwargs:
            owners = kwargs["stream_ids"]
            assert torch.equal(owners.eq(-1), padding)
            ce = F.cross_entropy(logits.detach().double(), labels, reduction="none", ignore_index=-100)
            self.observations.append((owners, labels, ce, kwargs["loss_weights"]))
        return logits


def _check(model, metrics, names, *, validation, epochs=None):
    owners, labels, ce, weights = (torch.cat(group) for group in zip(*model.observations, strict=True))
    valid = labels.ne(-100)
    assert torch.equal(valid, weights.gt(0))
    count = int(valid.sum())
    total_inputs = int(owners.ge(0).sum())
    assert 0 < count < total_inputs
    for i, name in enumerate(names):
        real = owners.eq(i)
        targets = real & valid
        n = int(targets.sum())
        loss_name = ("eval_loss_stream/" if validation else "loss_stream/") + name
        if n:
            assert metrics[loss_name] == pytest.approx(float(ce[targets].mean()), rel=1e-6)
        else:
            assert loss_name not in metrics
        if validation:
            assert f"tokens_stream/{name}" not in metrics
            continue
        assert metrics[f"tokens_stream/{name}"] == n
        assert metrics[f"ratio_stream/{name}"] == n / count
        assert metrics[f"input_ratio_stream/{name}"] == int(real.sum()) / total_inputs
        contribution = float((ce[targets] * weights[targets]).sum()) / count
        assert metrics[f"loss_contribution_stream/{name}"] == pytest.approx(contribution, rel=1e-6)
        if name in epochs:
            assert metrics[f"data_epoch_stream/{name}"] == epochs[name]
        else:
            assert f"data_epoch_stream/{name}" not in metrics
    return count, float(weights.sum()), float((ce * weights).sum()) / count


def _start(stack, root, cfg, attempt):
    train = recipe(
        seq_len=64,
        **({"steps": cfg.steps} if cfg.steps is not None else {}),
        global_batch_size=2,
        mix_unit=cfg.mix_unit,
        grain_budget_policy="cumulative",
        optimizer={"implementation": "for-loop"},
    )
    setup = CheckpointSetup.for_output(ckpt_subdir="checkpoints", dump_folder=str(root), task_name=None)
    choice = ck.select(train, setup)
    if choice.info:
        options = resume_options(choice.data, train)
        cfg = replace(cfg, saved_target=options["saved_target"], saved_mix_unit=options["saved_mix_unit"])
    loader = stack.enter_context(build(cfg))
    model = _TokenModel()
    opt = _build_optimizer_config(train, []).build(model_parts=[model])
    schedule = LR.Config(decay_type="cosine", warmup_steps=1, min_lr_factor=0.1)
    lr = LR(schedule, optimizers=opt.optimizers, training_steps=loader.main_steps)
    engine = _Engine(
        model_parts=[model],
        num_completed_steps=0,
        device=torch.device("cpu"),
        optim=NS(lr_schedulers=lr, parallelism_context=NS(get_optional_mesh=lambda name: None)),
    )
    engine.checkpointer = TitanInfraCheckpointManager.Config(
        folder=str(root / "checkpoints"),
        keep_latest_k=0,
        interval=1,
        last_save_model_only=False,
        last_save_in_hf=False,
    ).build(
        model_parts=[model],
        optimizers=opt,
        lr_schedulers=lr,
        ema=None,
        sd_adapter=None,
        extra_states={"train_state": engine, "dataloader": loader},
    )
    stack.callback(engine.checkpointer.close)
    trainer = NS(
        dataloader=loader,
        engine=engine,
        metrics_processor=NS(scalars_enabled=True),
        config=NS(training=NS(steps=loader.main_steps), optim=NS(lr_scheduler=schedule)),
        output=NS(identity=NS(run_id="mix", attempt=attempt)),
        events=stack.enter_context((root / f"mix-{attempt}").open("w")),
        grain_key=json.loads(loader.state_dict()["data_plan"])["planner"]["key"],
        loss=WeightedCELoss(CrossEntropyLoss.Config().build()),
    )
    tx = trainer.transaction = ck.Transaction(trainer, choice, train)
    tx.validate(tx.load(engine.checkpointer.load))
    if choice.info:
        assert ck.peek(trainer) == choice.info["next"]
    return trainer


def _advance(trainer):
    engine = trainer.engine
    model = engine.model_parts[0]
    model.observations.clear()
    ledger = trainer.dataloader
    before = ledger.state_dict()
    current = ledger.prepare_step()
    metrics = {}
    trace = []

    def step(t, iterator, unit, lr):
        opt = engine.checkpointer.states["optimizer"]
        opt.zero_grad()
        for _ in range(unit.gas):
            batch = next(iterator)
            trace.append((batch.input.tolist(), batch.labels.tolist(), batch.padding_mask.tolist()))
            inputs, labels, kwargs, loss_kwargs = model.preprocess_inputs(batch.as_input_dict())
            loss, _ = t.loss(model(inputs, **kwargs), labels, torch.tensor(unit.global_loss_tokens), **loss_kwargs)
            loss.backward()
        assert ledger.state_dict() == before
        opt.step()
        engine.optim.lr_schedulers.step()
        engine.num_completed_steps += 1
        return metrics.update

    update(trainer, step, iter(ledger))
    assert ledger.index == engine.num_completed_steps
    if ledger.cfg.stream_loss_ids:
        n, weight, loss = _check(model, metrics, IDS, validation=False, epochs=ledger.committed_stream_epochs())
        assert current.global_loss_tokens == n
        for sid in IDS:
            assert metrics[f"tokens_stream/{sid}"] == current.per_stream[sid].loss_tokens
        assert sum(metrics[f"loss_contribution_stream/{s}"] for s in IDS) == pytest.approx(loss)
        assert weight <= n
    else:
        assert not metrics and not model.observations and not hasattr(trainer, "_grain_stream_loss")
    return trace, model.table.weight.grad.clone(), model.table.weight.detach().clone()


@pytest.mark.parametrize("unit", [None, "row"])
def test_two_real_grain_restarts_keep_mixture_gradient_and_monitoring(tmp_path, mtp_mesh, unit):
    cfg = replace(messages(tmp_path), mix_unit=unit)
    with ExitStack() as stack:
        reference = _start(stack, tmp_path, cfg, 1)
        _advance(reference)
        peak = reference.engine.optim.lr_schedulers.get_metrics()
        assert peak
        previous = reference
        for attempt in (2, 3):
            assert previous.transaction.save(previous.engine.num_completed_steps)
            # Restore with the unit omitted. Disable stream observation for one
            # update, save that cursor and resume with observation enabled again.
            resume = replace(cfg, mix_unit=None, stream_loss_ids=() if attempt == 2 else IDS)
            restored = _start(stack, tmp_path, resume, attempt)
            assert restored.dataloader.mix_unit == (unit or "input_tokens")
            assert restored.dataloader.state_dict() == reference.dataloader.state_dict()
            # The second restart must exercise the first decayed LR before optimizer.step().
            rates = restored.engine.optim.lr_schedulers.get_metrics()
            assert rates == reference.engine.optim.lr_schedulers.get_metrics()
            if attempt == 3:
                assert all(rate < peak[name] for name, rate in rates.items())
            expected, grad, weights = _advance(reference)
            actual, restored_grad, restored_weights = _advance(restored)
            assert actual == expected
            torch.testing.assert_close(restored_grad, grad, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(restored_weights, weights, atol=1e-7, rtol=1e-6)
            assert restored.dataloader.state_dict() == reference.dataloader.state_dict()
            assert ck.peek(restored) == ck.peek(reference)
            previous = restored


def test_finite_messages_train_each_selected_occurrence_with_no_wrap(tmp_path, mtp_mesh):
    cfg = messages(tmp_path, quota=True)
    with ExitStack() as stack:
        trainer = _start(stack, tmp_path, cfg, 1)
        loader = trainer.dataloader
        assert loader.auto and loader.main_steps > 1
        for _ in range(loader.main_steps):
            _advance(trainer)
        assert loader.prepare_step() is None
        assert tuple(loader.terminal_audit["totals"]["dropped"]) == (0, 0, 0)
        report = {s.sid: s for s in grain_exposure(loader.planner)}
        for sid, count in zip(IDS, (7, 3), strict=True):
            assert report[sid].committed == report[sid].planned == count
            assert report[sid].dropped == 0


def _validator(cfg, *, expected_rows, rank=0, dp=1, loss_mesh=None):
    names = tuple(reversed(IDS))
    validation = replace(cfg.for_validation(-1), streams=cfg.streams[::-1], stream_loss_ids=names)
    sink = Mock(scalars_enabled=True)
    steps = math.ceil(sum(expected_rows) / (3 * dp))
    if dp > 1:
        assert loss_mesh.size() == dp and loss_mesh.get_local_rank() == rank
    # The CPU model is replicated. With CP=TP=PP=1, the logical data
    # ranks and the ranks contributing distinct loss tokens are identical.
    context = NS(
        dp_replicate=dp,
        dp_shard=1,
        cp=1,
        tp=1,
        pp=1,
        world_size=dp,
        activate_spmd=nullcontext,
        get_optional_mesh=lambda name: loss_mesh if name in ("dp", "loss") else None,
    )
    return NS(
        dl_config=validation,
        dp_world_size=dp,
        dp_rank=rank,
        tokenizer=None,
        seq_len=64,
        num_tokens_per_microbatch=3 * 64,
        vision_processor=None,
        metrics_processor=sink,
        parallelism_context=context,
        parallelism=None,
        loss_fn=WeightedCELoss(CrossEntropyLoss.Config().build()),
        config=NS(steps=steps),
    )


def _validate(cfg, *, expected_rows, rank=0, dp=1, loss_mesh=None):
    validator = _validator(cfg, expected_rows=expected_rows, rank=rank, dp=dp, loss_mesh=loss_mesh)
    names = validator.dl_config.stream_loss_ids
    sink = validator.metrics_processor
    steps = validator.config.steps
    model = _TokenModel()
    DenseValidator.validate(validator, [model], 17)
    assert model.training and len(model.observations) == steps
    if dp > 1:
        data = [None] * dp
        dist.all_gather_object(data, model.observations)
        model.observations = [batch for batches in data for batch in batches]
    owners = torch.cat([batch[0] for batch in model.observations]).view(-1, 64)
    assert tuple(int(owners.eq(i).any(dim=1).sum()) for i in range(len(names))) == expected_rows
    assert int(owners.eq(-1).all(dim=1).sum()) == steps * dp * 3 - sum(expected_rows)
    sink.log_validation.assert_called_once()
    recorded = sink.log_validation.call_args.kwargs
    assert recorded["step"] == 17
    _, weight, loss = _check(model, recorded["extra_metrics"], names, validation=True)
    assert recorded["extra_metrics"]["validation_metrics/weight_sum"] == pytest.approx(weight)
    assert recorded["loss"] == pytest.approx(loss, rel=1e-6)
    assert all(f"eval_loss_stream/{name}" in recorded["extra_metrics"] for name in names)


def test_validation_uses_its_own_source_order_and_counts_the_partial_batch(tmp_path, mtp_mesh):
    _validate(messages(tmp_path, n=4), expected_rows=(4, 4))


def test_validation_retry_discards_partial_stream_ce_and_keeps_training_cursor(tmp_path, mtp_mesh):
    from titaninfra.monitoring.stream_loss import active_stream_window

    cfg = messages(tmp_path)
    with ExitStack() as stack:
        trainer = _start(stack, tmp_path, cfg, 1)
        _advance(trainer)
        (model,) = trainer.engine.model_parts
        cursor = trainer.dataloader.state_dict()
        pending = ck.peek(trainer)
        training_window = trainer._grain_stream_loss
        validator = _validator(cfg, expected_rows=(18, 18))
        validator.loss_fn = trainer.loss
        log = validator.metrics_processor.log_validation

        def fail_second_batch(*_):
            if len(model.observations) == 2:
                raise RuntimeError("validation interrupted after one batch")

        model.observations.clear()
        with model.register_forward_hook(fail_second_batch), pytest.raises(RuntimeError, match="validation interrupted"):
            DenseValidator.validate(validator, [model], 1)
        log.assert_not_called()
        assert model.training and active_stream_window() is None
        assert trainer.dataloader.state_dict() == cursor and ck.peek(trainer) == pending

        model.observations.clear()
        DenseValidator.validate(validator, [model], 1)
        log.assert_called_once()
        assert len(model.observations) == validator.config.steps
        reported = log.call_args.kwargs
        _, weight, loss = _check(model, reported["extra_metrics"], tuple(reversed(IDS)), validation=True)
        assert reported["loss"] == pytest.approx(loss, rel=1e-6)
        assert reported["extra_metrics"]["validation_metrics/weight_sum"] == pytest.approx(weight)
        assert model.training and active_stream_window() is None
        assert trainer.loss is validator.loss_fn and trainer._grain_stream_loss is training_window
        assert trainer.dataloader.state_dict() == cursor and ck.peek(trainer) == pending
        _advance(trainer)
        assert trainer.dataloader.index == 2


def _validation_worker(rank, store, cfg):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        torch.manual_seed(42)
        mesh = init_device_mesh("cpu", (2, 1, 1), mesh_dim_names=("dp", "cp", "tp"))
        with set_current_spmd_mesh(mesh):
            _validate(cfg, expected_rows=(1, 7), rank=rank, dp=2, loss_mesh=mesh["dp"])
    finally:
        dist.destroy_process_group()


def test_validation_reduces_one_scarce_record_across_two_data_ranks(tmp_path):
    cfg = messages(tmp_path, n=7)
    rare = Path(cfg.streams[1].local)
    rare.write_text(rare.read_text().splitlines()[0] + "\n")
    torch.multiprocessing.spawn(_validation_worker, args=((tmp_path / "store").as_uri(), cfg), nprocs=2)
