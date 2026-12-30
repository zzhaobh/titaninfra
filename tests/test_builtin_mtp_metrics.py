"""Loss and registration contracts for built-in DeepSeek MTP reporting."""

from types import SimpleNamespace

import pytest
import torch
from torchtitan.components.loss import IGNORE_INDEX, combine_loss_metrics

from titaninfra.models.deepseek_v3.mtp import MTPCrossEntropyLoss
from titaninfra.monitoring.mtp_builtin import _ACTIVE, _LOSS, BuiltinMTPMetrics, bind_builtin_mtp_metrics


def _objective():
    return MTPCrossEntropyLoss(MTPCrossEntropyLoss.Config(mtp_scale=0.4))


@pytest.mark.parametrize("frozen", [False, True])
def test_mini_metrics_keep_timing_but_exclude_full_training_flops_for_frozen_target(frozen):
    from titaninfra.engine._pretrain_helpers import bind_mini_mtp_metrics

    processor = SimpleNamespace(gpu_peak_flops=1e14, loggers=[])
    trainer = SimpleNamespace(engine=SimpleNamespace(mini_draft=object(), draft_only=frozen), metrics_processor=processor)
    assert bind_mini_mtp_metrics(trainer)
    assert processor.gpu_peak_flops == (None if frozen else 1e14)
    metrics = {"tflops": 32.0, "mfu(%)": 32.0, "throughput(tps)": 150, "time_metrics/end_to_end(s)": 2.0}
    original = metrics.copy()
    processor.loggers[0].log(metrics, 1)
    assert metrics == ({"throughput(tps)": 150, "time_metrics/end_to_end(s)": 2.0} if frozen else original)


def test_builtin_breakdown_stays_in_the_journal_without_extra_curves():
    from titaninfra.monitoring.mtp_loss import MTPJournal

    events = []
    logger = BuiltinMTPMetrics()
    identity = SimpleNamespace(task="sft", run_id="mini", attempt=1)
    logger.journal = MTPJournal(identity, SimpleNamespace(emit=events.append))
    detail = {"mtp/main/loss/mean": 1.5, "mtp/depth-1/loss/mean": 0.0, "mtp/depth-2/accuracy": 0.0}
    for step, supervised in enumerate((False, True), start=1):
        values = {**detail, "loss": 1.5, _ACTIVE: int(supervised), _LOSS: 0.0}
        logger.log(values, step)
        assert values == ({"loss": 1.5, "mtp/loss": 0.0} if supervised else {"loss": 1.5})
        assert events[-1]["step"] == step and events[-1]["diagnostics"] == detail
    assert events[0]["event"] == "mtp_diagnostics" and "scalars" not in events[0]
    assert events[1]["event"] == "mtp_loss" and events[1]["scalars"] == {"mtp/loss": 0.0}
    logger.log({**detail, "validation_metrics/loss": 0.1, _ACTIVE: 1, _LOSS: 0.2}, 3)
    logger.log({"loss": 0.2}, 4)
    assert len(events) == 2


def test_private_counts_and_rates_follow_the_committed_step_only_in_local_journal():
    from titaninfra.monitoring.mtp_builtin import draft_details
    from titaninfra.monitoring.mtp_loss import MTPJournal

    events = []
    logger = BuiltinMTPMetrics()
    identity = SimpleNamespace(task="sft", run_id="test", attempt=1)
    logger.journal = MTPJournal(identity, SimpleNamespace(emit=events.append))
    details = {
        "mtp/depth-1/count": 4,
        "mtp/depth-1/eligible_count": 17,
        "mtp/depth-1/loss/mean": 2.0,
        "mtp/optimizer/muon/base_lr": 1e-5,
        "mtp/optimizer/adamw/lr": 1e-5,
        "mtp/grad_norm": 0.7,
        "mtp/updated": 1,
    }
    private = {**details, "mtp/loss": 0.6, "mtp/gradient/w/local_sha256": "probe"}
    metrics = {_ACTIVE: 1, _LOSS: 0.6, "loss": 1.2, **draft_details(private)}
    private["mtp/depth-1/count"] = 1
    logger.log(metrics, 7)
    assert metrics == {"loss": 1.2, "mtp/loss": 0.6}
    assert events[0]["step"] == 7 and events[0]["diagnostics"] == details
    logger.log({_ACTIVE: 0, _LOSS: 0.0, "mtp/updated": 0, "mtp/depth-1/count": 0}, 8)
    assert events[1]["event"] == "mtp_diagnostics" and "scalars" not in events[1]


def test_built_wrapped_head_registers_once_with_its_actual_objective():
    wrapped = torch.nn.Module()
    wrapped.model = torch.nn.Module()
    wrapped.model.mtp_layers = torch.nn.ModuleList()
    processor = SimpleNamespace(loggers=[])
    engine = SimpleNamespace(model_parts=[wrapped], loss_fn=_objective())
    trainer = SimpleNamespace(engine=engine, metrics_processor=processor)

    assert not bind_builtin_mtp_metrics(trainer)
    assert not processor.loggers
    wrapped.model.mtp_layers.append(torch.nn.Identity())
    original = engine.loss_fn
    engine.loss_fn = object()
    assert not bind_builtin_mtp_metrics(trainer)
    engine.loss_fn = original
    assert bind_builtin_mtp_metrics(trainer)
    assert bind_builtin_mtp_metrics(trainer)
    assert len(processor.loggers) == 1
    assert isinstance(processor.loggers[0], BuiltinMTPMetrics)
    assert original.monitor_builtin_mtp


def test_mtp_loss_is_weighted_masked_and_already_normalized_before_gas_sum():
    objective = _objective()
    chunks = [
        ([0, 1], [1, IGNORE_INDEX], [0, IGNORE_INDEX]),
        ([1, 1], [0, 1], [IGNORE_INDEX, IGNORE_INDEX]),
        ([0, 1], [IGNORE_INDEX, IGNORE_INDEX], [IGNORE_INDEX, IGNORE_INDEX]),
    ]
    denominators = torch.tensor([6, 3, 1])
    metrics = []
    desired = torch.tensor(0.0)
    for chunk, targets in enumerate(chunks):
        labels = tuple(torch.tensor(target) for target in targets)
        preds = tuple(
            torch.tensor([[float(depth + chunk), 0.0], [0.0, -0.5]], requires_grad=True) for depth in range(3)
        )

        objective.monitor_builtin_mtp = False
        baseline, absent = objective(preds, labels, denominators)
        assert not absent
        baseline_grads = torch.autograd.grad(baseline, preds)

        objective.monitor_builtin_mtp = True
        loss, scalars = objective(preds, labels, denominators)
        assert torch.equal(loss, baseline)
        assert all(torch.equal(a, b) for a, b in zip(baseline_grads, torch.autograd.grad(loss, preds), strict=True))
        assert not scalars[_LOSS].requires_grad
        metrics.append(scalars)
        for depth in (1, 2):
            desired += (
                0.2
                * torch.nn.functional.cross_entropy(
                    preds[depth].detach(), labels[depth], ignore_index=IGNORE_INDEX, reduction="sum"
                )
                / denominators[depth]
            )

    reduced = combine_loss_metrics(metrics)
    assert reduced[_ACTIVE] == 1
    exported = {key: value.item() for key, value in reduced.items()}
    BuiltinMTPMetrics().log(exported, 3)
    assert exported == {"mtp/loss": pytest.approx(float(desired))}


@pytest.mark.parametrize("valid", [False, True])
def test_empty_supervision_is_skipped_and_true_zero_is_published(valid):
    objective = _objective()
    objective.monitor_builtin_mtp = True
    preds = (torch.tensor([[0.0, -1000.0]]),) * 2
    labels = (torch.tensor([0]), torch.tensor([0 if valid else IGNORE_INDEX]))
    _, metrics = objective(preds, labels, torch.tensor([1, int(valid)]))
    assert metrics[_LOSS] == 0
    exported = {key: value.item() for key, value in metrics.items()}
    BuiltinMTPMetrics().log(exported, 1)
    assert exported == ({"mtp/loss": 0.0} if valid else {})


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -float("inf")])
def test_mtp_projector_omits_invalid_public_points(value):
    metrics = {_ACTIVE: 1, _LOSS: value}
    BuiltinMTPMetrics().log(metrics, 1)
    assert metrics == {}


def test_zero_scale_does_not_register_despite_built_head():
    model = torch.nn.Module()
    model.mtp_layers = torch.nn.ModuleList([torch.nn.Identity()])
    loss = MTPCrossEntropyLoss(MTPCrossEntropyLoss.Config(mtp_scale=0.0))
    processor = SimpleNamespace(loggers=[])
    trainer = SimpleNamespace(engine=SimpleNamespace(model_parts=[model], loss_fn=loss), metrics_processor=processor)
    assert not bind_builtin_mtp_metrics(trainer)
    assert not loss.monitor_builtin_mtp
    assert not processor.loggers


@pytest.mark.parametrize("supervised", [False, True])
def test_pinned_chunked_upstream_mtp_keeps_objective_and_gradients(supervised):
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.models.common.mtp import MTPCrossEntropyLoss as UpstreamMTPLoss

    model = torch.nn.Module()
    model.mtp_layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    head = torch.nn.Linear(2, 2, bias=False)
    loss_fn = ChunkedLossWrapper(ChunkedLossWrapper.Config(num_chunks=2, loss_fn=UpstreamMTPLoss.Config(mtp_scale=0.4)))
    loss_fn.set_lm_head(head)
    metrics_processor = SimpleNamespace(loggers=[])
    trainer = SimpleNamespace(
        engine=SimpleNamespace(model_parts=[model], loss_fn=loss_fn), metrics_processor=metrics_processor
    )
    values = [torch.eye(2).repeat(2, 1) * (depth + 1) for depth in range(3)]
    labels = (
        torch.tensor([0, 1, 1, 0]),
        torch.tensor([1, 0, IGNORE_INDEX, 1] if supervised else [IGNORE_INDEX] * 4),
        torch.tensor([0, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX] if supervised else [IGNORE_INDEX] * 4),
    )
    global_counts = torch.tensor([4, 3, 1] if supervised else [4, 0, 0])

    def update():
        pred = tuple(value.clone().requires_grad_() for value in values)
        loss, metrics = loss_fn(pred, labels, global_counts)
        loss.backward()
        gradients = [value.grad.clone() for value in (*pred, head.weight)]
        head.zero_grad(set_to_none=True)
        return float(loss.detach()), metrics, gradients

    original_objective = loss_fn.loss_fn
    native_ce = original_objective.cross_entropy_loss
    terms = []

    def counted_ce(*args, **kwargs):
        assert original_objective.cross_entropy_loss is counted_ce
        term, details = native_ce(*args, **kwargs)
        terms.append(term.detach())
        return term, details

    original_objective.cross_entropy_loss = counted_ce
    baseline, diagnostic, expected_grads = update()
    assert diagnostic == {}
    assert len(terms) == 6
    expected_details = {
        "mtp/main/loss/mean": terms[0] + terms[3],
        "mtp/depth-1/loss/mean": terms[1] + terms[4],
        "mtp/depth-2/loss/mean": terms[2] + terms[5],
    }
    terms.clear()
    assert bind_builtin_mtp_metrics(trainer)
    observer = loss_fn.loss_fn
    assert observer.loss is original_objective
    assert bind_builtin_mtp_metrics(trainer)
    assert loss_fn.loss_fn is observer
    (projector,) = metrics_processor.loggers
    actual, observed, actual_grads = update()
    assert actual == baseline
    assert all(torch.equal(x, y) for x, y in zip(expected_grads, actual_grads, strict=True))
    assert len(terms) == 6
    assert original_objective.cross_entropy_loss is counted_ce
    assert observed.keys() == expected_details.keys() | {_ACTIVE, _LOSS}
    assert all(torch.equal(value, observed[key]) for key, value in expected_details.items())
    assert all(not value.requires_grad for value in observed.values())
    expected = sum(float(expected_details[f"mtp/depth-{depth}/loss/mean"]) * 0.2 for depth in (1, 2))
    exported = {key: value.item() for key, value in observed.items()}
    projector.log(exported, 1)
    assert exported == ({"mtp/loss": pytest.approx(expected)} if supervised else {})


def test_pinned_chunked_upstream_inactive_objective_remains_untouched():
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.models.common.mtp import MTPCrossEntropyLoss as UpstreamMTPLoss

    model = torch.nn.Module()
    model.mtp_layers = torch.nn.ModuleList([torch.nn.Identity()])
    loss_fn = ChunkedLossWrapper(ChunkedLossWrapper.Config(loss_fn=UpstreamMTPLoss.Config(mtp_scale=0.0)))
    inner = loss_fn.loss_fn
    processor = SimpleNamespace(loggers=[])
    trainer = SimpleNamespace(engine=SimpleNamespace(model_parts=[model], loss_fn=loss_fn), metrics_processor=processor)
    assert not bind_builtin_mtp_metrics(trainer)
    assert loss_fn.loss_fn is inner
    assert not processor.loggers


def test_native_mtp_without_counts_preserves_nested_metrics_after_interruption():
    from torchtitan.models.common.mtp import MTPCrossEntropyLoss as UpstreamMTPLoss

    model = torch.nn.Module()
    model.mtp_layers = torch.nn.ModuleList([torch.nn.Identity()])
    objective = UpstreamMTPLoss.Config(mtp_scale=0.25).build()
    native_ce = objective.cross_entropy_loss
    native_ce.z_loss_weight = 0.125
    engine = SimpleNamespace(model_parts=[model], loss_fn=objective)
    trainer = SimpleNamespace(engine=engine, metrics_processor=SimpleNamespace(loggers=[]))
    assert bind_builtin_mtp_metrics(trainer)
    assert bind_builtin_mtp_metrics(trainer)
    assert len(trainer.metrics_processor.loggers) == 1

    pred = tuple(torch.eye(2, requires_grad=True) * scale for scale in (1.0, 2.0))
    labels = (torch.tensor([0, 1]), torch.tensor([1, IGNORE_INDEX]))
    with pytest.raises(ValueError, match="one denominator"):
        engine.loss_fn(pred, labels, torch.tensor([2]))
    assert objective.cross_entropy_loss is native_ce

    baseline, empty = objective(pred, labels)
    assert empty == {}
    loss, metrics = engine.loss_fn(pred, labels)
    assert torch.equal(loss, baseline)
    assert metrics[_ACTIVE].item() == 1
    for i, prefix in enumerate(("mtp/main/", "mtp/depth-1/")):
        term, details = native_ce(pred[i], labels[i])
        assert torch.equal(metrics[prefix + "loss/mean"], term.detach())
        assert details.keys() == {"ce_loss/mean", "z_loss/mean"}
        for name, value in details.items():
            assert torch.equal(metrics[prefix + name], value)
    assert torch.equal(metrics[_LOSS], metrics["mtp/depth-1/loss/mean"] * 0.25)
    assert all(not value.requires_grad for value in metrics.values())

    _, masked = engine.loss_fn(pred, (labels[0], torch.full_like(labels[1], IGNORE_INDEX)))
    assert masked[_ACTIVE].item() == 0
    assert masked[_LOSS].item() == 0
    assert objective.cross_entropy_loss is native_ce
