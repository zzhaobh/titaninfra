"""Loss and registration contracts for built-in DeepSeek MTP reporting."""

from types import SimpleNamespace

import pytest
import torch
from torchtitan.components.loss import IGNORE_INDEX, combine_loss_metrics

from titaninfra.models.deepseek_v3.mtp import MTPCrossEntropyLoss
from titaninfra.monitoring.mtp_builtin import _ACTIVE, _LOSS, BuiltinMTPMetrics, bind_builtin_mtp_metrics


def _objective():
    return MTPCrossEntropyLoss(MTPCrossEntropyLoss.Config(mtp_scale=0.4))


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
    from torchtitan.models.common.mtp import MTPLossWrapper

    model = torch.nn.Module()
    model.mtp_layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    head = torch.nn.Linear(2, 2, bias=False)
    loss_fn = ChunkedLossWrapper(ChunkedLossWrapper.Config(num_chunks=2, loss_fn=MTPLossWrapper.Config(mtp_scale=0.4)))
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

    baseline, diagnostic, expected_grads = update()
    original_objective = loss_fn.loss_fn
    assert bind_builtin_mtp_metrics(trainer)
    observer = loss_fn.loss_fn
    assert observer.loss is original_objective
    assert bind_builtin_mtp_metrics(trainer)
    assert loss_fn.loss_fn is observer
    (projector,) = metrics_processor.loggers
    actual, observed, actual_grads = update()
    assert actual == baseline
    assert all(torch.equal(x, y) for x, y in zip(expected_grads, actual_grads, strict=True))
    assert all(torch.equal(value, observed[key]) for key, value in diagnostic.items())
    expected = sum(float(diagnostic[f"mtp/depth-{depth}/loss/mean"]) * 0.2 for depth in (1, 2))
    exported = {key: value.item() for key, value in observed.items()}
    projector.log(exported, 1)
    assert exported == ({"mtp/loss": pytest.approx(expected)} if supervised else {})


def test_pinned_chunked_upstream_inactive_objective_remains_untouched():
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.models.common.mtp import MTPLossWrapper

    model = torch.nn.Module()
    model.mtp_layers = torch.nn.ModuleList([torch.nn.Identity()])
    loss_fn = ChunkedLossWrapper(ChunkedLossWrapper.Config(loss_fn=MTPLossWrapper.Config(mtp_scale=0.0)))
    inner = loss_fn.loss_fn
    processor = SimpleNamespace(loggers=[])
    trainer = SimpleNamespace(engine=SimpleNamespace(model_parts=[model], loss_fn=loss_fn), metrics_processor=processor)
    assert not bind_builtin_mtp_metrics(trainer)
    assert loss_fn.loss_fn is inner
    assert not processor.loggers
