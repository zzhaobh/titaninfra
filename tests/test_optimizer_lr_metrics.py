"""CPU checks for the LR snapshots shared by ordinary and RL training."""

from types import SimpleNamespace

import pytest
import torch

from titaninfra.optimizers.resume import LRSchedulersContainer, current_learning_rates


def _schedule():
    adam = torch.optim.AdamW(
        [
            {"params": [torch.nn.Parameter(torch.ones(2))], "lr": 0.004},
            {"params": [torch.nn.Parameter(torch.ones(2))], "lr": 0.001},
        ]
    )
    muon = torch.optim.Muon([torch.nn.Parameter(torch.eye(2))], lr=0.02)
    schedule = LRSchedulersContainer.Config(warmup_steps=2, decay_type="linear").build(
        optimizers=[adam, muon], training_steps=6
    )
    return adam, muon, schedule


def test_group_lrs_match_updates_through_warmup_resume_and_decay():
    adam, muon, schedule = _schedule()
    used = {}

    def record(optimizer, args, kwargs):
        used[type(optimizer).__name__] = [group["lr"] for group in optimizer.param_groups]

    for step, multiplier in enumerate((0.5, 1.0, 1.0, 0.75, 0.5, 0.25)):
        if step == 3:
            checkpoint = schedule.state_dict()
            adam, muon, schedule = _schedule()
            schedule.load_state_dict(checkpoint)

        snapshot = schedule.get_metrics()
        used.clear()
        for optimizer in (adam, muon):
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    parameter.grad = torch.ones_like(parameter)
            with optimizer.register_step_pre_hook(record):
                optimizer.step()
        schedule.step()

        assert snapshot == {
            "lr/AdamW/0": used["AdamW"][0],
            "lr/AdamW/1": used["AdamW"][1],
            "lr/Muon": used["Muon"][0],
        }
        assert used["AdamW"] == pytest.approx([0.004 * multiplier, 0.001 * multiplier])
        assert used["Muon"] == pytest.approx([0.02 * multiplier])


def test_live_overrides_flatten_across_optimizers_and_omit_empty_groups():
    adam, muon, schedule = _schedule()
    extra = torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))], lr=0.008)
    other = torch.optim.lr_scheduler.LambdaLR(extra, lambda step: 1.0)
    assert current_learning_rates([other]) == {"lr/AdamW": 0.008}
    muon.param_groups[0]["params"].clear()
    adam.param_groups[0]["lr"] = 0.0
    adam.param_groups[1]["lr"] = rate = torch.tensor(0.003, dtype=torch.float64)
    snapshot = current_learning_rates([*schedule, other])
    rate.fill_(0.5)
    assert snapshot == {"lr/AdamW/0": 0.0, "lr/AdamW/1": 0.003, "lr/AdamW/2": 0.008}


def test_captured_group_uses_host_mirror_without_reading_device_tensor():
    adam, _, schedule = _schedule()
    for group in adam.param_groups:
        group["lr"] = torch.empty((), device="meta")
    assert schedule.get_metrics() == {"lr/AdamW/0": 0.002, "lr/AdamW/1": 0.0005, "lr/Muon": 0.01}
    with pytest.raises(RuntimeError, match="host mirror"):
        current_learning_rates([SimpleNamespace(optimizer=adam)])


def test_rl_exports_only_committed_learning_rates_even_with_a_stale_manifest():
    from titaninfra.rl.metrics_export import RLMetricsExporter
    from titaninfra.rl.scheduling.controller import RunState, StepResult

    _, _, schedule = _schedule()
    rows = []
    writer = SimpleNamespace(log=lambda metrics, step: rows.append((step, metrics)))
    exporter = RLMetricsExporter(sink=None, loggers=[writer], task="rl", run_id="run", attempt=1)
    for serial, updated in enumerate((False, True, False)):
        result = StepResult(
            state=RunState.COMMITTED,
            committed_version=min(1, serial),
            accepted=int(updated),
            excluded=int(not updated),
            pending=0,
            optimizer_updated=updated,
            training_metrics={key: [value, value] for key, value in schedule.get_metrics().items()},
        )
        exporter.export_step(serial=serial, result=result)
    assert [(step, key, value) for step, row in rows for key, value in row.items() if key.startswith("train/lr/")] == [
        (1, "train/lr/AdamW/0", 0.002),
        (1, "train/lr/AdamW/1", 0.0005),
        (1, "train/lr/Muon", 0.01),
    ]


@pytest.mark.parametrize("archived", [False, True])
def test_ordinary_direct_and_archived_history_normalize_lr_once(archived):
    from titaninfra.monitoring.adapters import RunWandBLogger
    from titaninfra.monitoring.experiment import OrdinaryProjection

    rows = []
    logger = object.__new__(RunWandBLogger)
    logger.tag = None
    logger._defined_train_metrics = set()
    logger.wandb = SimpleNamespace(define_metric=lambda *args, **kwargs: None, log=rows.append)
    raw = {"lr/Muon": 0.01, "lr/AdamW/1": 0.002, "loss": 1.25}
    expected = {"train/lr/Muon": 0.01, "train/lr/AdamW/1": 0.002, "loss": 1.25}
    if archived:
        journal = []
        output = SimpleNamespace(
            identity=SimpleNamespace(task="sft", run_id="run", attempt=1),
            metrics_sink=SimpleNamespace(emit=journal.append),
        )
        projection = OrdinaryProjection(output, {}, wandb=None, trackio=False)
        projection.wandb = SimpleNamespace(log=lambda payload, step: logger.log(payload["metrics"], step))
        trackio = []
        projection.trackio = SimpleNamespace(log=lambda metrics, step: trackio.append((step, metrics)))
        projection.log(raw, 7)
        assert journal[0]["scalars"] == expected
        assert trackio == [(7, expected)]
    else:
        logger.log(raw, 7)
    assert rows == [{**expected, "trainer/step": 7}]
    assert "lr/Muon" in raw
