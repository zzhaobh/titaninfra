"""Check stream CE across DCP restarts, rejected updates and the final reporting window."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.conftest import make_test_train_config
from tests.test_stream_loss_data import _IDS, _build, _check, _grain, _streams
from titaninfra.checkpointing.grain import peek
from titaninfra.config._grain_schedule import execution_settings, layer_rates, schedule_recipe
from titaninfra.monitoring.stream_loss import STREAM_SUMS, StreamLossWindow, emit_stream_metrics, stream_sums


def _round_trip(path, source, target):
    saved = source.state_dict()
    dcp.save({"dataloader": saved}, checkpoint_id=path, no_dist=True)
    state = {"dataloader": target.state_dict()}
    assert state["dataloader"] != saved
    dcp.load(state, checkpoint_id=path, no_dist=True)
    assert state["dataloader"] == saved
    target.load_state_dict(state["dataloader"])
    assert target.state_dict() == saved


def _same_training_batch(source, target, *, enabled):
    for name in ("input", "labels", "padding_mask", "positions"):
        assert torch.equal(getattr(source, name), getattr(target, name))
    tracked, plain = (source, target) if enabled else (target, source)
    assert "stream_ids" not in plain.model_kwargs.get("loss_kwargs", {})
    _check(tracked)


@pytest.mark.parametrize("enabled", [False, True])
def test_grain_dcp_restores_exact_next_step_across_monitoring_change(tmp_path, enabled):
    tracked = _grain(_streams(tmp_path))
    plain = replace(tracked, stream_loss_ids=())
    before, after = (tracked, plain) if enabled else (plain, tracked)
    with _build(before) as left, _build(after) as right:
        first = left.prepare_step()
        it = iter(left)
        for _ in range(first.gas):
            next(it)
        left.commit(first.step)
        _round_trip(tmp_path / "step-1", left, right)

        def checkpoint_next(loader):
            cfg = SimpleNamespace(training=SimpleNamespace(steps=2))
            return peek(SimpleNamespace(dataloader=loader, config=cfg))

        assert checkpoint_next(left) == checkpoint_next(right)
        update = left.prepare_step()
        assert update == right.prepare_step()
        src, dst = iter(left), iter(right)
        for _ in range(update.gas):
            _same_training_batch(next(src), next(dst), enabled=enabled)
        for loader in (left, right):
            loader.commit(update.step)
        assert left.state_dict() == right.state_dict()
        assert checkpoint_next(left) == checkpoint_next(right)


@pytest.mark.parametrize("enabled", [False, True])
def test_preload_dcp_preserves_cursor_and_draws_across_monitoring_change(tmp_path, enabled):
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    tracked = TokenTextDataLoader.Config(
        streams=_streams(tmp_path, short=True), mix_unit="row", shuffle_seed=1, stream_loss_ids=_IDS
    )
    plain = replace(tracked, stream_loss_ids=())
    before, after = (tracked, plain) if enabled else (plain, tracked)
    with _build(before) as left, _build(after) as right:
        next(left)
        assert left.state_dict() == {"token_loader_version": 2, "yielded": (1, 2, 1, 5), "world_size": 1}
        _round_trip(tmp_path / "step-1", left, right)
        for _ in range(3):
            _same_training_batch(next(left), next(right), enabled=enabled)
            assert left.state_dict() == right.state_dict()


def test_stream_reporting_is_not_a_grain_training_schedule():
    train = make_test_train_config(logging={"metrics": {"interval": 3}})
    for enabled in (False, True):
        changed = train.model_copy(update={"logging": {"metrics": {"stream_loss": enabled}}})
        assert changed.logging.metrics.stream_loss is enabled
        assert changed.logging.metrics.interval == 3
        for projection in (execution_settings, layer_rates, schedule_recipe):
            assert projection(changed) == projection(train)


def _stage(window, owner, *values):
    groups = []
    for value in values:
        ce = torch.tensor([value], dtype=torch.float32)
        sums = stream_sums(torch.tensor([owner]), ce, ce, torch.tensor([1]), None, count=len(_IDS))
        groups.append([{STREAM_SUMS: sums}])
    with window.capture():
        window.consume_replay(groups, groups=len(groups))
    for group in groups:
        group[0][STREAM_SUMS].fill_(float("nan"))


@pytest.mark.parametrize("failure", ["epoch", "shape", "dtype"])
def test_rejected_replay_commit_keeps_the_previous_window(failure):
    window = StreamLossWindow(_IDS, device="cpu", replay=True)
    _stage(window, 0, 2)
    window.commit(1, data_epochs={"z": 0.25})
    _stage(window, 1, 99)
    # Grain commits after capture exits. An invalid commit must not advance
    # the last known epoch or leak the rejected CE into the next report.
    if failure == "epoch":
        with pytest.raises(ValueError, match="data epoch"):
            window.commit(1, data_epochs={"unknown": 0.5})
    else:
        invalid = torch.tensor([1, 2]) if failure == "shape" else torch.tensor(1 + 2j)
        with pytest.raises(RuntimeError):
            window.commit(invalid, data_epochs={"z": 0.5})
    _stage(window, 0, 4)
    window.commit(torch.tensor(1))
    metrics = window.flush()
    assert metrics["data_epoch_stream/z"] == 0.25
    assert metrics["tokens_stream/z"] == 2 and metrics["tokens_stream/a"] == 0
    assert metrics["loss_stream/z"] == metrics["loss_contribution_stream/z"] == 3
    assert "loss_stream/a" not in metrics


def test_replay_partial_window_reaches_wandb_once(tmp_path, monkeypatch):
    from titaninfra.monitoring.adapters import RunWandBLogger
    from titaninfra.monitoring.experiment import OrdinaryProjection

    # Exercise the production queue and logger. Replace only the external SDK.
    sdk = Mock(run=SimpleNamespace(resumed=False, summary={}))
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    logger = RunWandBLogger(SimpleNamespace(), log_dir=str(tmp_path))
    events = []
    output = SimpleNamespace(
        identity=SimpleNamespace(task="sft", run_id="tiny", attempt=2),
        metrics_sink=SimpleNamespace(emit=events.append),
    )
    projection = OrdinaryProjection(output, {}, logger, trackio=False)
    processor = SimpleNamespace(loggers=[projection])
    try:
        window = StreamLossWindow(_IDS, device="cpu", replay=True)
        _stage(window, 1, 2, 6)
        window.commit(2)
        emit_stream_metrics(processor, window.flush(), 5)
        emit_stream_metrics(processor, window.flush(), 5)
    finally:
        projection.finish()

    assert len(events) == 1 and events[0]["trainer/step"] == 5
    values = events[0]["scalars"]
    assert values["loss_stream/a"] == 4 and values["tokens_stream/a"] == 2
    assert "loss_stream/z" not in values and values["tokens_stream/z"] == 0
    sdk.log.assert_called_once_with({**values, "trainer/step": 5})
    sdk.finish.assert_called_once_with()
