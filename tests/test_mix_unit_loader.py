"""Mixing policy, archive compatibility and observation at committed boundaries."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.conftest import make_test_train_config
from tests.test_stream_loss_data import _IDS, _build, _grain, _streams
from titaninfra.config._grain_schedule import execution_settings
from titaninfra.monitoring.ordinary import OrdinaryRunOutput
from titaninfra.planning.recovery import _check_schedule


def _take(loader):
    update = loader.prepare_step()
    iterator = iter(loader)
    for _ in range(update.gas):
        next(iterator)
    loader.commit(update.step)
    return update


def test_explicit_rows_survive_export_and_legacy_resume(tmp_path):
    train = make_test_train_config()
    row = train.model_copy(update={"mix_unit": "row"})
    assert train.mix_unit is None and row.mix_unit == "row"
    assert "mix_unit" not in train.model_dump(mode="json")
    assert row.model_dump(mode="json")["mix_unit"] == "row"
    assert "mix_unit" not in execution_settings(row)
    cfg = replace(_grain(_streams(tmp_path)), mix_unit=None)
    with _build(cfg) as implicit, _build(replace(cfg, mix_unit="row")) as explicit:
        assert implicit.mix_unit == "input_tokens"
        _take(explicit)
        state = explicit.state_dict()
        assert b'"mix_unit"' not in state["data_plan"]
        implicit.load_state_dict(state)
        assert implicit.mix_unit == "row"
        assert implicit.state_dict() == state
        assert _take(implicit) == _take(explicit)


@pytest.mark.parametrize("unit", ["input_tokens", "loss_tokens"])
def test_global_token_mode_is_bound_to_cursor_not_validation_or_logging(tmp_path, unit):
    requested = unit if unit == "input_tokens" else None
    cfg = replace(_grain(_streams(tmp_path)), mix_unit=requested, saved_mix_unit=unit if requested is None else None)
    assert cfg.for_validation(1).mix_unit == "row"
    plain = replace(cfg, stream_loss_ids=(), mix_unit=None, saved_mix_unit=None)
    with _build(cfg) as loader, _build(plain) as restored, _build(replace(plain, mix_unit="row")) as incompatible:
        assert loader.committed_stream_epochs() == dict.fromkeys(_IDS, 0)
        assert loader.prepare_step() is not None
        assert loader.committed_stream_epochs() == dict.fromkeys(_IDS, 0)
        pending = loader.info
        it = iter(loader)
        for _ in range(pending.gas):
            next(it)
        loader.commit(pending.step)
        # Each of the two packed rows consumes six source tokens. Only whole
        # source records count, even when part of the next one is already read.
        assert loader.committed_stream_epochs() == {"z": 2 / 24, "a": 1 / 24}
        state = loader.state_dict()
        restored.load_state_dict(state)
        assert restored.mix_unit == unit
        assert restored.committed_stream_epochs() == loader.committed_stream_epochs()
        assert _take(loader) == _take(restored)
        assert loader.state_dict() == restored.state_dict()
        with pytest.raises(ValueError, match="mix_unit"):
            incompatible.load_state_dict(state)


@pytest.mark.parametrize("unit", ["input_tokens", "loss_tokens"])
def test_checkpoint_settings_reject_changed_unit_before_mesh_allocation(unit):
    train = make_test_train_config(mix_unit=unit if unit == "input_tokens" else None)
    settings = execution_settings(train, mix_unit=unit)
    assert settings["mix_unit"] == unit
    _check_schedule(settings, train, None, 0, [])
    _check_schedule(settings, make_test_train_config(), None, 0, [])
    for other in {"row", "input_tokens"} - {unit}:
        with pytest.raises(ValueError, match="mix_unit"):
            _check_schedule(settings, make_test_train_config(mix_unit=other), None, 0, [])


def test_removed_unit_rejected_before_opening_grain_sources(tmp_path, monkeypatch):
    from titaninfra.data import grain_loader

    monkeypatch.setattr(grain_loader, "streams", lambda *a, **kw: pytest.fail("opened the source"))
    with pytest.raises(ValueError, match="mix_unit"):
        _build(replace(_grain(_streams(tmp_path)), mix_unit="loss_tokens"))


def test_run_output_records_the_effective_unit_without_a_scalar_sink():
    output = Mock(state={})
    OrdinaryRunOutput.record_mix_unit(output, "input_tokens")
    assert output.state["mix_unit"] == "input_tokens"
    output.persist.assert_called_once_with()


def _output(loader, grain, step=0, rank=0):
    trainer = SimpleNamespace(
        dataloader=loader,
        engine=SimpleNamespace(num_completed_steps=step),
        config=SimpleNamespace(training=SimpleNamespace(steps=2)),
    )
    return SimpleNamespace(rank=rank, state={}, trainer=trainer, _train=SimpleNamespace(uses_grain=grain))


def test_grain_exposure_uses_committed_cursor_even_with_resume_peek(tmp_path):
    cfg = replace(_grain(_streams(tmp_path)), stream_loss_ids=(), mix_unit=None)
    with _build(cfg) as reference, _build(cfg) as restored:
        _take(reference)
        state = reference.state_dict()
        restored.load_state_dict(state)
        pending = restored.prepare_step()
        output = _output(restored, True, step=1)
        OrdinaryRunOutput.record_stream_exposure(output, "start")
        assert restored.state_dict() == state and restored.info == pending
        start = output.state["stream_exposure"]["start"]
        assert start["completed_steps"] == 1
        assert sum(row["committed"] for row in start["streams"].values()) == 10
        assert pending == _take(reference)
        iterator = iter(restored)
        for _ in range(pending.gas):
            next(iterator)
        restored.commit(pending.step)
        output.trainer.engine.num_completed_steps = 2
        OrdinaryRunOutput.record_stream_exposure(output, "finish")
        finish = output.state["stream_exposure"]["finish"]
        assert finish["completed_steps"] == 2
        assert sum(row["committed"] for row in finish["streams"].values()) == 20
        assert restored.state_dict() == reference.state_dict()


def test_preload_exposure_without_scalar_logging_or_extra_draws(tmp_path):
    from titaninfra.data.token_dataloader import TokenTextDataLoader

    cfg = TokenTextDataLoader.Config(streams=_streams(tmp_path))
    with _build(cfg) as plain, _build(cfg) as tracked:
        output = _output(tracked, False)
        OrdinaryRunOutput.record_stream_exposure(output, "start")
        assert plain.state_dict() == tracked.state_dict()
        for _ in range(2):
            assert next(plain).input.tolist() == next(tracked).input.tolist()
        output.trainer.engine.num_completed_steps = 2
        OrdinaryRunOutput.record_stream_exposure(output, "finish")
        assert plain.state_dict() == tracked.state_dict()
        reports = output.state["stream_exposure"]
        assert sum(s["committed"] for s in reports["start"]["streams"].values()) == 0
        assert sum(s["committed"] for s in reports["finish"]["streams"].values()) == 20


def test_only_rank_zero_reads_exposure():
    output = _output(None, True, rank=1)
    OrdinaryRunOutput.record_stream_exposure(output, "start")
    assert not output.state
