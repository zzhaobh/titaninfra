"""Check the effective mix against Grain metadata, including snapshots without a schedule."""

import json
from dataclasses import replace

import pytest

from tests.test_preflight_recovery import _data, _encoded, _plan, _seal

_UNITS = ("row", "input_tokens", "loss_tokens")


def test_archived_mix_requires_matching_grain_main_cursor_before_reading_sources():
    from tests.conftest import make_test_model_config, make_test_train_config
    from titaninfra.config import TrainConfig
    from titaninfra.config.rl import RLConfig
    from titaninfra.engine.grain import data_loaders, resume_options
    from titaninfra.planning.recovery import plan_recovery

    fields = make_test_train_config(seq_len=8).model_dump()
    train = TrainConfig.from_manifest(fields | {"mix_unit": "loss_tokens"})
    model = make_test_model_config(name="qwen3/8B")
    with pytest.raises(ValueError, match="loss_tokens.*RL"):
        RLConfig._bind_rollout_input(train)
    with pytest.raises(ValueError, match="loss_tokens cursor"):
        data_loaders([], train, model, None, None)
    for data in (None, _data()):
        with pytest.raises(ValueError, match="loss_tokens cursor"):
            resume_options(data, train)
        with pytest.raises(ValueError, match="loss_tokens cursor"):
            plan_recovery(model, train, dp=4, checkpoint=data)
    data = _data()
    data["mix_unit"] = data["planner"]["mix_unit"] = "loss_tokens"
    options = resume_options(dict(data, pad=0, weighted=False, streams=[]), train)
    assert options["saved_mix_unit"] == "loss_tokens"
    assert plan_recovery(model, train, dp=4, checkpoint=_seal(data)).step == 1


@pytest.mark.parametrize("unit", _UNITS)
def test_original_loader_state_checks_explicit_unit_without_an_info_header(tmp_path, unit):
    from tests.test_stream_loss_data import _build, _grain, _streams

    request = None if unit == "loss_tokens" else unit
    cfg = replace(_grain(_streams(tmp_path)), mix_unit=request, saved_mix_unit=unit if request is None else None)
    with _build(cfg) as loader:
        update = loader.prepare_step()
        it = iter(loader)
        for _ in range(update.gas):
            next(it)
        loader.commit(update.step)
        state = loader.state_dict()
    data = json.loads(state["data_plan"])
    if unit == "row":
        assert "mix_unit" not in data and "mix_unit" not in data["planner"]
    else:
        assert data["mix_unit"] == data["planner"]["mix_unit"] == unit
    dcp = {"dataloader": state, "train_state": {"step": 1}, "grain": {"snapshot": b"opaque"}}
    for checkpoint in (data, state, dcp, {"data": data}):
        inherited = _plan(checkpoint, seq_len=5)
        assert inherited.step == 1 and inherited.saved_target == 10
        if request is not None:
            assert _plan(checkpoint, seq_len=5, mix_unit=request) == inherited
        for other in {"row", "input_tokens"} - {unit}:
            with pytest.raises(ValueError, match="train.mix_unit.*fresh cursor"):
                _plan(checkpoint, seq_len=5, mix_unit=other)


@pytest.mark.parametrize("outer,inner", [(None, None), ("bad", "bad"), ("row", "input_tokens"), ("loss_tokens", "row")])
def test_resealed_cursor_requires_consistent_units(outer, inner):
    data = _data()
    if outer != "row":
        data["mix_unit"] = outer
    if inner != "row":
        data["planner"]["mix_unit"] = inner
    with pytest.raises(ValueError, match="mix_unit"):
        _plan({"data_plan": _encoded(_seal(data))})


def test_schedule_and_cursor_must_agree_even_when_train_omits_unit():
    data = _data()
    schedule = {"mix_unit": "loss_tokens"}
    checkpoint = {"data": data, "info": {"schedule": schedule}}
    with pytest.raises(ValueError, match="schedule.mix_unit"):
        _plan(checkpoint)
    data["mix_unit"] = data["planner"]["mix_unit"] = "loss_tokens"
    _seal(data)
    assert _plan(checkpoint).step == 1
    # A partial schedule cannot imply legacy row sampling.
    schedule.clear()
    assert _plan(checkpoint).step == 1
    assert _plan({"planner": {"target": 16}}, mix_unit="input_tokens").pending
    with pytest.raises(ValueError, match="mix_unit.*fresh cursor"):
        _plan({"planner": {"mix_unit": "loss_tokens"}}, mix_unit="input_tokens")


@pytest.mark.parametrize("calibrated,trained", [(1, 0), (2, 1)])
def test_phase_checks_main_before_selecting_active_cursor(calibrated, trained):
    options = dict(grain_budget_policy="cumulative", moe_bias_schedule={"calibration_steps": 2})
    prefix = _data(mode="infinite", policy="cumulative", step=calibrated, steps=2)
    main = _data(policy="cumulative", step=trained)
    checkpoint = {"calibration": {"data_plan": _encoded(prefix)}, "main": {"data_plan": _encoded(main)}}
    assert _plan(checkpoint, **options).step == calibrated + trained
    with pytest.raises(ValueError, match="main.mix_unit.*fresh cursor"):
        _plan(checkpoint, mix_unit="input_tokens", **options)
    prefix["mix_unit"] = prefix["planner"]["mix_unit"] = "loss_tokens"
    checkpoint["calibration"]["data_plan"] = _encoded(_seal(prefix))
    with pytest.raises(ValueError, match="calibration.mix_unit"):
        _plan(checkpoint, **options)
