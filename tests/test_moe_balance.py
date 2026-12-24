"""Unit tests for moe balance."""

import dataclasses

import pytest

from titaninfra.models.moe_balance import (
    _REGISTRY,
    MoEBalanceSpec,
    get_moe_balance,
    register_moe_balance,
    resolve_balance,
    resolve_gamma_at,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    snapshot = dict(_REGISTRY)
    yield
    _REGISTRY.clear()
    _REGISTRY.update(snapshot)


class _FakeModelConfig:
    def __init__(self, moe_load_balance_coeff=None, moe_aux_loss_coeff=None):
        self.moe_load_balance_coeff = moe_load_balance_coeff
        self.moe_aux_loss_coeff = moe_aux_loss_coeff


def test_unregistered_family_returns_all_none():
    spec = get_moe_balance("nonexistent_family")
    assert spec.bias_gamma is None and spec.aux_coeff is None
    assert spec.aux_scope == "sequence"


@pytest.mark.parametrize("field,value", [("freeze_after", 100), ("calibration_multiplier", 20.0)])
def test_no_expert_bias_keeps_lr_calibration_but_rejects_bias_controls(field, value):
    from tests.conftest import make_test_model_config, make_test_train_config
    from titaninfra.config._moe_balance import validate_bias_schedule

    model = make_test_model_config(name="qwen3/debugmodel_moe")
    train = make_test_train_config(data_loading="full_preload", moe_bias_schedule={"calibration_steps": 2})
    validate_bias_schedule(model, train)
    updated = train.model_copy(update={"moe_bias_schedule": {field: value}})
    with pytest.raises(ValueError, match=f"train.moe_bias_schedule.{field}"):
        validate_bias_schedule(model, updated)
    validate_bias_schedule(make_test_model_config(name="deepseek_v3/debugmodel"), updated)


@pytest.mark.parametrize("field,value", [("freeze_after", 2), ("calibration_multiplier", 10.0)])
def test_frozen_bias_rejects_ineffective_schedule_before_launch(field, value):
    from tests.conftest import make_test_model_config, make_test_train_config
    from titaninfra.config._moe_balance import validate_bias_schedule
    from titaninfra.engine.pretrain import run_train

    model = make_test_model_config(name="deepseek_v3/debugmodel", freeze_expert_bias=True)
    train = make_test_train_config(data_loading="full_preload", moe_bias_schedule={"calibration_steps": 2})
    validate_bias_schedule(model, train)
    changed = train.model_copy(update={"moe_bias_schedule": {field: value}})
    with pytest.raises(ValueError, match=rf"model.freeze_expert_bias=True.*train.moe_bias_schedule.{field}"):
        run_train(model, changed, [])
    validate_bias_schedule(model.model_copy(update={"freeze_expert_bias": False}), changed)
    validate_bias_schedule(model, train)


def test_disabled_calibration_rejects_an_unused_multiplier_without_mutating_the_schedule():
    from pydantic import ValidationError

    from titaninfra.config import MoEBiasSchedule

    message = "calibration_multiplier=10.0 requires calibration_steps > 0"
    with pytest.raises(ValidationError, match=message):
        MoEBiasSchedule(calibration_multiplier=10)
    active = MoEBiasSchedule(calibration_steps=1, calibration_multiplier=10)
    with pytest.raises(ValidationError, match=message):
        active.calibration_steps = 0
    assert active.calibration_steps == 1
    assert active.model_copy(update={"calibration_multiplier": 50, "calibration_steps": 0}) == MoEBiasSchedule()


def test_register_and_get():
    register_moe_balance("fam_x", MoEBalanceSpec(bias_gamma=1e-3, aux_coeff=1e-4))
    spec = get_moe_balance("fam_x")
    assert spec.bias_gamma == 1e-3 and spec.aux_coeff == 1e-4
    assert resolve_balance("fam_x", _FakeModelConfig(moe_load_balance_coeff=0)).bias_gamma == 0


def test_duplicate_register_raises():
    register_moe_balance("fam_dup", MoEBalanceSpec(bias_gamma=1e-3))
    with pytest.raises(ValueError, match="already registered"):
        register_moe_balance("fam_dup", MoEBalanceSpec(bias_gamma=2e-3))


def test_spec_is_frozen():
    spec = MoEBalanceSpec(bias_gamma=1e-3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.bias_gamma = 2e-3  # type: ignore[misc]


def test_resolve_override_numeric_when_family_declares():
    register_moe_balance("fam_r1", MoEBalanceSpec(bias_gamma=1e-3, aux_coeff=1e-4))
    cfg = _FakeModelConfig(moe_load_balance_coeff=5e-3, moe_aux_loss_coeff=2e-4)
    spec = resolve_balance("fam_r1", cfg)
    assert spec.bias_gamma == 5e-3 and spec.aux_coeff == 2e-4
    assert spec.aux_scope == "sequence"


def test_resolve_rejects_bias_when_family_silent():
    register_moe_balance("fam_r2", MoEBalanceSpec())
    cfg = _FakeModelConfig(moe_load_balance_coeff=1e-3)
    with pytest.raises(ValueError, match="moe_load_balance_coeff=.*fam_r2"):
        resolve_balance("fam_r2", cfg)


def test_resolve_rejects_aux_when_family_silent():
    register_moe_balance("fam_r2b", MoEBalanceSpec(bias_gamma=1e-3))
    cfg = _FakeModelConfig(moe_aux_loss_coeff=1e-4)
    with pytest.raises(ValueError, match="moe_aux_loss_coeff=.*fam_r2b"):
        resolve_balance("fam_r2b", cfg)


def test_custom_family_supports_only_its_registered_mechanism():
    from tests.conftest import make_test_model_config
    from titaninfra import models

    models.register_moe_balance("private_moe", models.MoEBalanceSpec(aux_coeff=0.1, aux_scope="global"))
    model = make_test_model_config(name="private_moe/debug", moe_aux_loss_coeff=0.0)
    assert resolve_balance(model.family, model) == MoEBalanceSpec(aux_coeff=0.0, aux_scope="global")
    with pytest.raises(ValueError, match="moe_load_balance_coeff=.*private_moe"):
        model.model_copy(update={"moe_load_balance_coeff": 0.1})


@pytest.mark.parametrize("family", ["deepseek_v3", "deepseek_v4"])
def test_builtin_overrides_keep_the_other_family_default(family):
    from tests.conftest import make_test_model_config

    model = make_test_model_config(name=f"{family}/debugmodel")
    assert resolve_balance(family, model) == MoEBalanceSpec(bias_gamma=1e-3, aux_coeff=0.0)
    model.moe_aux_loss_coeff = 1e-4
    assert resolve_balance(family, model) == MoEBalanceSpec(bias_gamma=1e-3, aux_coeff=1e-4)
    model.moe_aux_loss_coeff = 0.0
    assert resolve_balance(family, model) == MoEBalanceSpec(bias_gamma=1e-3, aux_coeff=0.0)
    model.moe_load_balance_coeff = 0.002
    assert resolve_balance(family, model) == MoEBalanceSpec(bias_gamma=0.002, aux_coeff=0.0)


@pytest.mark.parametrize("family", ["deepseek_v3", "deepseek_v4", "inkling2_loop"])
@pytest.mark.parametrize("frozen", [False, True])
def test_builtin_bias_requires_a_positive_step_size(family, frozen):
    from tests.conftest import make_test_model_config

    options = dict(name=f"{family}/debugmodel", freeze_expert_bias=frozen)
    model = make_test_model_config(**options, moe_load_balance_coeff=0.02)
    message = rf"{family} requires moe_load_balance_coeff > 0.*freeze_expert_bias=True"
    with pytest.raises(ValueError, match=message):
        make_test_model_config(**options, moe_load_balance_coeff=0)
    with pytest.raises(ValueError, match=message):
        model.model_copy(update={"moe_load_balance_coeff": 0})
    with pytest.raises(ValueError, match=message):
        model.moe_load_balance_coeff = 0
    assert model.moe_load_balance_coeff == 0.02
    with pytest.raises(ValueError, match=message):
        resolve_balance(family, _FakeModelConfig(moe_load_balance_coeff=0))


def test_resolve_coupled_bias_and_aux():
    register_moe_balance("fam_r3", MoEBalanceSpec(bias_gamma=1e-3, aux_coeff=1e-4))
    spec = resolve_balance("fam_r3", _FakeModelConfig())
    assert spec.bias_gamma == 1e-3 and spec.aux_coeff == 1e-4


def test_resolve_no_override_returns_base_identity():
    base = MoEBalanceSpec(bias_gamma=1e-3, aux_coeff=1e-4)
    register_moe_balance("fam_r4", base)
    spec = resolve_balance("fam_r4", _FakeModelConfig())
    assert spec is base


class TestResolveGammaAt:
    BASE = 1e-3

    def test_base_gamma_none_returns_none(self):
        assert resolve_gamma_at(5, None, calibration_steps=10,
                                calibration_multiplier=50.0, freeze_after=None) is None

    def test_calibration_boost_first_steps(self):
        g = resolve_gamma_at(1, self.BASE, calibration_steps=3,
                             calibration_multiplier=50.0, freeze_after=None)
        assert abs(g - 5e-2) < 1e-12

    def test_calibration_boundary_inclusive(self):
        g = resolve_gamma_at(3, self.BASE, calibration_steps=3,
                             calibration_multiplier=10.0, freeze_after=None)
        assert abs(g - 1e-2) < 1e-12

    def test_base_after_calibration(self):
        g = resolve_gamma_at(4, self.BASE, calibration_steps=3,
                             calibration_multiplier=10.0, freeze_after=None)
        assert abs(g - self.BASE) < 1e-12

    def test_freeze_after_returns_zero(self):
        assert resolve_gamma_at(101, self.BASE, calibration_steps=0,
                                calibration_multiplier=50.0, freeze_after=100) == 0.0

    def test_freeze_boundary_still_updates(self):
        g = resolve_gamma_at(100, self.BASE, calibration_steps=0,
                             calibration_multiplier=50.0, freeze_after=100)
        assert abs(g - self.BASE) < 1e-12

    def test_freeze_takes_priority_over_calibration(self):
        assert resolve_gamma_at(5, self.BASE, calibration_steps=10,
                                calibration_multiplier=50.0, freeze_after=3) == 0.0

    def test_no_schedule_returns_base(self):
        g = resolve_gamma_at(999, self.BASE, calibration_steps=0,
                             calibration_multiplier=50.0, freeze_after=None)
        assert abs(g - self.BASE) < 1e-12
