"""Layer learning-rate handoff for the existing Inkling training entry points."""

import re
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_train_config
from titaninfra.engine._pretrain_helpers import (
    _adamw_shared_kwargs,
    _build_optimizer_config,
    _layer_lr_adamw_groups,
)
from titaninfra.rl.services.trainer import _rl_param_groups

_PATTERN = r"^layers\.(?:[6-9]|1[0-7])\."
_MINI = SimpleNamespace(family="inkling2_loop", name="inkling2_loop/Mini")


@pytest.mark.parametrize("mode", ["pretrain", "sft"])
def test_existing_mini_grain_adamw_routes_physical_loop_layers(mode, tmp_path, monkeypatch):
    from examples.inkling2_loop import build_config
    from titaninfra.engine import grain
    from titaninfra.engine.pretrain import build_model_spec

    model, train, streams = build_config(mode, hf_path="mini", data="dataset", output=str(tmp_path))
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setattr(grain, "data_loaders", lambda *args, **kwargs: ("train", None))
    assert grain.loaders(streams, train, model, build_model_spec(model, train), "mini") == ("train", None)
    groups = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    optimizer = _build_optimizer_config(train, groups, model)
    override, base = optimizer.optimizers
    assert override.lr == train.optimizer.lr * 0.5
    assert base.lr == train.optimizer.lr
    assert re.search(override.pattern, "layers.6.attention.q_proj.weight")
    assert re.search(override.pattern, "layers.17.ffn_norm.weight")
    assert not re.search(override.pattern, "layers.18.attention.q_proj.weight")
    assert not re.search(override.pattern, "vision_encoder.layers.6.attention.q_proj.weight")


def test_inkling_muon_engine_uses_raw_multipliers_without_overwriting_global_rates():
    train = make_test_train_config(
        optimizer={"name": "MuonAdamW", "lr": 1e-4, "muon_lr": 2e-4, "layer_lr_overrides": {_PATTERN: 0.5}},
    )
    assert _rl_param_groups(train, None, _adamw_shared_kwargs(train)) == []
    config = _build_optimizer_config(train, [], _MINI)
    assert config.layer_lr_overrides == {_PATTERN: 0.5}
    assert config.muon_lr == 2e-4
    assert len(config.optimizers) == 1 and config.optimizers[0].lr == 1e-4

    with pytest.raises(ValueError, match="require Inkling-2-Mini"):
        _build_optimizer_config(train, [], SimpleNamespace(name="kimi_k3/test"))
    critic = SimpleNamespace(lr_multiplier=0.1)
    with pytest.raises(ValueError, match="specific optimizer groups"):
        _build_optimizer_config(train, _rl_param_groups(train, critic, _adamw_shared_kwargs(train)), _MINI)


@pytest.mark.parametrize(
    "overrides", [{"": 1.0}, {"[": 0.5}, {_PATTERN: True}, {_PATTERN: -1}, {_PATTERN: float("inf")}]
)
def test_layer_lr_override_rejects_invalid_patterns_or_multipliers(overrides):
    with pytest.raises(ValueError, match="layer_lr_overrides"):
        make_test_train_config(optimizer={"layer_lr_overrides": overrides})


def test_k3_dist_muon_refuses_partially_shadowed_patterns_but_keeps_adamw_only_patterns():
    from tests.test_dist_muon_config import _k3_config_and_spec

    model, spec = _k3_config_and_spec()
    train = make_test_train_config(
        data_loading="full_preload", optimizer={"name": "DistMuon", "layer_lr_overrides": {r"^layers\.0\.": 0.5}},
    )
    groups = _layer_lr_adamw_groups(train, _adamw_shared_kwargs(train))
    with pytest.raises(ValueError, match="overlaps DistMuon parameter.*layers.0"):
        _build_optimizer_config(train, groups, model, model_spec=spec)

    adamw_train = train.model_copy(update={"optimizer": {"layer_lr_overrides": {"tok_embeddings": 0.5}}})
    groups = _layer_lr_adamw_groups(adamw_train, _adamw_shared_kwargs(adamw_train))
    result = _build_optimizer_config(adamw_train, groups, model, model_spec=spec)
    assert result.optimizers[1].pattern == "tok_embeddings"
    assert re.search(result.optimizers[1].pattern, "model.tok_embeddings.weight")
    assert result.optimizers[1].lr == adamw_train.optimizer.lr * 0.5
