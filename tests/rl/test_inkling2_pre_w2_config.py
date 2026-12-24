"""Opt-in recipe/committed-checkpoint identity for Mini trainable pre-W2."""

import json
from types import SimpleNamespace

import pytest

from examples.rl.inkling2_mini_grpo import build_config
from tests.conftest import _MUON_DEFAULTS, _OPTIMIZER_DEFAULTS
from titaninfra.config import RLConfig
from titaninfra.models.inkling2_loop.expert_weight_placement import Inkling2PreW2Experts, configure_mini_pre_w2
from titaninfra.models.inkling2_loop.flavors import model_registry
from titaninfra.rl.services.trainer import (
    _PRE_W2_KEY,
    TrainerStateError,
    _check_opt_in_on_disk,
    _check_pre_w2_initial_load,
    _check_training_determinism,
)


def _recipe():
    # The standalone pre-W2 control predates the native image R3 admission.
    base = build_config(gpus=8, ep=8, deterministic_training=True, expert_replay=False)
    payload = base.model_dump(exclude={"train": {"optimizer": {*_MUON_DEFAULTS, "muon_qk_clip_tau"}}})
    payload["model"]["freeze_expert_bias"] = True
    # The shared math base also carries Kimi-specific freeze patterns.
    # The controlled Mini visual update uses the actual Mini tower FQN.
    payload["train"]["optimizer"]["name"] = "AdamW"
    payload["train"]["freeze_params"] = ["vision_encoder"]
    return RLConfig.model_validate(payload)


def test_off_omits_field_and_preserves_serialized_recipe():
    base = _recipe()
    explicit = base.model_copy(update={_PRE_W2_KEY: False})
    assert explicit.model_dump_json() == base.model_dump_json()
    assert _PRE_W2_KEY not in base.model_dump()
    enabled = base.model_copy(update={_PRE_W2_KEY: True})
    assert enabled.model_dump(mode="json") == base.model_dump(mode="json") | {_PRE_W2_KEY: True}
    assert RLConfig.model_validate_json(enabled.model_dump_json()).inkling2_pre_w2 is True
    assert enabled.model_copy(update={_PRE_W2_KEY: False}).model_dump_json() == base.model_dump_json()
    with pytest.raises(ValueError, match=_PRE_W2_KEY):
        enabled.model_copy(update={"deterministic_training": False})


@pytest.mark.parametrize("invalid", [None, 1, "true"])
def test_strict_opt_in(invalid):
    with pytest.raises(ValueError, match=_PRE_W2_KEY):
        _recipe().model_copy(update={_PRE_W2_KEY: invalid})


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("model", "freeze_expert_bias", False),
        ("model", "freeze_router", True),
        ("model", "ep_backend", "deepep"),
        ("model", "ac_mode", "selective"),
        ("model", "compile", True),
        ("model", "moe_aux_loss_coeff", 0.01),
        ("model", "moe_top_k", 4),
        ("train", "optimizer", {**_OPTIMIZER_DEFAULTS, "name": "MuonAdamW", **_MUON_DEFAULTS}),
        ("train", "freeze_params", ["vision_tower", "vision_encoder", "projector"]),
        ("train", "freeze_params", ["layers.0"]),
        ("train", "initial_load_path", "/unbound/dcp"),
        ("train", "initial_load_model_only", False),
        ("train", "exclude_from_loading", ["optimizer"]),
        ("algorithm", "expert_replay", {"enabled": True}),
        ("generator", "image_inputs", True),
        ("environment", "max_turns", 2),
    ],
)
def test_enabled_recipe_rejects_unsupported_combinations(section, key, value):
    config = _recipe().model_copy(update={_PRE_W2_KEY: True})
    payload = config.model_dump()
    payload[section][key] = value
    with pytest.raises(ValueError):
        RLConfig.model_validate(payload)
    with pytest.raises(ValueError):
        config.model_copy(update={section: payload[section]})


def test_pre_w2_requires_standard_score_exchange_on_the_resolved_ep8_mesh():
    config = _recipe().model_copy(update={_PRE_W2_KEY: True, "model": {"dp_shard": -1}})
    assert config.model.ep_backend == "standard" and config.resources.trainer_gpus == config.model.ep == 8
    with pytest.raises(ValueError, match="inkling2_pre_w2.*AllToAllDispatchMetadata.*ep_backend='standard'"):
        config.model_copy(update={"model": {"ep_backend": "deepep"}})
    with pytest.raises(ValueError, match="inkling2_pre_w2.*EP8"):
        config.model_copy(update={"model": {"ep": 4}})


def test_configured_model_preserves_all_physical_expert_specs():
    config = _recipe()
    spec = model_registry("Mini", parallelism=config.model.to_torchtitan_parallelism_config())
    selected = configure_mini_pre_w2(spec)
    assert selected is not spec and len(selected.layers) == len(spec.layers) == 24
    for old, new in zip(spec.layers, selected.layers, strict=True):
        previous, changed = old.feed_forward.routed_experts, new.feed_forward.routed_experts
        assert type(previous) is not Inkling2PreW2Experts.Config
        assert type(changed) is Inkling2PreW2Experts.Config
        assert previous.to_dict() == changed.to_dict()


def test_checkpoint_sidecar_and_real_mirror_must_bind_the_same_mode(tmp_path):
    off = _recipe()
    on = off.model_copy(update={_PRE_W2_KEY: True})
    legacy = {"deterministic_training_seed": off.train.seed}
    active = legacy | {_PRE_W2_KEY: True}
    _check_training_determinism(off, legacy, legacy)
    _check_training_determinism(on, active, active)
    for cfg, side, mirror in (
        (off, active, active),
        (on, legacy, legacy),
        (on, legacy, active),
        (on, active, legacy),
        (on, active, legacy | {_PRE_W2_KEY: 1}),
        (off, legacy | {_PRE_W2_KEY: False}, legacy),
    ):
        with pytest.raises(TrainerStateError, match=_PRE_W2_KEY):
            _check_training_determinism(cfg, side, mirror)
    sidecar = tmp_path / "rl_state.json"
    _check_opt_in_on_disk(on, sidecar, _PRE_W2_KEY)
    (tmp_path / ".metadata").write_bytes(b"checkpoint")
    with pytest.raises(TrainerStateError, match=_PRE_W2_KEY):
        _check_opt_in_on_disk(on, sidecar, _PRE_W2_KEY)
    sidecar.write_text(json.dumps(active))
    _check_opt_in_on_disk(on, sidecar, _PRE_W2_KEY)
    with pytest.raises(TrainerStateError, match=_PRE_W2_KEY):
        _check_opt_in_on_disk(off, sidecar, _PRE_W2_KEY)


def test_hf_initialization_works_but_unbound_raw_dcp_is_not_continuation(tmp_path):
    off = _recipe()
    on = off.model_copy(update={_PRE_W2_KEY: True})
    setup = SimpleNamespace(initial_load_path=str(tmp_path), initial_load_in_hf=True)
    _check_pre_w2_initial_load(on, setup)
    setup.initial_load_in_hf = False
    with pytest.raises(TrainerStateError, match=_PRE_W2_KEY):
        _check_pre_w2_initial_load(on, setup)
    _check_pre_w2_initial_load(off, setup)
    (tmp_path / "rl_state.json").write_text(json.dumps({_PRE_W2_KEY: True}))
    with pytest.raises(TrainerStateError, match=_PRE_W2_KEY):
        _check_pre_w2_initial_load(off, setup)
    # Explicit weights-only migration is allowed to start a new ordinary policy.
    model_only = off.model_copy(update={"train": off.train.model_copy(update={"initial_load_model_only": True})})
    _check_pre_w2_initial_load(model_only, setup)
