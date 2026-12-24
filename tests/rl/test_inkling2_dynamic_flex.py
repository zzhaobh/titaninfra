"""Mini RL dynamic Flex is opt-in and changes the checkpoint identity."""

import json
from unittest.mock import Mock

import pytest
import torch

from examples.rl.inkling2_mini_grpo import build_config, build_mtp_config
from titaninfra.config import Inkling2MTPConfig
from titaninfra.models.inkling2_loop import attention
from titaninfra.rl.services.trainer import TrainerStateError, _check_flex_dynamic_on_disk, _check_training_determinism

_KEY = "deterministic_flex_dynamic"


def test_dynamic_flex_recipe_omits_false_and_round_trips_true():
    base = build_config(deterministic_training=True)
    explicit_off = build_config(deterministic_training=True, deterministic_flex_dynamic=False)
    assert base.model_dump_json() == explicit_off.model_dump_json()
    assert _KEY not in base.model_dump(mode="json")

    on = build_config(deterministic_training=True, deterministic_flex_dynamic=True)
    assert on.model_dump(mode="json") == base.model_dump(mode="json") | {_KEY: True}
    assert type(on).model_validate_json(on.model_dump_json()).deterministic_flex_dynamic is True
    assert on.model_copy(update={_KEY: False}).model_dump_json() == base.model_dump_json()


def test_dynamic_flex_mtp_recipe_passes_through_the_same_guard(tmp_path):
    config = build_mtp_config(
        mtp=Inkling2MTPConfig(raw_model_path=str(tmp_path)),
        deterministic_training=True,
        deterministic_flex_dynamic=True,
    )
    assert config.model_dump(mode="json")[_KEY] is True


@pytest.mark.parametrize("bad", [1, "true", None])
def test_dynamic_flex_is_a_strict_bool(bad):
    with pytest.raises(ValueError, match=_KEY):
        build_config(deterministic_training=True, deterministic_flex_dynamic=bad)


def test_dynamic_flex_requires_deterministic_mini_grpo_and_flex():
    with pytest.raises(ValueError, match=_KEY):
        build_config(deterministic_flex_dynamic=True)

    config = build_config(deterministic_training=True, deterministic_flex_dynamic=True)
    with pytest.raises(ValueError, match=_KEY):
        config.model_copy(update={"deterministic_training": False})
    payload = config.model_dump(mode="json")
    payload["model"]["attn_backend"] = "varlen"
    with pytest.raises(ValueError, match=_KEY):
        type(config).model_validate(payload)


def test_dynamic_flex_changes_only_dynamo_shape_policy(monkeypatch):
    options = {
        "max_autotune": False,
        "coordinate_descent_tuning": False,
        "triton.enable_fp_fusion": False,
        "triton.cudagraphs": False,
    }
    compile_flex = Mock(side_effect=lambda fn, **_: fn)
    monkeypatch.setattr(attention.FlexInnerAttention, "inductor_configs", options)
    monkeypatch.setattr(attention, "_compiled_projected_flex_attention", None)
    monkeypatch.setattr(attention, "compile", compile_flex)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)

    native = {"fullgraph": True, "options": options, "recompile_limit": 16}
    assert attention.bind_deterministic_flex() == options
    compile_flex.assert_called_once_with(attention._projected_flex_attention, **native)
    compile_flex.reset_mock()
    assert attention.bind_deterministic_flex(dynamic=True) == options
    compile_flex.assert_called_once_with(attention._projected_flex_attention, dynamic=True, **native)
    assert attention.FlexInnerAttention.inductor_configs is options


def test_deterministic_flex_pins_omitted_fusion_only_on_the_mini_callable(monkeypatch):
    upstream = {"max_autotune": False, "coordinate_descent_tuning": False, "triton.cudagraphs": False}
    compile_flex = Mock(side_effect=lambda fn, **_: fn)
    monkeypatch.setattr(attention.FlexInnerAttention, "inductor_configs", upstream)
    monkeypatch.setattr(attention, "_compiled_projected_flex_attention", None)
    monkeypatch.setattr(attention, "compile", compile_flex)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)

    expected = upstream | {"triton.enable_fp_fusion": False}
    assert attention.bind_deterministic_flex() == expected
    assert compile_flex.call_args.kwargs["options"] == expected
    assert "triton.enable_fp_fusion" not in upstream
    for name in ("max_autotune", "coordinate_descent_tuning"):
        monkeypatch.setattr(attention.FlexInnerAttention, "inductor_configs", upstream | {name: True})
        with pytest.raises(ValueError, match=name):
            attention.bind_deterministic_flex()
    compile_flex.assert_called_once()


def test_dynamic_flex_checkpoint_rejects_mode_change_and_missing_or_forged_mirror(tmp_path):
    off = build_config(deterministic_training=True)
    on = build_config(deterministic_training=True, deterministic_flex_dynamic=True)
    legacy = {"deterministic_training_seed": 0}
    active = legacy | {_KEY: True}
    _check_training_determinism(off, legacy, legacy)
    _check_training_determinism(on, active, active)
    for config, sidecar, mirror in (
        (off, active, active),
        (on, legacy, legacy),
        (on, active, legacy),
        (on, legacy, active),
        (on, active, legacy | {_KEY: 1}),
        (off, legacy | {_KEY: False}, legacy),
    ):
        with pytest.raises(TrainerStateError, match=_KEY):
            _check_training_determinism(config, sidecar, mirror)

    disk = tmp_path / "rl_state.json"
    disk.write_text(json.dumps(legacy))
    with pytest.raises(TrainerStateError, match=_KEY):
        _check_flex_dynamic_on_disk(on, disk)
    disk.write_text(json.dumps(active))
    with pytest.raises(TrainerStateError, match=_KEY):
        _check_flex_dynamic_on_disk(off, disk)
