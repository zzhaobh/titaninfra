"""Configuration and restore identity for built-in MTP text policies."""

import json

import pytest

from tests.conftest import make_test_model_config
from tests.rl.public_config_fixtures import _algorithm, _generator, _make_config, _message_environment, _train
from titaninfra.config import MTPConfig, RendererConfig, RLConfig
from titaninfra.config.task_pair import uses_bound_checkpoint, uses_task_pair_binding
from titaninfra.rl.task_pair import bind_task_pair, resolve_task_pair


def _policy(name="deepseek_v3/debugmodel", **changes):
    fields = dict(
        model=make_test_model_config(name=name),
        renderer=RendererConfig(family=name.split("/")[0]),
        generator=_generator(stop_token_ids=()),
        algorithm=_algorithm(expert_replay={"enabled": False}),
        mtp=MTPConfig(),
    )
    return _make_config(**(fields | changes))


@pytest.mark.parametrize("name,stops", [
    ("deepseek_v3/debugmodel", (1,)),
    ("deepseek_v4/debugmodel", (1,)),
    ("qwen3_5/debugmodel_moe", (248046, 248044)),
])
def test_one_turn_text_requires_exact_family_and_stops(name, stops):
    config = _policy(name)
    assert config.renderer.text_stop_token_ids == stops
    assert not config.generator.stop_token_ids
    explicit = config.model_copy(update={"generator": {"stop_token_ids": stops}})
    assert RLConfig.model_validate_json(explicit.model_dump_json()).generator.stop_token_ids == stops
    with pytest.raises(ValueError, match="renderer.family"):
        _policy(name, renderer=RendererConfig())
    with pytest.raises(ValueError, match="stop_token_ids"):
        _policy(name, generator=_generator(stop_token_ids=(163586,)))
    with pytest.raises(ValueError, match="renderer options"):
        config.renderer.model_copy(update={"system_instruction": "override"})
    with pytest.raises(ValueError, match="renderer options"):
        config.renderer.model_copy(update={"reasoning_effort": 0.1})


def test_new_renderer_never_changes_the_default_or_claims_another_family():
    assert _make_config().renderer.family == "kimi_vl"
    with pytest.raises(ValueError, match="renderer.family"):
        _make_config(renderer=RendererConfig(family="deepseek_v4"))
    with pytest.raises(ValueError, match="renderer.family"):
        _policy(renderer=RendererConfig(family="qwen3_5"))
    with pytest.raises(ValueError, match="FunctionEnvConfig"):
        _policy(environment=_message_environment(max_turns=1))
    with pytest.raises(ValueError, match="FunctionEnvConfig"):
        _policy(generator=_generator(stop_token_ids=(), image_inputs=True))


@pytest.mark.parametrize("name", ["deepseek_v3/debugmodel", "deepseek_v4/debugmodel", "qwen3_5/debugmodel_moe"])
@pytest.mark.parametrize("mtp", [None, MTPConfig()])
def test_text_renderer_rejects_one_turn_message_driver_after_serialization(name, mtp):
    config = _policy(name, mtp=mtp)
    payload = json.loads(config.model_dump_json())
    assert RLConfig.model_validate(payload).environment == config.environment
    payload["environment"] = _message_environment(max_turns=1).model_dump(mode="json")
    with pytest.raises(ValueError, match="FunctionEnvConfig"):
        RLConfig.model_validate(payload)


def test_builtin_identity_binds_scale_model_and_snapshot_without_consuming_a_stream(tmp_path):
    config = _policy()
    control = config.model_copy(update={"mtp": None})
    assert not uses_task_pair_binding(control)
    assert bind_task_pair(control, str(tmp_path / "unused")) is None
    assert uses_bound_checkpoint(config) and uses_task_pair_binding(config)
    # Only the asset binder reads these tiny byte fixtures, never a model loader.
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "config.json").write_text("{}")
    weights = root / "model.safetensors"
    weights.write_bytes(b"contents")
    binding = bind_task_pair(config, str(root), tmp_path)
    assert binding.verify() == binding.digest
    record = json.loads((tmp_path / "task_pair.json").read_text())
    assert record["content"]["mtp"] == {"mtp_scale": 0.3}
    assert record["content"]["runtime_identity"]["model"]["name"] == config.model.name
    assert str(root) not in json.dumps(record)
    for changed in (
        config.model_copy(update={"mtp": {"mtp_scale": 0.2}}),
        _policy("deepseek_v3/671B"),
        config.model_copy(update={"environment": {"dataset_kwargs": {"seed": 7}}}),
        control,
    ):
        assert resolve_task_pair(config) != resolve_task_pair(changed)
        with pytest.raises(ValueError, match="task pair digest mismatch"):
            binding.verify(changed)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="task pair digest mismatch"):
        binding.verify()


@pytest.mark.parametrize("mtp", [None, MTPConfig()])
def test_qwen35_text_freeze_is_resolved_before_planning_and_restore(mtp):
    from titaninfra.planning.plan import _validated_recipe
    from titaninfra.rl.task_pair import _runtime_identity

    original = _train()
    config = _policy("qwen3_5/debugmodel", train=original, mtp=mtp)
    explicit = _policy("qwen3_5/debugmodel", train=_train(freeze_params=["vision_encoder"]), mtp=mtp)
    assert original.freeze_params is None and "freeze_params" not in original.model_fields_set
    assert config.train.freeze_params == ["vision_encoder"]
    assert config.model_dump() == explicit.model_dump()
    assert RLConfig.model_validate_json(config.model_dump_json()).train.freeze_params == ["vision_encoder"]
    _, planned, _, fingerprint = _validated_recipe(None, None, config)
    assert planned.freeze_params == ["vision_encoder"]
    assert fingerprint == _validated_recipe(None, None, explicit)[3]
    assert _runtime_identity(config, ())["optimization"]["freeze_params"] == ["vision_encoder"]
    config.train.freeze_params.clear()
    with pytest.raises(ValueError, match="freeze_params"):
        _validated_recipe(None, None, config)


@pytest.mark.parametrize("rules", [None, [], ["vision_tower", "projector"], ["vision_encoder", "layers"]])
def test_qwen35_refuses_an_explicit_conflicting_freeze(rules):
    with pytest.raises(ValueError, match="freeze_params"):
        _policy("qwen3_5/debugmodel_moe", train=_train(freeze_params=rules))


@pytest.mark.parametrize("name", ["deepseek_v3/debugmodel", "deepseek_v4/debugmodel"])
def test_deepseek_text_never_inherits_a_vision_freeze(name):
    assert _policy(name).train.freeze_params is None
    with pytest.raises(ValueError, match="freeze_params"):
        _policy(name, train=_train(freeze_params=["vision_tower", "projector"]))
