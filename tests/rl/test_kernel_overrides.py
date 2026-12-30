"""An ordinary training override needs a verified serving pair before it can enter RL."""

import asyncio
from unittest.mock import Mock

import pytest

from tests.conftest import make_test_model_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import FusedSwiGLU, KernelConfig, RLConfig
from titaninfra.rl.runtime.monarch import MonarchRuntime, _default_generator_server_spec
from titaninfra.rl.services.trainer import RLTrainerService, _default_engine_factory
from titaninfra.rl.trainer import RLTrainer


def _dense():
    return _make_config(model=make_test_model_config(name="qwen3/8B"))


def test_empty_overrides_preserve_manifest_and_server_command(tmp_path):
    config = _dense()
    empty = config.model_copy(update={"model": {"kernels": KernelConfig(overrides=())}})
    assert empty.model_dump(mode="json") == config.model_dump(mode="json")
    expected = _default_generator_server_spec(config, str(tmp_path))
    assert _default_generator_server_spec(empty, str(tmp_path)) == expected
    restored = RLConfig.from_manifest(empty.model_dump(mode="json"))
    assert _default_generator_server_spec(restored, str(tmp_path)) == expected


def test_edited_recipe_rejected_before_allocation_and_on_manifest_restore(monkeypatch, tmp_path):
    config = _dense()
    driver = RLTrainer(config, runtime_factory=Mock())
    monkeypatch.setattr(RLTrainer, "_bind_allocation", lambda *_: pytest.fail("allocated before validation"))
    config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    with pytest.raises(ValueError, match=r"model\.kernels"):
        driver.run()
    with pytest.raises(ValueError, match=r"model\.kernels"):
        MonarchRuntime(config, str(tmp_path))
    with pytest.raises(ValueError, match=r"model\.kernels"):
        RLConfig.from_manifest(config.model_dump(mode="json"))


@pytest.mark.parametrize("restore", [False, True])
def test_trainer_rechecks_edits_before_custom_factory_or_checkpoint_read(tmp_path, restore):
    config = _dense()
    factory = Mock()
    service = RLTrainerService(
        config, str(tmp_path), engine_factory=None if restore else factory, checkpoint_step=1 if restore else None
    )
    config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    with pytest.raises(ValueError, match=r"model\.kernels"):
        asyncio.run(service.initialize())
    factory.assert_not_called()


@pytest.mark.parametrize("model", ["qwen3/8B", "inkling2_loop/Mini"])
def test_direct_engine_and_vllm_spec_reject_unpaired_override(tmp_path, model):
    config = (
        _dense()
        if model == "qwen3/8B"
        else _make_config(model=make_test_model_config(name=model), renderer={"family": "inkling2_loop"})
    )
    # Simulate an unvalidated worker payload, including Mini's incompatible softcapped activation.
    object.__setattr__(config.model, "kernels", KernelConfig(overrides=(FusedSwiGLU(),)))
    with pytest.raises(ValueError, match=r"model\.kernels"):
        _default_engine_factory(config, str(tmp_path))
    with pytest.raises(ValueError, match=r"model\.kernels"):
        _default_generator_server_spec(config, str(tmp_path))


def test_legacy_list_mutation_cannot_bypass_the_worker_guards(tmp_path):
    config = _dense()
    config.model.kernel_impls.append("moonvit_rope")
    with pytest.raises(ValueError, match="kernel_impls"):
        _default_engine_factory(config, str(tmp_path))
    with pytest.raises(ValueError, match="kernel_impls"):
        _default_generator_server_spec(config, str(tmp_path))


@pytest.mark.parametrize("field", ["kernels", "kernel_impls", "torchtitan_overrides"])
def test_direct_replica_config_rechecks_nested_edits(field):
    config = _dense()
    if field == "kernels":
        config.model.kernels = KernelConfig(overrides=(FusedSwiGLU(),))
    elif field == "kernel_impls":
        config.model.kernel_impls.append("moonvit_rope")
    else:
        config.train.torchtitan_overrides.append("torchtitan_recipes.overrides.fused_swiglu.fused_swiglu")
    with pytest.raises(ValueError, match=field):
        config.generator_for_replica()


@pytest.mark.parametrize("factory", [_default_engine_factory, _default_generator_server_spec])
def test_direct_worker_rejects_legacy_trainer_override_before_binding(tmp_path, factory):
    config = _make_config()
    config.train.torchtitan_overrides.append("torchtitan_recipes.overrides.fused_swiglu.fused_swiglu")
    with pytest.raises(ValueError, match="train.torchtitan_overrides"):
        factory(config, str(tmp_path))


@pytest.mark.parametrize("custom", [False, True])
def test_trainer_rechecks_legacy_override_before_mesh_or_factory(tmp_path, monkeypatch, custom):
    from titaninfra.rl.services import trainer

    config = _make_config()
    factory = Mock()
    service = RLTrainerService(config, str(tmp_path), engine_factory=factory if custom else None)
    config.train.torchtitan_overrides.append("torchtitan_recipes.overrides.fused_swiglu.fused_swiglu")
    monkeypatch.setattr(trainer, "validate_pipeline_batch", lambda *a, **kw: pytest.fail("mesh checked first"))
    with pytest.raises(ValueError, match="train.torchtitan_overrides"):
        asyncio.run(service.initialize())
    factory.assert_not_called()


@pytest.mark.parametrize("field", ["model", "train"])
def test_replica_rejects_unvalidated_manifest_sections(field):
    config = _dense()
    payload = getattr(config, field).model_dump(mode="json")
    if field == "model":
        payload["kernels"] = {"overrides": [{"name": "fused_swiglu"}]}
    else:
        payload["torchtitan_overrides"] = ["torchtitan_recipes.overrides.fused_swiglu.fused_swiglu"]
    malformed = RLConfig.model_construct(**{**vars(config), field: payload})
    with pytest.raises(ValueError, match="validated"):
        malformed.generator_for_replica()
