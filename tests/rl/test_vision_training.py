"""RL accepts declarative vision freezes and keeps weight updates gated."""

from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from tests.rl.test_trainer_service import _config, _train
from titaninfra.config import VisionTrainingConfig
from titaninfra.models.vision_training import VisionParameterLayout
from titaninfra.rl.services.trainer import (
    RLTrainerService,
    TrainerStateError,
    _apply_rl_vision_freeze,
    _assert_rl_vision_freeze,
)
from titaninfra.rl.task_pair import _runtime_identity

_OPTIONS = VisionTrainingConfig(connector={"freeze": True})


@pytest.mark.parametrize(
    "rule",
    [{"freeze": False}, {"freeze": False, "lr_multiplier": 0.5}, {"lr_multiplier": 0.5}],
)
def test_rl_recipe_rejects_vision_unfreezing_and_lr(rule):
    train = _train(freeze_params=None).model_copy(update={"vision_training": VisionTrainingConfig(connector=rule)})
    with pytest.raises(ValidationError, match="only explicit freezes"):
        _config(train=train)


def test_full_training_task_pair_preserves_the_historical_adapter_identity():
    base = _config(train=_train(freeze_params=None))
    original = base.model.model_dump(mode="json", exclude={"lora"})
    original.update(
        lora_rank=None, lora_alpha=16.0, lora_target_modules=None,
        lora_trainable_modules=[], lora_expert_adapter_layout="per_expert",
    )
    assert _runtime_identity(base, ())["model"] == original
    assert "lora_rank" not in base.model.model_dump()


def test_rl_task_pair_binds_explicit_vision_recipe_and_preserves_legacy_identity():
    from titaninfra.rl.services.trainer import _check_training_determinism, _optimizer_bindings

    base = _config(train=_train(freeze_params=None))
    configuration = base.model_copy(update={"train": base.train.model_copy(update={"vision_training": _OPTIONS})})
    assert "vision_training" not in _runtime_identity(base, ())["optimization"]
    assert _runtime_identity(configuration, ())["optimization"]["vision_training"] == _OPTIONS.model_dump(mode="json")
    receipt = _optimizer_bindings(configuration)
    _check_training_determinism(configuration, receipt, receipt)
    assert receipt == {"vision_training": _OPTIONS.model_dump(mode="json")}
    with pytest.raises(TrainerStateError, match="vision_training"):
        _check_training_determinism(configuration, receipt, {})
    with pytest.raises(TrainerStateError, match="vision_training"):
        _check_training_determinism(base, receipt, receipt)


def _model_part(family):
    part = torch.nn.Module()
    part.language = torch.nn.Linear(2, 2, bias=False)
    if family == "inkling":
        part.vision_encoder = torch.nn.Module()
        part.vision_encoder.patch_embed = torch.nn.Linear(2, 2, bias=False)
        part.vision_encoder.merger = torch.nn.Linear(2, 2, bias=False)
        part.vision_parameter_layout = VisionParameterLayout("vision_encoder", "vision_encoder.merger")
    else:
        part.vision_tower = torch.nn.Linear(2, 2, bias=False)
        part.projector = torch.nn.Linear(2, 2, bias=False)
        part.vision_parameter_layout = VisionParameterLayout("vision_tower", "projector")
    return part


@pytest.mark.parametrize("family", ["inkling", "kimi"])
def test_freezes_declared_groups_before_optim_and_excludes_clipping(family):
    model = _model_part(family)
    _apply_rl_vision_freeze([model], _OPTIONS, ())
    parameters = list(model.parameters())
    with torch.no_grad():
        for p in parameters:
            p.copy_(torch.eye(2))
    active = [p for p in parameters if p.requires_grad]
    assert len(active) == 1 and active[0] is model.language.weight
    opt = torch.optim.AdamW(active, weight_decay=0.0, foreach=False)
    engine = SimpleNamespace(model_parts=[model], optim=SimpleNamespace(optimizers=[opt], parameters=parameters))
    _assert_rl_vision_freeze(engine, _OPTIONS, (), exclude_from_clip=True)
    assert len(engine.optim.parameters) == 1 and engine.optim.parameters[0] is active[0]
    tower = model.vision_encoder.patch_embed if family == "inkling" else model.vision_tower
    connector = model.get_submodule(model.vision_parameter_layout.connector)
    inputs = torch.tensor([[1.0, 2.0]], requires_grad=True)
    model.language(connector(tower(inputs))).sum().backward()
    torch.testing.assert_close(inputs.grad, torch.ones_like(inputs))
    torch.testing.assert_close(model.language.weight.grad, inputs.detach().expand(2, 2))
    torch.nn.utils.clip_grad_norm_(engine.optim.parameters, 1.0, error_if_nonfinite=True)
    opt.step()
    assert set(opt.state) == {model.language.weight} and int(opt.state[model.language.weight]["step"]) == 1
    assert not torch.equal(model.language.weight, torch.eye(2))
    for p in (tower.weight, connector.weight):
        assert p.grad is None and not p.requires_grad and torch.equal(p, torch.eye(2))
    _assert_rl_vision_freeze(engine, _OPTIONS, ())
    frozen = next(p for p in parameters if not p.requires_grad)
    opt.state[frozen] = {"step": torch.tensor(0)}
    with pytest.raises(TrainerStateError, match="optimizer ownership"):
        _assert_rl_vision_freeze(engine, _OPTIONS, ())


@pytest.mark.parametrize("backbone,connector", [(False, False), (False, True), (True, False)])
def test_live_rl_cannot_enable_an_unpublished_vision_group(backbone, connector):
    model = _model_part("inkling")
    options = VisionTrainingConfig(backbone={"freeze": backbone}, connector={"freeze": connector})
    with pytest.raises(TrainerStateError, match="verified weight publication"):
        _apply_rl_vision_freeze([model], options, ())
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_vision_freeze_cannot_reach_language_through_an_alias():
    model = _model_part("inkling")
    model.language.weight = model.vision_encoder.merger.weight
    with pytest.raises(TrainerStateError, match="aliases.*across optimizer groups"):
        _apply_rl_vision_freeze([model], _OPTIONS, ())
    assert all(parameter.requires_grad for parameter in model.parameters())


@pytest.mark.parametrize(
    "pattern", ["vision_encoder", "merger", r"vision_encoder\.patch_embed\.weight", "patch_embed|merger", "(?i)MERGER"]
)
def test_existing_freeze_regex_cannot_overlap_exact_vision_group(pattern):
    model = _model_part("inkling")
    with pytest.raises(TrainerStateError, match="freeze_params overlaps"):
        _apply_rl_vision_freeze([model], _OPTIONS, (pattern,))
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_unmatched_language_rule_leaves_vision_flags_untouched():
    model = _model_part("inkling")
    with pytest.raises(TrainerStateError, match="langauge"):
        _apply_rl_vision_freeze([model], _OPTIONS, ("language", "langauge"))
    assert all(parameter.requires_grad for parameter in model.parameters())


@pytest.mark.asyncio
async def test_custom_factory_cannot_bypass_unfreeze_or_defer_model_build():
    base = _config(train=_train(freeze_params=None))
    # Bypass RLConfig validation only for the config under test. Keep
    # the actual service constructor and its checkpoint defaults.
    calls = []
    service = RLTrainerService(base, "/tmp/model", engine_factory=lambda *_: calls.append("called") or SimpleNamespace())
    service._config = SimpleNamespace(**dict(base))
    service._config.train = base.train.model_copy(
        update={"vision_training": VisionTrainingConfig(backbone={"freeze": False})}
    )
    with pytest.raises(ValueError, match="only explicit freezes"):
        await service.initialize()
    assert not calls
    service._config.train = base.train.model_copy(update={"vision_training": _OPTIONS})
    with pytest.raises(TrainerStateError, match="requires model_parts before optimizer initialization"):
        await service.initialize()
    assert calls == ["called"]
