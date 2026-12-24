"""Physical LR and router ownership must match the actual model graph."""

import re

import pytest
import torch
from pydantic import ValidationError

from examples.inkling2_loop import build_config as train_recipe
from examples.rl.inkling2_mini_grpo import build_config as rl_recipe
from titaninfra.config import inkling2_loop_settings
from titaninfra.engine.pretrain import _apply_moe_config
from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS, model_registry
from titaninfra.models.inkling2_loop.training import layer_lr_overrides


def _scale(rules, name):
    hits = [value for pattern, value in rules.items() if re.search(pattern, name)]
    assert len(hits) <= 1, (hits, name)
    return hits[0] if hits else 1.0


@pytest.mark.parametrize("flavor", ["Mini", "debugmodel"])
def test_shared_layers_and_router_have_disjoint_rules_on_real_params(flavor):
    with torch.device("meta"):
        model = model_registry(flavor).build()
    shape = MODEL_FLAVORS[flavor]
    loop = shape.loop
    settings = inkling2_loop_settings(flavor, router_lr_multiplier=0.3)
    assert settings.num_experts == shape.num_experts
    rules = layer_lr_overrides(flavor, router_lr_multiplier=0.3)
    assert rules == settings.layer_lr_overrides
    routers = set()
    weights = set()
    for name, _ in model.named_parameters():
        match = re.match(r"^layers\.(\d+)\.", name)
        i = int(match[1]) if match else -1
        gate = name.endswith(".feed_forward.router.gate.weight")
        expected = 0.5 if loop.start <= i < loop.end else 1.0
        if gate:
            routers.add(i)
            expected *= 0.3
        elif i != -1:
            weights.add(i)
        assert _scale(rules, name) == expected, name
    assert weights == routers == set(range(shape.num_layers))
    for prefix in ("vision_encoder.", "decoder.", "mtp.", "draft.", "model."):
        assert _scale(rules, prefix + f"layers.{loop.start}.feed_forward.router.gate.weight") == 1


@pytest.mark.parametrize("freeze_bias", [False, True])
def test_router_freeze_is_physical_and_independent_of_selection_bias(freeze_bias):
    source = model_registry("debugmodel")
    spec = _apply_moe_config(source, None, None, freeze_expert_bias=freeze_bias, freeze_router=True)
    assert source.layers[0].feed_forward.router.gate.freeze_router is False
    assert spec.layers[0].feed_forward.freeze_expert_bias is freeze_bias
    model = spec.build()
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    assert frozen == {f"layers.{i}.feed_forward.router.gate.weight" for i in range(8)}
    assert any("message_gates" in k and p.requires_grad for k, p in model.named_parameters())
    gate = model.layers["2"].feed_forward.router.gate
    gate.weight.detach().fill_(0.125)
    x = torch.ones((2, gate.weight.shape[1]), requires_grad=True)
    gate(x).sum().backward()
    assert gate.weight.grad is None and x.grad.abs().sum().item() > 0


def test_frozen_router_omits_its_override():
    with pytest.warns(UserWarning, match="takes precedence"):
        rules = layer_lr_overrides("Mini", freeze_router=True, router_lr_multiplier=0.3)
    assert _scale(rules, "layers.6.feed_forward.router.gate.weight") == 1.0
    assert _scale(rules, "layers.6.message_gates.q.message_gate_proj.weight") == 0.5


@pytest.mark.parametrize("mode", ["scratch", "pretrain", "sft", "vision-sft"])
def test_mini_train_and_rl_default_to_the_same_physical_loop(mode):
    model, train, _ = train_recipe(mode, hf_path="mini", data="local", output="out")
    cfg = rl_recipe(saturated=True)
    assert model.freeze_router is False
    assert "freeze_router" not in model.model_dump()
    assert train.optimizer.layer_lr_overrides == cfg.train.optimizer.layer_lr_overrides == layer_lr_overrides("Mini")
    for layer, scale in ((5, 1.0), (6, 0.5), (17, 0.5), (18, 1.0)):
        assert _scale(train.optimizer.layer_lr_overrides, f"layers.{layer}.feed_forward.router.gate.weight") == scale
    assert rl_recipe(loop_lr_multiplier=None).train.optimizer.layer_lr_overrides is None
    assert (
        train_recipe(mode, hf_path="mini", data="local", output="out", loop_lr_multiplier=None)[
            1
        ].optimizer.layer_lr_overrides
        is None
    )


@pytest.mark.parametrize("value", [0, -0.1, True, float("inf"), float("nan"), "0.5"])
def test_reject_nonpositive_or_untyped_lr_scales(value):
    with pytest.raises(ValidationError):
        layer_lr_overrides("Mini", loop_lr_multiplier=value)
    with pytest.raises(ValidationError):
        layer_lr_overrides("Mini", router_lr_multiplier=value)
