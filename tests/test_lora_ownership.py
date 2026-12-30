"""Real config-less norm, patch projection and raw subtree ownership on a tiny new module."""

from copy import deepcopy
from dataclasses import dataclass, replace

import pytest
import torch
from torch import nn
from torchtitan.components.checkpointer import ParamCheckpointType
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import Linear

from titaninfra.config import LoRAConfig
from titaninfra.lora import apply_lora_transform, audit_lora_parameters, build_lora_transform, inspect_lora
from titaninfra.models.gemma4._components import Gemma4RMSNorm
from titaninfra.models.kimi_vl.vision_encoder import PatchEmbed


class _Tower(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        projection: Linear.Config
        head: Linear.Config
        tie: bool = False

    def __init__(self, config, *, lock_norm=False):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(4))
        self.projection = config.projection.build()
        self.head = config.head.build()
        self.q_norm = Gemma4RMSNorm(4)
        if lock_norm:
            self.q_norm.requires_grad_(False)
        self.vision_tower = nn.Module()
        self.vision_tower.patch_embed = PatchEmbed(4, patch_size=2, pos_emb_hw=2)
        self.vision_tower.register_parameter("offset", nn.Parameter(torch.zeros(4)))
        self.native = nn.Sequential(nn.Linear(4, 4), nn.Identity())
        if config.tie:
            self.alias = nn.Module()
            self.alias.register_parameter("scale", self.q_norm.weight)

    def forward(self, patches):
        pixels = self.vision_tower.patch_embed(patches, torch.tensor([[2, 2]]))
        tokens = self.q_norm(pixels + self.vision_tower.offset) * self.scale
        return self.head(self.projection(tokens))


def _spec(*, tie=False):
    projection = Linear.Config(in_features=4, out_features=4, bias=False, inplace_wgrad_accum=False)
    return _Tower.Config(projection=projection, head=replace(projection), tie=tie)


def _trainable(model):
    return {name for name, param in model.named_parameters(remove_duplicate=False) if param.requires_grad}


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_bare_components_are_frozen_on_every_build_without_touching_the_original(device):
    spec = _spec(tie=True)
    request = LoRAConfig(rank=2)
    report = inspect_lora(spec, request)
    assert report["resolved_paths"] == ["head", "projection"]
    assert report["trainable_parameters"] == 32
    assert report["aliases"] == {"q_norm.weight": ["alias.scale"]}
    assert report["skipped"]["native.0"] == "no native adapter for this operator"
    owned = apply_lora_transform(spec, request)
    assert isinstance(owned, type(spec)) and owned._owner is spec._owner
    with torch.device(device):
        for cfg in (owned, replace(owned), deepcopy(owned)):
            model = cfg.build()
            assert model.alias.scale is model.q_norm.weight
            assert not model.q_norm.weight.requires_grad
            assert not model.vision_tower.patch_embed.proj.weight.requires_grad
            assert not model.vision_tower.patch_embed.pos_emb.weight.requires_grad
            assert not model.vision_tower.offset.requires_grad and not model.scale.requires_grad
            assert _trainable(model) == {
                "projection.lora_a.weight",
                "projection.lora_b.weight",
                "head.lora_a.weight",
                "head.lora_b.weight",
            }
            actual = audit_lora_parameters(model, request)
            assert actual["trainable_paths"] == report["trainable_paths"]
            assert actual["aliases"] == report["aliases"]
        assert all(p.requires_grad for p in spec.build().parameters())


def test_configured_and_actual_extra_roots_use_one_checkpoint_and_optimizer_policy():
    request = LoRAConfig(
        rank=2, target_modules=["projection"], trainable_modules=["head", "q_norm", "vision_tower.patch_embed.proj"]
    )
    mapper = build_lora_transform(request)
    spec = _spec()
    report = inspect_lora(spec, request)
    owned = apply_lora_transform(spec, request)
    model = owned.build()
    expected = {
        "projection.lora_a.weight",
        "projection.lora_b.weight",
        "head.weight",
        "q_norm.weight",
        "vision_tower.patch_embed.proj.weight",
        "vision_tower.patch_embed.proj.bias",
    }
    assert set(report["trainable_paths"]) == _trainable(model) == expected
    assert report["trainable_modules"] == request.trainable_modules
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad == (mapper.param_checkpoint_type(name) is not ParamCheckpointType.BASE)
    with torch.no_grad():
        model.projection.weight.copy_(torch.eye(4))
        model.projection.lora_a.weight.fill_(0.125)
        model.projection.lora_b.weight.zero_()
        model.head.weight.copy_(torch.eye(4))
        model.vision_tower.patch_embed.proj.weight.fill_(0.125)
        model.vision_tower.patch_embed.proj.bias.zero_()
        model.vision_tower.patch_embed.pos_emb.weight.zero_()
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.005, foreach=False)
    model(torch.ones(4, 3, 2, 2)).square().mean().backward()
    optim.step()
    assert not torch.equal(before["projection.lora_b.weight"], model.projection.lora_b.weight)
    for name, param in model.named_parameters():
        assert (param in optim.state) == (param.grad is not None) == (name in expected)
        if name not in expected:
            assert torch.equal(param, before[name])
    assert not audit_lora_parameters(model, request, optimizers=optim)["unresolved"]
    # Later mutations to caller-owned lists cannot change a prepared build.
    request.trainable_modules.clear()
    assert _trainable(owned.build()) == expected


def test_alias_roles_must_agree_before_freezing_and_are_counted_once():
    spec = _spec(tie=True)
    partial = LoRAConfig(rank=2, target_modules=["projection"], trainable_modules=["alias"])
    with pytest.raises(ValueError, match=r"shared parameter.*q_norm.weight.*alias.scale"):
        inspect_lora(spec, partial)
    both = partial.model_copy(update={"trainable_modules": ["q_norm", "alias"]})
    report = inspect_lora(spec, both)
    assert report["trainable_parameters"] == 16 + 4
    assert {"q_norm.weight", "alias.scale"} <= set(report["trainable_paths"])
    assert report["aliases"] == {"q_norm.weight": ["alias.scale"]}
    with pytest.raises(ValueError, match="freeze_params"):
        inspect_lora(spec, both, freeze_params=[r"^alias\.scale$"])


def test_trainable_norm_and_factors_receive_gradients_through_the_frozen_head():
    request = LoRAConfig(rank=2, alpha=4, target_modules=["projection"], trainable_modules=["q_norm", "alias"])
    model = apply_lora_transform(_spec(tie=True), request).build()
    projection = model.projection
    patches = torch.ones(4, 3, 2, 2)
    with torch.no_grad():
        model.vision_tower.patch_embed.proj.weight.fill_(0.125)
        model.vision_tower.patch_embed.proj.bias.zero_()
        model.vision_tower.patch_embed.pos_emb.weight.zero_()
        projection.weight.copy_(torch.eye(4))
        projection.lora_a.weight.fill_(0.125)
        projection.lora_b.weight.fill_(0.25)
        model.head.weight.copy_(torch.diag(torch.arange(1.0, 5.0)))
        # Each patch has 12 unit pixels. Backpropagating a sum through
        # the merged matrix must include both the base and adapter paths.
        normalized = 1.5 * (1.5**2 + model.q_norm.eps) ** -0.5
        merged = projection.weight + request.alpha / request.rank * (projection.lora_b.weight @ projection.lora_a.weight)
        expected = len(patches) * normalized * (model.head.weight @ merged).sum(dim=0)

    active = {model.q_norm.weight, projection.lora_a.weight, projection.lora_b.weight}
    before = {p: p.detach().clone() for p in model.parameters()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01, weight_decay=0, foreach=False)
    audit_lora_parameters(model, request, optimizers=opt)
    model(patches).sum().backward()
    torch.testing.assert_close(model.alias.scale.grad, expected)
    opt.step()
    assert model.alias.scale is model.q_norm.weight
    assert set(opt.state) == active
    for p, value in before.items():
        if p in active:
            assert p.grad.abs().sum() > 0 and int(opt.state[p]["step"]) == 1
            assert not torch.equal(p, value)
        else:
            assert not p.requires_grad and p.grad is None and torch.equal(p, value)


@pytest.mark.parametrize("input_grad", [False, True])
def test_stacked_projection_skips_base_wgrad_and_keeps_required_factor_paths(input_grad):
    from tests.test_frozen_parameter_resources import _BackwardProducts, _saved_during

    spec = _spec()
    config = replace(spec, projection=replace(spec.projection, num_linears=3))
    request = LoRAConfig(rank=2, alpha=2.0, target_modules=["projection"])
    projection = apply_lora_transform(config, request).build().projection
    w, a, b = projection.weight, projection.lora_a.weight, projection.lora_b.weight
    with torch.no_grad():
        w.fill_(0.25)
        a.fill_(0.125)
        b.copy_(torch.arange(24.0).reshape_as(b) / 32)
    x = torch.arange(20.0).view(5, 4).requires_grad_(input_grad)
    y, saved = _saved_during(projection, x)
    assert y.shape == (5, 3, 4)
    assert x.data_ptr() in saved  # The shared A still needs its input for dA.
    assert (w.data_ptr() in saved) == input_grad
    upstream = torch.arange(60.0).view_as(y) / 16
    with _BackwardProducts() as trace:
        y.backward(upstream)
    # Distinct products for the frozen [12, 4] projection, A and stacked B.
    assert not w.requires_grad and w.grad is None and trace.products[(4, 12)] == 0
    assert trace.products[(2, 4)] == trace.products[(2, 12)] == 1
    with torch.no_grad():
        g = upstream.flatten(1)
        torch.testing.assert_close(a.grad, (g @ b.flatten(0, 1)).T @ x)
        torch.testing.assert_close(b.grad, (g.T @ (x @ a.T)).view_as(b))
        if input_grad:
            torch.testing.assert_close(x.grad, g @ (w + b @ a).flatten(0, 1))
        else:
            assert x.grad is None and trace.products[(4, 5)] == 0


@pytest.mark.parametrize("path", ["vision_tower.unknown", "q_norm.weight", "native.1"])
def test_an_extra_root_must_be_an_actual_module_with_parameters(path):
    request = LoRAConfig(rank=2, target_modules=["projection"], trainable_modules=[path])
    with pytest.raises(ValueError, match=path):
        apply_lora_transform(_spec(), request)


def test_component_freezes_and_late_mutations_are_never_overridden_by_audit():
    request = LoRAConfig(rank=2, target_modules=["projection"], trainable_modules=["q_norm"])
    spec = apply_lora_transform(_spec(), request)
    with pytest.raises(ValueError, match="q_norm.weight.*frozen"):
        spec.build(lock_norm=True)
    model = spec.build()
    model.vision_tower.offset.requires_grad_(True)
    with pytest.raises(ValueError, match="requires_grad.*vision_tower.offset"):
        audit_lora_parameters(model, request)
    assert model.vision_tower.offset.requires_grad
    with pytest.raises(ValueError, match="native.0"):
        apply_lora_transform(_spec(), LoRAConfig(rank=2, target_modules=["native.0"]))
