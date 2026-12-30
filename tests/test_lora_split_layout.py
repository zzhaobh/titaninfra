"""Exercise TorchTitan split projections in isolation, including the direct child call path."""

from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.distributed.tensor import Replicate, Shard
from torchtitan.components.checkpointer import ParamCheckpointType
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.base.module import Module
from torchtitan.models.base.sharding import resolve_placements
from torchtitan.models.common.decoder_sharding import replicated_input_colwise_sharding_config
from torchtitan.models.common.linear import Linear

from titaninfra.config import LoRAConfig
from titaninfra.lora import apply_lora_transform, audit_lora_parameters, build_lora_transform, inspect_lora
from titaninfra.lora_export import merge_lora_state_dict
from titaninfra.models.qwen3_8_flash_next.attention import QSAAttention, QSAIndexerLoss, SplitLinear
from titaninfra.models.qwen3_8_flash_next.flavors import build_model_config


class Interleave(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        mixer: Linear.Config
        reuse: bool = False
        freeze_gates: bool = False

    def __init__(self, config: Config):
        super().__init__()
        self.mixer = config.mixer.build()
        if config.freeze_gates:
            self.mixer.gates.requires_grad_(False)
        if config.reuse:
            self.second = self.mixer


def _spec(*, gates: int = 4, reuse: bool = False) -> Interleave.Config:
    layout = replicated_input_colwise_sharding_config()
    projection = Linear.Config(
        in_features=8,
        out_features=8,
        inplace_wgrad_accum=False,
        param_init={"weight": partial(nn.init.normal_, std=0.1)},
        sharding_config=layout,
    )
    return Interleave.Config(
        mixer=SplitLinear.Config(
            in_features=8,
            out_features=8 + gates,
            num_groups=2,
            inplace_wgrad_accum=False,
            sharding_config=replace(layout, state_shardings={}),
            projection=projection,
            gates=replace(projection, out_features=gates),
        ),
        reuse=reuse,
    )


def _initialized(spec: Interleave.Config, request: LoRAConfig) -> Interleave:
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(413)
        model = apply_lora_transform(spec, request).build()
        model.init_states()
    return model


@pytest.mark.parametrize("gates", [4, 8])
def test_split_updates_physical_matrices_and_preserves_group_order(gates):
    spec = _spec(gates=gates)
    request = LoRAConfig(rank=2, alpha=3.0)
    report = inspect_lora(spec, request)
    assert report["resolved_paths"] == ["mixer.gates", "mixer.projection"]
    assert "weightless" in report["skipped"]["mixer"]
    assert report["factors"] == {
        "mixer.projection": {"lora_a": [2, 8], "lora_b": [8, 2]},
        "mixer.gates": {"lora_a": [2, 8], "lora_b": [gates, 2]},
    }
    assert request.target_modules is None
    model = _initialized(spec, request)
    mixer = model.mixer
    assert not hasattr(mixer, "weight") and not hasattr(mixer, "_lora_scaling")
    children = {"projection": mixer.projection, "gates": mixer.gates}
    base = {name: child.weight.detach().clone() for name, child in children.items()}
    # Resolve only the declared TP placements. No collective runs on this CPU fixture.
    mesh = SimpleNamespace(mesh_dim_names=("tp",), size=(2,).__getitem__)
    for child in children.values():
        for layer, placement in ((child, Shard(0)), (child.lora_a, Replicate()), (child.lora_b, Shard(0))):
            assert resolve_placements(layer._sharding_config.state_shardings["weight"], mesh) == (placement,)
        assert not child.lora_b.weight.count_nonzero()

    trainable = {name: p for name, p in mixer.named_parameters() if p.requires_grad}
    optimizer = torch.optim.SGD(trainable.values(), lr=0.025)
    assert audit_lora_parameters(model, request, optimizers=optimizer)["trainable_parameters"] == 2 * (24 + gates)
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(91))
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        copies = {name: p.detach().clone().requires_grad_() for name, p in trainable.items()}
        outputs = {}
        for name, child in children.items():
            delta = copies[f"{name}.lora_b.weight"] @ copies[f"{name}.lora_a.weight"]
            outputs[name] = x @ (base[name] + 1.5 * delta).T
            torch.testing.assert_close(child(x), outputs[name])
        p0, p1 = outputs["projection"].chunk(2, dim=-1)
        g0, g1 = outputs["gates"].chunk(2, dim=-1)
        expected = torch.cat((p0, g0, p1, g1), dim=-1)
        actual = mixer(x)
        torch.testing.assert_close(actual, expected)
        expected.square().sum().backward()
        actual.square().sum().backward()
        for name, param in trainable.items():
            torch.testing.assert_close(param.grad, copies[name].grad)
            assert bool(param.grad.count_nonzero()) == (step > 0 or "lora_b" in name)
        optimizer.step()
        for name, child in children.items():
            assert child.weight.grad is None and torch.equal(child.weight, base[name])

    merged = merge_lora_state_dict(model.state_dict(), request, expected_targets=report["resolved_paths"])
    assert set(merged) == {"mixer.projection.weight", "mixer.gates.weight"}
    restored = spec.build()
    restored.load_state_dict(merged, strict=True)
    torch.testing.assert_close(restored.mixer(x), mixer(x))
    for name in children:
        assert not torch.equal(merged[f"mixer.{name}.weight"], base[name])


def test_split_explicit_children_and_fully_trainable_sibling():
    spec = _spec()
    request = LoRAConfig(rank=2, target_modules=["gates"])
    report = inspect_lora(spec, request)
    assert report["resolved_paths"] == ["mixer.gates"]
    assert report["skipped"]["mixer.projection"] == "not targeted"
    assert set(report["trainable_paths"]) == {"mixer.gates.lora_a.weight", "mixer.gates.lora_b.weight"}
    full = inspect_lora(spec, LoRAConfig(rank=2, trainable_modules=["mixer.gates"]))
    assert full["resolved_paths"] == ["mixer.projection"]
    assert full["skipped"]["mixer.gates"] == "fully trainable"
    assert "mixer.gates.weight" in full["trainable_paths"]


def test_reused_split_keeps_single_optimizer_owner_and_merged_aliases():
    spec = _spec(reuse=True)
    request = LoRAConfig(rank=2)
    model = _initialized(spec, request)
    assert model.mixer is model.second
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    report = audit_lora_parameters(model, request, optimizers=optimizer)
    assert report["trainable_parameters"] == 56
    assert report["aliases"]["mixer.gates.lora_a.weight"] == ["second.gates.lora_a.weight"]
    merged = merge_lora_state_dict(
        model.state_dict(), request, expected_targets=report["resolved_paths"], aliases=report["aliases"]
    )
    for name in ("projection", "gates"):
        assert merged[f"mixer.{name}.weight"] is merged[f"second.{name}.weight"]


def test_parent_and_partial_matches_are_rejected_before_rewriting_the_spec():
    spec = _spec()
    with pytest.raises(ValueError, match=r"mixer\.projection or mixer\.gates"):
        apply_lora_transform(spec, LoRAConfig(rank=2, target_modules=["mixer"]))
    with pytest.raises(ValueError, match="mixer.missing"):
        apply_lora_transform(spec, LoRAConfig(rank=2, target_modules=["projection", "mixer.missing"]))
    with pytest.raises(ValueError, match="fully trainable"):
        apply_lora_transform(spec, LoRAConfig(rank=2, target_modules=["gates"], trainable_modules=["mixer"]))
    assert type(spec.mixer.projection) is type(spec.mixer.gates) is Linear.Config


@pytest.mark.parametrize("defect", ["orphan", "weight", "groups", "factor", "sharding", "sibling", "base_tie", "a_tie"])
def test_split_detects_broken_layouts_and_independent_aliases(defect):
    request = LoRAConfig(rank=2)
    model = _initialized(_spec(gates=8), request)
    mixer = model.mixer
    if defect == "orphan":
        mixer._lora_scaling = 8.0
        message = "weightless split"
    elif defect == "weight":
        del mixer.projection.weight
        message = "mixer.projection"
    elif defect == "groups":
        mixer.gate_channels_per_group = 2
        message = "inconsistent split groups"
    elif defect == "factor":
        mixer.gates.lora_b.weight = nn.Parameter(torch.zeros(4, 2))
        message = "mixer.gates.lora_b.weight"
    elif defect == "sharding":
        mixer.gates.lora_a._sharding_config = mixer.gates.lora_b._sharding_config
        message = "sharding mismatch at mixer.gates.lora_a"
    elif defect == "sibling":
        mixer.projection._sharding_config = None
        mixer.projection.lora_a._sharding_config = mixer.projection.lora_b._sharding_config = None
        message = "inconsistent split projection and gate sharding"
    elif defect == "base_tie":
        mixer.gates.weight = mixer.projection.weight
        message = "shared parameter"
    else:
        mixer.gates.lora_a.weight = mixer.projection.lora_a.weight
        message = "independent adapter factors"
    with pytest.raises(ValueError, match=message):
        audit_lora_parameters(model, request)


@pytest.mark.parametrize("train_indexer", [False, True])
def test_native_attention_respects_its_optional_indexer_objective(train_indexer):
    config = build_model_config(
        "debugmodel",
        parallelism=ParallelismConfig(),
        indexer_loss=QSAIndexerLoss.Config(coeff=0.1) if train_indexer else None,
    )
    attention = next(layer.attention for layer in config.layers if isinstance(layer.attention, QSAAttention.Config))
    report = inspect_lora(attention, LoRAConfig(rank=2))
    assert {"wq.projection", "wq.gates"} <= set(report["resolved_paths"])
    path = "indexer.index_qk_proj"
    assert (path in report["resolved_paths"]) == train_indexer
    if train_indexer:
        assert f"{path}.lora_a.weight" in report["trainable_paths"]
    else:
        assert report["skipped"][path] == "frozen by its component"
        with pytest.raises(ValueError, match="index_qk_proj.*frozen"):
            apply_lora_transform(attention, LoRAConfig(rank=2, target_modules=["wk", "index_qk_proj"]))


def test_native_freeze_preserves_checkpoint_roles_input_gradients_and_aliases():
    spec = replace(_spec(reuse=True), freeze_gates=True)
    request = LoRAConfig(rank=2, alpha=3.0)
    model = _initialized(spec, request)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    report = audit_lora_parameters(model, request, optimizers=optimizer)
    assert report["resolved_paths"] == ["mixer.projection", "second.projection"]
    assert report["trainable_parameters"] == 32
    classifier = build_lora_transform(request)
    for path in ("mixer", "second"):
        assert report["skipped"][f"{path}.gates"] == "frozen by its component"
        assert classifier.param_checkpoint_type(f"{path}.gates.weight") is ParamCheckpointType.BASE
        assert classifier.param_checkpoint_type(f"{path}.projection.weight") is ParamCheckpointType.BASE
        for side in ("a", "b"):
            assert classifier.param_checkpoint_type(f"{path}.projection.lora_{side}.weight") is ParamCheckpointType.NEW

    gate = model.mixer.gates
    assert not hasattr(gate, "lora_a") and gate is model.second.gates
    before = gate.weight.detach().clone()
    x = torch.ones(3, 8, requires_grad=True)
    gate(x).sum().backward()
    torch.testing.assert_close(x.grad, before.sum(dim=0).expand_as(x))
    model.mixer(x).square().sum().backward()
    assert model.mixer.projection.lora_b.weight.grad.count_nonzero()
    optimizer.step()
    assert gate.weight.grad is None and gate.weight not in optimizer.state
    assert torch.equal(gate.weight, before)
    audit_lora_parameters(model, request, optimizers=optimizer)
    gate.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="component-frozen projection changed"):
        audit_lora_parameters(model, request)


def test_explicit_requests_never_reactivate_frozen_weights_or_hide_missing_factors():
    spec = replace(_spec(), freeze_gates=True)
    for request in (
        LoRAConfig(rank=2, target_modules=["gates", "projection"]),
        LoRAConfig(rank=2, trainable_modules=["mixer.gates"]),
    ):
        with pytest.raises(ValueError, match="gates.*frozen"):
            apply_lora_transform(spec, request)
    default = LoRAConfig(rank=2)
    model = _initialized(spec, default)
    with pytest.raises(ValueError, match="gates.*frozen"):
        audit_lora_parameters(model, LoRAConfig(rank=2, target_modules=["projection", "gates"]))
    model.mixer.projection = spec.mixer.projection.build().requires_grad_(False)
    with pytest.raises(ValueError, match="missing factors.*projection"):
        audit_lora_parameters(model, default)
