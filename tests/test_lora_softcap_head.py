"""Gemma4's tied projection must retain its soft-cap through native LoRA freezing."""

from dataclasses import dataclass, replace

import pytest
import torch
from torch.nn import functional as F
from torchtitan.components.checkpointer import ParamCheckpointType

from titaninfra.config import LoRAConfig
from titaninfra.lora import apply_lora_transform, audit_lora_parameters, build_lora_transform, inspect_lora
from titaninfra.lora_export import merge_lora_state_dict
from titaninfra.models.gemma4 import _make_gemma4_model, model_registry
from titaninfra.models.gemma4.model import Gemma4LMHead
from titaninfra.models.gemma4.state_dict_adapter import Gemma4StateDictAdapter

_QUERY = "layers.0.attention.qkv_linear.wq"
_TIED = ("tok_embeddings.weight", "lm_head.weight")


def _small():
    return _make_gemma4_model(
        dim=8,
        vocab_size=16,
        layer_types=["full_attention"],
        n_heads=2,
        sliding_n_kv_heads=2,
        sliding_head_dim=4,
        full_n_kv_heads=1,
        full_head_dim=4,
        full_rope_dim=2,
        mlp_hidden_dim=12,
        moe_hidden_dim=6,
        num_experts=4,
        top_k=2,
        max_seq_len=32,
    )


@pytest.mark.parametrize("flavor", ["debugmodel", "26B-A4B"])
def test_default_lora_preserves_the_tied_embedding_in_the_real_meta_inventory(flavor):
    report = inspect_lora(model_registry(flavor), LoRAConfig(rank=8))
    assert _QUERY in report["resolved_paths"]
    assert report["skipped"]["lm_head"] == "tied embedding"
    assert report["aliases"][_TIED[0]] == [_TIED[1]]
    assert not any(path.startswith(("lm_head.", "tok_embeddings.")) for path in report["trainable_paths"])


@pytest.mark.parametrize("train_tied", [False, True])
@pytest.mark.parametrize("cap", [0.0, 1.75])
def test_softcap_chunk_gradient_and_tied_checkpoint_roles_survive_lora(train_tied, cap):
    request = LoRAConfig(
        rank=2,
        alpha=4.0,
        target_modules=[_QUERY],
        trainable_modules=["tok_embeddings", "lm_head"] if train_tied else [],
    )
    original = _small()
    # Vary the setting after transformation to catch a stale value copied by the factory.
    spec = replace(apply_lora_transform(original, request), final_logit_softcapping=cap)
    model = spec.build()
    head = model.lm_head
    assert isinstance(head, Gemma4LMHead)
    assert head.weight is model.tok_embeddings.weight
    assert head.weight.requires_grad is train_tied
    assert set(head.state_dict()) == {"weight"}
    assert head.softcap == model.final_logit_softcapping == cap
    assert original.final_logit_softcapping == 30.0
    assert original.build().lm_head.weight.requires_grad

    classifier = build_lora_transform(request)
    role = ParamCheckpointType.CHECKPOINT if train_tied else ParamCheckpointType.BASE
    assert all(classifier.param_checkpoint_type(name) is role for name in _TIED)
    assert classifier.param_checkpoint_type(f"{_QUERY}.weight") is ParamCheckpointType.BASE
    for factor in ("lora_a", "lora_b"):
        assert classifier.param_checkpoint_type(f"{_QUERY}.{factor}.weight") is ParamCheckpointType.NEW
    report = audit_lora_parameters(model, request)
    assert report["resolved_paths"] == [_QUERY]
    assert report["trainable_parameters"] == 2 * (8 + 8) + (16 * 8 if train_tied else 0)

    query = model.get_submodule(_QUERY)
    with torch.no_grad():
        query.weight.copy_(torch.eye(8))
        query.lora_a.weight.fill_(0.125)
        query.lora_b.weight.fill_(0.25)
        head.weight.copy_(torch.linspace(-2.0, 2.0, 128).view(16, 8))
    # Isolate the actual loss projection without running attention or routed experts.
    inputs = torch.linspace(-1.0, 1.0, 32).view(4, 8)
    hidden = query(inputs)
    ref_hidden = hidden.detach().requires_grad_()
    raw = F.linear(ref_hidden, head.weight.detach())
    expected = cap * torch.tanh(raw / cap) if cap else raw
    chunked = torch.cat([head(chunk) for chunk in hidden.chunk(2)])
    torch.testing.assert_close(head(hidden), expected)
    torch.testing.assert_close(chunked, expected)
    hidden.retain_grad()
    chunked.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(hidden.grad, ref_hidden.grad)
    assert (head.weight.grad is not None) is train_tied
    assert query.weight.grad is None
    for factor in (query.lora_a, query.lora_b):
        assert factor.weight.grad is not None and factor.weight.grad.abs().sum() > 0

    # Limit the HF round trip to the participating projections and both tied names.
    state = {k: v for k, v in model.state_dict().items() if k in _TIED or k.startswith(_QUERY + ".")}
    merged = merge_lora_state_dict(state, request, expected_targets=report["resolved_paths"], aliases=report["aliases"])
    assert merged[_TIED[0]] is merged[_TIED[1]]
    adapter = Gemma4StateDictAdapter(original, hf_assets_path=None)
    exported = adapter.to_hf(merged)
    assert "lm_head.weight" not in exported
    restored = adapter.from_hf(exported)
    assert set(restored) == {*_TIED, f"{_QUERY}.weight"}
    assert restored[_TIED[0]] is restored[_TIED[1]]
    torch.testing.assert_close(restored[_TIED[0]], head.weight)
    torch.testing.assert_close(F.linear(inputs, restored[f"{_QUERY}.weight"]), hidden)


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"target_modules": ["lm_head"]}, "weight tying"),
        ({"target_modules": [_QUERY], "trainable_modules": ["lm_head"]}, "share a weight"),
        ({"target_modules": [_QUERY], "trainable_modules": ["tok_embeddings"]}, "share a weight"),
    ],
)
def test_tied_head_cannot_have_one_sided_ownership(fields, reason):
    with pytest.raises(ValueError, match=reason):
        inspect_lora(_small(), LoRAConfig(rank=2, **fields))


class _UncappedHead(Gemma4LMHead):
    @dataclass(kw_only=True, slots=True)
    class Config(Gemma4LMHead.Config):
        pass

    def forward(self, input):
        return F.linear(input, self.weight)


class _ChangedCapConfig(Gemma4LMHead.Config):
    def build(self, **kwargs):
        head = super().build(**kwargs)
        head.softcap = 0.0
        return head


@pytest.mark.parametrize("config_type", [_UncappedHead.Config, _ChangedCapConfig])
def test_lookalike_or_mutated_projection_stays_rejected(config_type):
    spec = _small()
    unsafe = config_type(in_features=8, out_features=16, softcap=30.0, sharding_config=spec.lm_head.sharding_config)
    with pytest.raises(ValueError, match="soft-cap"):
        replace(spec, lm_head=unsafe).build()


def test_untied_head_adapter_stays_rejected():
    spec = _small()
    with pytest.raises(ValueError, match="soft-cap"):
        inspect_lora(replace(spec, enable_weight_tying=False), LoRAConfig(rank=2, target_modules=["lm_head"]))
