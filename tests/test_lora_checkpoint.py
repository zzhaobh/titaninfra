"""Check LoRA artifact integrity and effective weights on unsharded CPU tensors."""

from copy import deepcopy

import pytest
import torch
from safetensors.torch import load_file
from torch import nn
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.lora import get_lora_linear

from titaninfra.config import LoRAConfig
from titaninfra.lora_export import (
    load_lora_adapter,
    merge_lora_state_dict,
    save_lora_adapter,
    save_merged_hf,
    verify_lora_base,
)

LORA = LoRAConfig(rank=2, alpha=4, target_modules=["projection"], trainable_modules=["head"])


def projection(width=8):
    config = get_lora_linear(Linear).Config(
        in_features=width,
        out_features=width,
        rank=2,
        alpha=4,
        bias=False,
        inplace_wgrad_accum=False,
    )
    return config.build()


class Fixture(nn.Module):
    """One real TorchTitan projection, a full head, a frozen embedding and a persistent buffer."""

    def __init__(self, *, adapted=True):
        super().__init__()
        self.embedding = nn.Embedding(16, 8).requires_grad_(False)
        self.projection = projection() if adapted else nn.Linear(8, 8, bias=False)
        self.head = nn.Linear(8, 16)
        self.register_buffer("offset", torch.zeros(8))
        if adapted:
            nn.init.zeros_(self.projection.lora_b.weight)

    def forward(self, ids):
        return self.head(self.projection(self.embedding(ids)) + self.offset)


def base_state(model):
    return {k: t.clone() for k, t in model.state_dict().items() if ".lora_" not in k}


def test_adapter_includes_full_modules_and_buffers_and_keeps_the_base_out(tmp_path):
    torch.manual_seed(17)
    fresh = Fixture()
    model = deepcopy(fresh)
    base = base_state(model)
    with torch.no_grad():
        model.projection.lora_b.weight.fill_(0.01)
        model.head.bias[1].add_(0.3)
        model.offset[2].fill_(0.125)
    path = tmp_path / "adapter.safetensors"
    digest = save_lora_adapter(path, model, LORA, base=base)
    assert load_file(path).keys() == {
        "projection.lora_a.weight",
        "projection.lora_b.weight",
        "head.bias",
        "head.weight",
        "offset",
    }
    load_lora_adapter(path, fresh, LORA, base=base, expected_sha256=digest)
    ids = torch.arange(16)
    assert torch.equal(model(ids), fresh(ids))
    merged = Fixture(adapted=False)
    merged.load_state_dict(merge_lora_state_dict(model.state_dict(), LORA, expected_targets=["projection"]))
    torch.testing.assert_close(model(ids), merged(ids))
    assert not torch.equal(merged.projection.weight, base["projection.weight"])
    assert torch.equal(model.projection.weight, base["projection.weight"])
    with pytest.raises(FileExistsError):
        save_lora_adapter(path, model, LORA, base=base)


@pytest.mark.parametrize(
    "fault", ["corrupt", "wrong_pin", "frozen", "original_head", "rank", "alpha", "target", "layout"]
)
def test_bad_binding_is_rejected_before_the_first_copy(tmp_path, fault):
    model = Fixture()
    base = base_state(model)
    path = tmp_path / "adapter.safetensors"
    pin = save_lora_adapter(path, model, LORA, base=base)
    model.offset.add_(1)
    before = deepcopy(model.state_dict())
    lora = LORA
    if fault == "corrupt":
        with path.open("ab") as stream:
            stream.write(b"bad")
    elif fault == "wrong_pin":
        pin = "0" * 64
    elif fault == "frozen":
        base["projection.weight"].add_(1)
    elif fault == "original_head":
        base["head.bias"].add_(1)
    else:
        override = {
            "rank": {"rank": 4},
            "alpha": {"alpha": 2.0},
            "target": {"target_modules": ["missing"]},
            "layout": {"expert_adapter_layout": "shared_outer"},
        }[fault]
        lora = LORA.model_copy(update=override)
    with pytest.raises(ValueError):
        load_lora_adapter(path, model, lora, base=base, expected_sha256=pin)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k


@pytest.mark.parametrize("layout", ["per_expert", "shared_outer"])
def test_projection_slice_and_expert_order(layout):
    torch.manual_seed(17)
    lora = LoRAConfig(rank=8, alpha=12, expert_adapter_layout=layout)
    shared = layout == "shared_outer"
    state = {
        "packed.weight": torch.randn(3, 4, 6),
        "packed.lora_a.weight": torch.randn(8, 6),
        "packed.lora_b.weight": torch.randn(3, 4, 8),
        "experts.w13.weight": torch.randn(3, 2, 4, 6),
        "experts.w13.lora_a.weight": torch.randn((8, 6) if shared else (3, 8, 6)),
        "experts.w13.lora_b.weight": torch.randn(3, 2, 4, 8),
        "experts.w2.weight": torch.randn(3, 6, 4),
        "experts.w2.lora_a.weight": torch.randn(3, 8, 4),
        "experts.w2.lora_b.weight": torch.randn((6, 8) if shared else (3, 6, 8)),
    }
    targets = ["packed", "experts.w13", "experts.w2"]
    snapshot = merge_lora_state_dict(state, lora, expected_targets=targets)
    for i in range(3):
        a = state["packed.lora_a.weight"]
        b = state["packed.lora_b.weight"][i]
        torch.testing.assert_close(snapshot["packed.weight"][i], state["packed.weight"][i] + 1.5 * (b @ a))
        a = state["experts.w2.lora_a.weight"][i]
        b = state["experts.w2.lora_b.weight"] if shared else state["experts.w2.lora_b.weight"][i]
        torch.testing.assert_close(snapshot["experts.w2.weight"][i], state["experts.w2.weight"][i] + 1.5 * (b @ a))
        for j in range(2):
            a = state["experts.w13.lora_a.weight"] if shared else state["experts.w13.lora_a.weight"][i]
            b = state["experts.w13.lora_b.weight"][i, j]
            torch.testing.assert_close(
                snapshot["experts.w13.weight"][i, j], state["experts.w13.weight"][i, j] + 1.5 * (b @ a)
            )
    other = "per_expert" if shared else "shared_outer"
    with pytest.raises(ValueError, match="layout"):
        merge_lora_state_dict(state, lora.model_copy(update={"expert_adapter_layout": other}), expected_targets=targets)


def test_tied_aliases_and_no_mutation():
    model = Fixture()
    model.also = model.projection
    state = model.state_dict()
    lora = LoRAConfig(rank=2, alpha=4)
    targets = ["projection", "also"]
    snapshot = merge_lora_state_dict(state, lora, expected_targets=targets)
    assert snapshot["projection.weight"] is snapshot["also.weight"]
    for name, value in snapshot.items():
        assert value.data_ptr() != state[name].data_ptr()
    state["also.lora_b.weight"] = torch.ones_like(state["also.lora_b.weight"])
    with pytest.raises(ValueError, match="alias"):
        merge_lora_state_dict(state, lora, expected_targets=targets)
    partial = {k: t.clone() for k, t in state.items() if not k.startswith("also.lora_")}
    with pytest.raises(ValueError, match="partially adapted"):
        merge_lora_state_dict(
            partial, lora, expected_targets=["projection"], aliases={"projection.weight": ["also.weight"]}
        )


def test_missing_target_nonfinite_and_unverified_ownership():
    model = Fixture()
    state = model.state_dict()
    with pytest.raises(ValueError, match="targets"):
        merge_lora_state_dict(state, LORA, expected_targets=["projection", "head"])
    with pytest.raises(ValueError, match="ownership"):
        verify_lora_base(state, base_state(model), trainable_paths=[], buffers=["offset"])
    state["projection.lora_a.weight"][0, 1] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        merge_lora_state_dict(state, LORA, expected_targets=["projection"])


def test_hf_projection_round_trip_and_fixed_decode(tmp_path):
    """HF-native names isolate the merge from a model-specific layout converter."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class Native:
        to_hf = from_hf = staticmethod(dict)

    torch.manual_seed(391)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(config).eval().requires_grad_(False)
    base = base_state(model)
    attn = model.model.layers[0].self_attn
    old = attn.q_proj.weight.detach()
    attn.q_proj = projection(16)
    with torch.no_grad():
        attn.q_proj.weight.copy_(old)
        attn.q_proj.lora_b.weight.fill_(0.04)
    lora = LoRAConfig(rank=2, alpha=4, target_modules=["q_proj"])
    target = tmp_path / "merged"
    save_merged_hf(target, model, lora, base=base, state_dict_adapter=Native(), hf_config=config.to_dict())
    loaded = Qwen3ForCausalLM.from_pretrained(target, local_files_only=True).eval()
    ids = torch.tensor([[2, 5, 8, 4]])
    with torch.no_grad():
        actual = model(ids, labels=ids)
        expected = loaded(ids, labels=ids)
        torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual.loss, expected.loss)
        for _ in range(3):
            token = model(ids).logits[:, -1].argmax(-1, keepdim=True)
            assert torch.equal(token, loaded(ids).logits[:, -1].argmax(-1, keepdim=True))
            ids = torch.cat((ids, token), dim=1)
