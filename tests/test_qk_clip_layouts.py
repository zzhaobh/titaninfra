"""Exercise the live post-step hook with the physical Mini, GQA and MLA row layouts."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from titaninfra.optimizers.qk_clip import register_qk_clip_hook


def _linear(rows):
    # One input channel keeps the expected per-head Frobenius norms analytic.
    weight = rows.reshape(-1, 1)
    projection = nn.Linear(1, len(weight), bias=False)
    with torch.no_grad():
        projection.weight.copy_(weight)
    return projection


def _model(*attentions):
    model = nn.Module()
    model.layers = nn.ModuleList(nn.ModuleDict({"attention": attention}) for attention in attentions)
    return model


def _step(model):
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0)
    register_qk_clip_hook(optimizer, [model], tau=1.0, head_dim=128)
    optimizer.step()


def _separate(d):
    projection = nn.Module()
    projection.head_dim = d
    # ||Q|| * ||K|| / sqrt(d) = 4 and 0.5, respectively.
    projection.wq = _linear(torch.tensor([4.0, 0.25])[:, None].expand(2, d))
    projection.wk = _linear(torch.tensor([1.0, 2.0])[:, None].expand(2, d) / d**0.5)
    projection.wv = _linear(torch.full((2, d), 19.0))
    return projection


def test_frozen_vision_with_same_layer_number_cannot_replace_language_pair():
    language = _separate(128)
    model = _model(language)
    vision = _separate(64)
    model.vision_encoder = nn.Module()
    model.vision_encoder.layers = nn.ModuleList([nn.ModuleDict({"attn": vision})])
    model.vision_encoder.requires_grad_(False)
    untouched = [p.detach().clone() for p in vision.parameters()]
    q, k = (m.weight.detach().clone() for m in (language.wq, language.wk))
    # Only the optimizer update creates an excessive first head. A pre-step hook would miss it.
    language.wq.weight.grad = -q
    with torch.no_grad():
        language.wq.weight.zero_()
    _step(model)
    scale = torch.tensor([0.5, 1.0])[:, None]
    torch.testing.assert_close(language.wq.weight.view(2, -1), q.view(2, -1) * scale)
    torch.testing.assert_close(language.wk.weight.view(2, -1), k.view(2, -1) * scale)
    for p, before in zip(vision.parameters(), untouched, strict=True):
        assert torch.equal(p, before)


def test_per_layer_head_width_beats_global_fallback():
    # Gemma-style sliding and global attention expose different widths on the QKV module.
    parts = [_separate(64), _separate(256)]
    model = _model(*(nn.ModuleDict({"qkv_linear": p}) for p in parts))
    before = [tuple(m.weight.detach().clone() for m in (p.wq, p.wk, p.wv)) for p in parts]
    _step(model)
    for p, (q, k, v) in zip(parts, before, strict=True):
        scale = torch.tensor([0.5, 1.0])[:, None]
        torch.testing.assert_close(p.wq.weight.view(2, -1), q.view(2, -1) * scale)
        torch.testing.assert_close(p.wk.weight.view(2, -1), k.view(2, -1) * scale)
        assert torch.equal(p.wv.weight, v)


@pytest.mark.parametrize("ratio", [1, 2])
def test_interleaved_fused_kv_groups_preserve_every_value_head(ratio):
    d = 64
    projection = nn.Module()
    projection.head_dim = d
    projection.heads_per_kv = ratio
    projection.r_dim = ratio + 2
    # Each group stores its query heads, then one key and one value.
    values = [[4, 1 / 8, 12], [0.25, 2 / 8, 15]] if ratio == 1 else [[4, 0.5, 1 / 8, 12], [0.25, 2, 2 / 8, 15]]
    packed = torch.tensor(values)[:, :, None].expand(-1, -1, d)
    projection.wqkv = _linear(packed)
    model = _model(nn.ModuleDict({"qkv_linear": projection}))
    _step(model)
    result = projection.wqkv.weight.view_as(packed)
    expected = packed.clone()
    if ratio == 1:
        expected[0, :2].mul_(0.5)
    else:
        expected[0, 0].mul_(0.25)
        expected[1, 1].mul_(0.25)
        assert torch.equal(result[:, -2], packed[:, -2])
    assert torch.equal(result[:, -1], packed[:, -1])
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("gated", [False, True], ids=["inkling_config", "qwen35_gate"])
def test_grouped_queries_use_full_scale_and_leave_shared_keys_and_gates_intact(gated):
    d = 64
    attention = nn.Module()
    if gated:
        attention.head_dim, attention.n_heads, attention.n_kv_heads = d, 4, 2
    else:
        attention.config = SimpleNamespace(head_dim=d, n_heads=4, n_kv_heads=2)
    q = torch.tensor([4.0, 0.5, 0.25, 2.0])[:, None].expand(-1, d)
    gates = torch.arange(11.0, 15.0)[:, None].expand_as(q)
    attention.wq = _linear(torch.stack([q, gates], dim=1) if gated else q)
    attention.wk = _linear(torch.tensor([1.0, 2.0])[:, None].expand(-1, d) / 8)
    attention.wv = _linear(torch.full((2, d), 10.0))
    k, v = (m.weight.detach().clone() for m in (attention.wk, attention.wv))
    _step(_model(attention))
    result = attention.wq.weight.view(4, 2 if gated else 1, d)
    torch.testing.assert_close(result[:, 0], q * torch.tensor([0.25, 1.0, 1.0, 0.25])[:, None])
    if gated:
        assert torch.equal(result[:, 1], gates)
    assert torch.equal(attention.wk.weight, k)
    assert torch.equal(attention.wv.weight, v)


@pytest.mark.parametrize("query", ["wq", "wq_b"])
def test_mla_uses_explicit_head_components_and_ignores_nested_indexer(query):
    # Unequal NoPE, RoPE and value widths rule out guessing from common model sizes.
    attention = nn.Module()
    attention.n_heads = 2
    attention.qk_nope_head_dim, attention.qk_rope_head_dim, attention.v_head_dim = 16, 8, 4
    attention.q_lora_rank = 0 if query == "wq" else 1
    q = torch.tensor([4.0, 0.25])[:, None].expand(2, 24).clone()
    q[:, 16:] = 32.0
    kv = torch.tensor([0.25, 0.5])[:, None].expand(2, 20).clone()
    kv[:, 16:] = 64.0
    setattr(attention, query, _linear(q))
    attention.wkv_a = _linear(torch.full((9,), 3.0))
    attention.inner_attention = nn.ModuleDict({"wkv_b": _linear(kv)})
    attention.indexer = nn.ModuleDict({"wq_b": _linear(q * 2), "wk": _linear(kv * 3)})
    untouched = [attention.wkv_a.weight, *attention.indexer.parameters()]
    before = [p.detach().clone() for p in untouched]
    _step(_model(attention))
    updated_q = getattr(attention, query).weight.view_as(q)
    updated_kv = attention.inner_attention.wkv_b.weight.view_as(kv)
    scale = torch.tensor([0.5, 1.0])[:, None]
    torch.testing.assert_close(updated_q[:, :16], q[:, :16] * scale)
    torch.testing.assert_close(updated_kv[:, :16], kv[:, :16] * scale)
    torch.testing.assert_close(updated_q[:, 16:], q[:, 16:] * scale.square())
    assert torch.equal(updated_kv[:, 16:], kv[:, 16:])
    for p, initial in zip(untouched, before, strict=True):
        assert torch.equal(p, initial)


@pytest.mark.parametrize("case", ["missing", "v4_shared_kv", "frozen", "frozen_q", "frozen_k"])
def test_reject_unusable_language_layout_before_any_optimizer_step(case):
    attention = nn.Module()
    if case == "v4_shared_kv":
        attention.wq_b = nn.Linear(1, 256, bias=False)
        attention.wkv = nn.Linear(1, 128, bias=False)
    elif case != "missing":
        attention = _separate(128)
        if case in ("frozen", "frozen_q"):
            attention.wq.requires_grad_(False)
        if case in ("frozen", "frozen_k"):
            attention.wk.requires_grad_(False)
    # A valid pair in another layer must not hide one-sided freezing.
    model = _model(_separate(128), attention) if case in ("frozen_q", "frozen_k") else _model(attention)
    model.output = nn.Linear(1, 4, bias=False)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0)
    with pytest.raises(ValueError, match="muon_qk_clip_tau"):
        register_qk_clip_hook(optimizer, [model], tau=1.0, head_dim=128)


def test_complete_frozen_language_pair_is_skipped_when_another_layer_is_active():
    frozen = _separate(128).requires_grad_(False)
    active = _separate(128)
    before = [p.detach().clone() for p in frozen.parameters()]
    _step(_model(frozen, active))
    for p, initial in zip(frozen.parameters(), before, strict=True):
        assert torch.equal(p, initial)
    torch.testing.assert_close(active.wq.weight[:128], torch.full((128, 1), 2.0))
