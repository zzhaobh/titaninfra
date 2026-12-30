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


@pytest.mark.parametrize("field,value", [("r_dim", 4), ("n_heads", 4), ("n_kv_heads", 2)])
def test_fused_head_metadata_must_agree_with_the_grouped_rows(field, value):
    projection = nn.Module()
    projection.head_dim = 4
    projection.heads_per_kv = 1
    projection.wqkv = _linear(torch.ones(12))
    setattr(projection, field, value)
    with pytest.raises(ValueError, match="conflicting fused QKV packing"):
        _step(_model(projection))


@pytest.mark.parametrize("case", ["same_weight", "one_shared", "different_widths"])
def test_shared_weights_must_describe_the_same_physical_pair_and_layout(case):
    a, b = _separate(64), _separate(64)
    if case == "same_weight":
        a.wk.weight = a.wq.weight
    else:
        b.wq = a.wq
        if case == "different_widths":
            b.wk = a.wk
            b.head_dim = 32
    model = _model(a, b)
    original = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(ValueError, match="aliased Q/K|overlapping Q/K|conflicting Q/K"):
        _step(model)
    for p, initial in zip(model.parameters(), original, strict=True):
        assert torch.equal(p, initial)


def test_recurrent_projection_preserves_existing_qk_norm_and_rope():
    class RenamedAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_linear = _separate(64)
            self.q_norm = nn.RMSNorm(64, eps=1e-5)
            self.k_norm = nn.RMSNorm(64, eps=1e-6)
            self.rope = nn.Identity()

    attention = RenamedAttention()
    components = tuple(attention.children())
    q_norm, k_norm = (norm.weight.detach().clone() for norm in (attention.q_norm, attention.k_norm))
    model = _model(attention, attention)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    register_qk_clip_hook(optimizer, [model], 1.0, 128)
    optimizer.step()
    assert optimizer._qk_clip_state == {"step": 1, "n_clipped": 1}
    assert tuple(attention.children()) == components
    assert (attention.q_norm.eps, attention.k_norm.eps) == (1e-5, 1e-6)
    assert torch.equal(attention.q_norm.weight, q_norm)
    assert torch.equal(attention.k_norm.weight, k_norm)
    torch.testing.assert_close(attention.qkv_linear.wq.weight[:64], torch.full((64, 1), 2.0))


@pytest.fixture
def _loss_mesh():
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.testing._internal.distributed.fake_pg import FakeStore

    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    try:
        yield DeviceMesh("cpu", [0], mesh_dim_names=("loss",))
    finally:
        dist.destroy_process_group()


def test_native_maxima_drive_the_actual_mla_weight_write_once(_loss_mesh):
    from torch.distributed.tensor import DTensor, Replicate
    from torchtitan.config.parallelism import ParallelismConfig

    from titaninfra.models.kimi_k2_7.flavors import build_model_config
    from titaninfra.models.kimi_k2_7.model import KimiK25Model

    config = build_model_config("debugmodel", parallelism=ParallelismConfig(), seq_len=128)
    with torch.device("meta"):
        attention = config.layers[0].attention.build()
    model = _model(attention)
    inner = attention.inner_attention.inner_attention

    # Keep the native heads and projection rows. One input column suffices
    # to verify every row written by the upstream DTensor clipping operation.
    def projection(linear):
        local = torch.ones(linear.weight.shape[0], 1)
        linear.weight = nn.Parameter(DTensor.from_local(local, _loss_mesh, [Replicate()]))
        return linear.weight

    q = projection(attention.wq)
    kv = projection(attention.inner_attention.wkv_b)
    optimizer = torch.optim.SGD([q, kv], lr=1.0, foreach=False)
    context = SimpleNamespace(get_mesh=lambda name: {"loss": _loss_mesh}[name])
    KimiK25Model._register_optimizer_hooks(optimizer, [model], context)
    with pytest.raises(ValueError, match="duplicate native max-logit"):
        register_qk_clip_hook(optimizer, [model], tau=1.0, head_dim=128)
    assert not hasattr(optimizer, "_qk_clip_state")

    for peak in (400.0, 150.0):
        scores = torch.full((1, attention.n_heads, 2), 50.0)
        scores[0, 0, 1] = peak
        inner._process_aux(SimpleNamespace(max_scores=scores))
    q.grad = -torch.ones_like(q)

    def reject_update(*_):
        raise RuntimeError("rejected update")

    with optimizer.register_step_pre_hook(reject_update), pytest.raises(RuntimeError, match="rejected update"):
        optimizer.step()
    assert len(inner.max_attention_logits_H) == 2
    assert torch.all(q.to_local() == 1) and torch.all(kv.to_local() == 1)
    optimizer.step()
    assert inner.max_attention_logits_H == []
    # SGD first moves every Q row to 2. Only head 0 exceeded the native
    # threshold. Its maximum across both microbatches gives gamma=100/400.
    query = q.to_local().view(attention.n_heads, -1)
    key_value = kv.to_local().view(attention.n_heads, -1)
    width = attention.qk_nope_head_dim
    assert torch.all(query[0, :width] == 1.0) and torch.all(query[0, width:] == 0.5)
    assert torch.all(key_value[0, :width] == 0.5) and torch.all(key_value[0, width:] == 1.0)
    assert torch.all(query[1:] == 2.0) and torch.all(key_value[1:] == 1.0)
