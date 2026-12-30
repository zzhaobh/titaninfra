"""Distinguish physical projections, logical head blocks and optimizer ownership."""

import pytest
import torch
from torch import nn

from tests.test_dist_muon_config import _k3_config_and_spec
from tests.test_dist_muon_core import _matrix_config, _reference_matrix_update
from tests.test_dist_muon_heads import _grouped
from tests.test_dist_muon_v4 import _config as _v4_config
from tests.test_dist_muon_v4 import _small
from titaninfra.optimizers._dist_muon_heads import HeadBlocks, declared_head_blocks
from titaninfra.optimizers._dist_muon_matrix import build_matrix_plan, build_qkv_plan, qkv_head_blocks
from titaninfra.optimizers._dist_muon_v4 import build_v4_plan
from titaninfra.optimizers.dist_muon_core import quintic_direction_


@pytest.mark.parametrize("kv", [1, 2, 6])
def test_fused_key_perturbation_distinguishes_logical_heads_from_the_original_matrix_recipe(kv):
    spec = _grouped(kv)
    model = nn.Module()
    model.qkv_linear = spec.qkv_linear.build()
    weight = model.qkv_linear.wqkv.weight
    weight.detach().zero_()
    blocks = qkv_head_blocks(spec)["qkv_linear.wqkv.weight"]
    assert qkv_head_blocks(spec.qkv_linear) == {"wqkv.weight": blocks}
    with torch.device("meta"):
        assert qkv_head_blocks(spec.build()) == {"qkv_linear.wqkv.weight": blocks}
    with pytest.raises(ValueError, match="head count"):
        qkv_head_blocks(model.qkv_linear)
    first_key = 6 // kv
    grad = torch.randn(weight.shape, generator=torch.Generator().manual_seed(241))
    changed = grad.clone()
    changed.view(-1, 4, 24)[first_key].zero_()
    # Hold every Q and V fixed. No other logical direction can respond to this key.
    original, perturbed = (blocks.views(value.clone())[0] for value in (grad, changed))
    for view in (original, perturbed):
        quintic_direction_(view, steps=2)
    assert torch.equal(original[:first_key], perturbed[:first_key])
    assert torch.equal(original[first_key + 1 :], perturbed[first_key + 1 :])
    assert original[first_key].count_nonzero() and not perturbed[first_key].count_nonzero()

    # The existing full-matrix recipe has one norm and one Gram product for the
    # entire projection. A successful head-view test cannot certify that recipe.
    expected, _ = _reference_matrix_update(weight.detach(), grad, torch.zeros_like(weight), lr=0.02)
    control, _ = _reference_matrix_update(weight.detach(), changed, torch.zeros_like(weight), lr=0.02)
    assert not torch.equal(expected[:4], control[:4])
    optimizer = _matrix_config().build(model_parts=[model])
    weight.grad = grad
    optimizer.step()
    torch.testing.assert_close(weight, expected)


@pytest.mark.parametrize("frozen", [False, True])
def test_shared_separate_kv_has_one_owner_and_frozen_weights_still_require_complete_heads(frozen):
    attention = nn.Module()
    attention.n_heads, attention.n_kv_heads, attention.head_dim = 6, 2, 3
    attention.wq = nn.Linear(11, 18, bias=False)
    attention.wk = nn.Linear(11, 6, bias=False)
    attention.wv = nn.Linear(11, 6, bias=False)
    attention.wv.weight = attention.wk.weight.requires_grad_(not frozen)
    assert qkv_head_blocks(attention) == {
        "wq.weight": HeadBlocks(6, (3,), 11),
        "wk.weight": HeadBlocks(2, (3,), 11),
        "wv.weight": HeadBlocks(2, (3,), 11),
    }
    plan = build_matrix_plan(attention, muon_min_ndim_size=1)
    assert plan.aliases == {"wv.weight": "wk.weight"}
    assert plan.frozen == (("wk.weight",) if frozen else ())
    assert [name for name, _ in plan.groups["muon", 1.0]] == (["wq.weight"] if frozen else ["wk.weight", "wq.weight"])
    # Losing a whole physical key preserves divisibility but breaks the declared count.
    attention.wk.weight = nn.Parameter(attention.wk.weight[:3], requires_grad=not frozen)
    with pytest.raises(ValueError, match="wk head boundaries"):
        qkv_head_blocks(attention)


def _nested_qkv(*, shared: bool):
    from torchtitan.models.common.linear import Linear

    from titaninfra.models.gemma4.model import Gemma4Attention, Gemma4QKVLinear

    # Query width is explicit and differs from hidden size divided by head count.
    return Gemma4Attention.Config(
        dim=20,
        n_heads=6,
        n_kv_heads=2,
        head_dim=4,
        qkv_linear=Gemma4QKVLinear.Config(
            head_dim=4,
            wq=Linear.Config(in_features=20, out_features=24),
            wk=Linear.Config(in_features=20, out_features=8),
            wv=None if shared else Linear.Config(in_features=20, out_features=8),
        ),
        wo=Linear.Config(in_features=24, out_features=20),
    )


@pytest.mark.parametrize("shared", [True, False])
def test_nested_qkv_uses_only_declared_physical_kv_heads(shared):
    spec = _nested_qkv(shared=shared)
    expected = {
        "qkv_linear.wq.weight": HeadBlocks(6, (4,), 20),
        "qkv_linear.wk.weight": HeadBlocks(2, (4,), 20),
    }
    if not shared:
        expected["qkv_linear.wv.weight"] = HeadBlocks(2, (4,), 20)
    assert qkv_head_blocks(spec) == expected
    with torch.device("meta"):
        attention = spec.build()
    legacy = build_matrix_plan(attention, muon_min_ndim_size=1)
    assert qkv_head_blocks(attention) == expected
    for name, head in expected.items():
        assert legacy.matrices[name].matrix_shape == head.shape
    assert legacy.signature() == build_matrix_plan(attention, muon_min_ndim_size=1).signature()
    del attention.qkv_linear.wv
    with pytest.raises(ValueError, match="Incomplete QKV"):
        qkv_head_blocks(attention)


def test_mqa_separate_q_proj_supports_distinct_values_and_rejects_extra_gate_rows():
    layer = nn.Module()
    layer.n_heads, layer.n_kv_heads = 5, 1
    layer.head_dim, layer.v_head_dim = 4, 3
    layer.q_proj = nn.Linear(11, 20)
    layer.k_proj = nn.Linear(11, 4)
    layer.v_proj = nn.Linear(11, 3)
    assert qkv_head_blocks(layer) == {
        "q_proj.weight": HeadBlocks(5, (4,), 11),
        "k_proj.weight": HeadBlocks(1, (4,), 11),
        "v_proj.weight": HeadBlocks(1, (3,), 11),
    }
    layer.q_proj = nn.Linear(11, 40)
    with pytest.raises(ValueError, match="q_proj head boundaries"):
        qkv_head_blocks(layer)
    del layer.head_dim
    with pytest.raises(ValueError, match="head width"):
        qkv_head_blocks(layer)


def test_fused_rows_alone_cannot_establish_query_to_kv_grouping():
    with torch.device("meta"):
        attention = _grouped(2).build()
    attention.qkv_linear.heads_per_kv = 4
    with pytest.raises(ValueError, match="shared KV"):
        qkv_head_blocks(attention)
    del attention.qkv_linear.heads_per_kv
    del attention.qkv_linear.r_dim
    with pytest.raises(ValueError, match="queries per KV head"):
        qkv_head_blocks(attention)


def test_nested_projection_rejects_mismatched_or_missing_global_declarations():
    spec = _nested_qkv(shared=False)
    spec.qkv_linear.head_dim = 2
    with pytest.raises(ValueError, match="axes"):
        qkv_head_blocks(spec)
    with torch.device("meta"):
        attention = _nested_qkv(shared=True).build()
        attention.qkv_linear.wqkv = nn.Linear(20, 40)
        with pytest.raises(ValueError, match="ambiguous"):
            qkv_head_blocks(attention)
        del attention.qkv_linear.wqkv
        key = attention.qkv_linear.wk
        key.weight = nn.Parameter(key.weight[:4], requires_grad=False)
        with pytest.raises(ValueError, match="matrix split"):
            qkv_head_blocks(attention)


def test_declared_heads_never_use_an_incomplete_dtensor_as_a_full_matrix():
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore

    # Global metadata matches the declaration. Each local slice happens to
    # contain a complete key head, but not every key in the projection.
    attention = _nested_qkv(shared=True).build()
    key = attention.qkv_linear.wk
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
    try:
        mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("dp_shard",))
        key.weight = nn.Parameter(DTensor.from_local(torch.ones(4, 20), mesh, [Shard(0)]))
        assert key.weight.shape == (8, 20)
        with pytest.raises(ValueError, match="complete projection"):
            qkv_head_blocks(attention)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("kv", [1, 2, 6])
def test_qkv_plan_fused_direction_and_head_scale_match_unsharded_reference(kv):
    from torchtitan.distributed.flex_shard.dist_muon import _apply_muon_update, _prepare_muon_input

    with torch.device("meta"):
        model = _grouped(kv).build()
    # The projection passes the global size threshold even though one head does not.
    plan = build_qkv_plan(model, muon_min_ndim_size=128)
    name = "qkv_linear.wqkv.weight"
    assert plan.logical_rows == {name: 4}
    shape = (6 + 2 * kv, 4, 24)
    generator = torch.Generator().manual_seed(24)
    weight, grad, momentum = (torch.randn(shape, generator=generator).flatten(0, 1) for _ in range(3))
    expected, expected_buffer = _reference_matrix_update(
        weight.view(shape), grad.view(shape), momentum.view(shape), lr=0.02
    )

    full = _prepare_muon_input(grad, momentum, momentum=0.75, nesterov=True, out=torch.empty_like(weight))
    heads = plan.views(name, full)
    assert heads.shape == shape
    quintic_direction_(heads, steps=2)
    # Write the original physical buffer, using the shape of one head for scaling.
    _apply_muon_update(
        weight,
        full,
        lr=0.02,
        weight_decay=0.25,
        adjust_lr_fn="match_rms_adamw",
        compute_matrix_shape=(plan.logical_rows[name], full.size(1)),
    )
    torch.testing.assert_close(momentum.view(shape), expected_buffer)
    torch.testing.assert_close(weight.view(shape), expected)
    ordinary = torch.randn(24, 24)
    assert plan.views("wo.weight", ordinary) is ordinary


def _separate(heads=6, kv=2, width=4):
    layer = nn.Module()
    layer.n_heads, layer.n_kv_heads, layer.head_dim = heads, kv, width
    layer.wq = nn.Linear(11, heads * width, bias=False)
    layer.wk = nn.Linear(11, kv * width, bias=False)
    layer.wv = nn.Linear(11, kv * width, bias=False)
    return layer


def test_qkv_plan_accumulates_all_visits_and_shared_kv_into_one_update_owner():
    model = nn.Module()
    model.first = _separate()
    model.first.wv.weight = model.first.wk.weight
    model.again = model.first
    plan = build_qkv_plan(model, {r"\.w[kv]\.weight$": 0.5}, muon_min_ndim_size=1)
    key = "first.wk.weight"
    assert plan.heads == {key: HeadBlocks(2, (4,), 11), "first.wq.weight": HeadBlocks(6, (4,), 11)}
    assert plan.matrix.aliases == {
        "first.wv.weight": key,
        "again.wq.weight": "first.wq.weight",
        "again.wk.weight": key,
        "again.wv.weight": key,
    }
    ((owner, weight),) = plan.matrix.groups["muon", 0.5]
    assert owner == key and weight is model.first.wk.weight
    x = torch.arange(11, dtype=torch.float32)
    (model.first.wk(x) + model.first.wv(2 * x) + model.again.wk(3 * x) + model.again.wv(4 * x)).sum().backward()
    torch.testing.assert_close(plan.views(owner, weight.grad), (10 * x).expand(2, 4, 11))
    with pytest.raises(ValueError, match="canonical Muon"):
        plan.views("again.wv.weight", weight.grad)
    with pytest.raises(ValueError, match="Conflicting DistMuon LR"):
        build_qkv_plan(model, {r"^again\.": 0.5}, muon_min_ndim_size=1)


@pytest.mark.parametrize("shared", [True, False])
def test_qkv_plan_filters_frozen_and_adamw_owners_after_validating_all_geometry(shared):
    with torch.device("meta"):
        model = _nested_qkv(shared=shared).build()
    model.qkv_linear.wk.requires_grad_(False)
    plan = build_qkv_plan(model, muon_min_ndim_size=200)
    assert plan.matrix.frozen == ("qkv_linear.wk.weight",)
    assert plan.heads == {"qkv_linear.wq.weight": HeadBlocks(6, (4,), 20)}
    with pytest.raises(ValueError, match="canonical Muon"):
        plan.views("qkv_linear.wk.weight", torch.ones(8, 20))
    if not shared:
        assert "qkv_linear.wv.weight" in dict(plan.matrix.groups["adamw", 1.0])
        with pytest.raises(ValueError, match="canonical Muon"):
            plan.views("qkv_linear.wv.weight", torch.ones(8, 20))
    key = model.qkv_linear.wk
    key.weight = nn.Parameter(key.weight[:4], requires_grad=False)
    with pytest.raises(ValueError, match="matrix split"):
        build_qkv_plan(model, muon_min_ndim_size=200)


def test_qkv_plan_binds_head_axes_separately_from_old_physical_signature():
    first, second = _separate(), _separate(heads=3, kv=1, width=8)
    legacy = build_matrix_plan(first, muon_min_ndim_size=1).signature()
    first_plan = build_qkv_plan(first, muon_min_ndim_size=1)
    second_plan = build_qkv_plan(second, muon_min_ndim_size=1)
    assert legacy == first_plan.matrix.signature() == second_plan.matrix.signature()
    assert first_plan.signature() != second_plan.signature()
    assert legacy == build_matrix_plan(first, muon_min_ndim_size=1).signature()
    second.wk.weight = first.wk.weight
    with pytest.raises(ValueError, match="Conflicting shared head boundaries"):
        build_qkv_plan(nn.ModuleList([first, second]), muon_min_ndim_size=1)


@pytest.mark.parametrize("head_first", [True, False])
def test_qkv_plan_rejects_alias_between_head_and_whole_matrix_in_either_order(head_first):
    layer = _separate()
    other = nn.Linear(11, 24, bias=False)
    other.weight = layer.wq.weight
    model = nn.ModuleList([layer, other] if head_first else [other, layer])
    with pytest.raises(ValueError, match="Conflicting shared head boundaries"):
        build_qkv_plan(model, muon_min_ndim_size=1)


def test_qkv_plan_rejects_partial_local_views_and_missing_declarations():
    model = _separate()
    plan = build_qkv_plan(model, muon_min_ndim_size=1)
    full = torch.randn(8, 11)
    for incomplete in (full[:4], full[:, :-1], full.mT, full.view(2, 4, 11)):
        with pytest.raises(ValueError, match="complete local matrix"):
            plan.views("wk.weight", incomplete)
    del model.n_heads
    with pytest.raises(ValueError, match="head count"):
        build_qkv_plan(model, muon_min_ndim_size=1)
    with pytest.raises(ValueError, match="declared QKV"):
        build_qkv_plan(nn.Linear(8, 24), muon_min_ndim_size=1)


def test_k3_rejects_contradictory_recurrence_or_query_roles_even_with_complete_matrix_shapes():
    _, spec = _k3_config_and_spec()
    with torch.device("meta"):
        kda = spec.layers[0].attention.build()
        mla = spec.layers[3].attention.build()
    kda.inner_attention.head_dim //= 2
    with pytest.raises(ValueError, match="KDA recurrence"):
        declared_head_blocks(kda)
    mla.wq = mla.wq_b
    with pytest.raises(ValueError, match="Ambiguous direct and latent"):
        declared_head_blocks(mla)


def test_v4_same_physical_indexer_rows_cannot_change_head_partition_after_binding():
    from titaninfra.models.deepseek_v4.config_registry import model_registry

    with torch.device("meta"):
        model = model_registry("torchtitan_debugmodel").build()
    bound = _v4_config(matrix_signature=build_v4_plan(model).signature())
    indexer = next(layer.attention.indexer for layer in model.layers.values() if hasattr(layer.attention, "indexer"))
    rows = indexer.wq_b.weight.size(0)
    indexer.num_index_heads //= 2
    indexer.head_dim *= 2
    assert rows == indexer.num_index_heads * indexer.head_dim
    with pytest.raises(ValueError, match="projection ownership changed|indexer"):
        bound.build(model_parts=[model])


def test_v4_single_expert_up_gradient_leaves_gate_siblings_and_frozen_router_untouched():
    model = _small()
    feed_forward = model.layers[0].feed_forward
    router = feed_forward.router.gate.weight.requires_grad_(False)
    route_before = router.detach().clone()
    w13 = feed_forward.routed_experts.w13.weight
    prior = w13.detach().clone()
    plan = build_v4_plan(model)
    optimizer = _v4_config(matrix_signature=plan.signature(), muon_weight_decay=0.0).build(model_parts=[model])
    for parameter in model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    # A stale nonzero gradient still cannot transfer ownership of a frozen parameter.
    router.grad.fill_(1)
    w13.grad[1, 1].fill_(1)
    optimizer.step()
    assert torch.equal(router, route_before)
    assert (w13 != prior).any(dim=(-1, -2)).tolist() == [[False, False], [False, True], [False, False]]
    flat = optimizer.state_dict()
    assert not any("router.gate" in name or "tid2eid" in name for name in flat)
    assert torch.equal(flat["state.layers.0.feed_forward.routed_experts.w13.weight.momentum_buffer"], w13.grad)
    adam = {
        "tok_embeddings.weight",
        "norm.weight",
        "lm_head.weight",
        "hc_head_base",
        "hc_head_scale",
        "layers.0.hc_attn_base",
        "layers.0.hc_attn_scale",
        "layers.0.hc_ffn_base",
        "layers.0.hc_ffn_scale",
    }
    groups = {item["optimizer"]: set(item["members"]) for item in optimizer.dist_muon_first_update}
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert groups == {"AdamW": adam, "DistMuon": trainable - adam}
