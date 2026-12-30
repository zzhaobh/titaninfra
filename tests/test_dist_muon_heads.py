"""Logical attention axes, independent of the storage split and the optimizer selection."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torchtitan.distributed.flex_shard import BlockShard, Owned
from torchtitan.distributed.flex_shard.dist_muon import _matrix_batch_views_from_shape
from torchtitan.models.common.attention import FlexInnerAttention, GQAttention, QKVLinear
from torchtitan.models.common.linear import Linear

from tests.test_dist_muon_config import _k3_config_and_spec
from titaninfra.optimizers._dist_muon_heads import HeadBlocks, declared_head_blocks
from titaninfra.optimizers._dist_muon_v4 import build_v4_plan
from titaninfra.optimizers.dist_muon import build_kimi_k3_dist_muon_layout, matrix_group
from titaninfra.optimizers.dist_muon_core import quintic_direction_


def _grouped(kv):
    return GQAttention.Config(
        dim=24,
        n_heads=6,
        n_kv_heads=kv,
        head_dim=None,
        rope=None,
        inner_attention=FlexInnerAttention.Config(),
        qkv_linear=QKVLinear.Config(
            n_heads=6,
            n_kv_heads=kv,
            head_dim=4,
            wqkv=Linear.Config(in_features=24, out_features=4 * (6 + 2 * kv)),
        ),
        wo=Linear.Config(in_features=24, out_features=24),
    )


@pytest.mark.parametrize("kv", [1, 2, 3, 6])
def test_fused_gqa_views_have_one_physical_key_and_value_per_group(kv):
    spec = _grouped(kv)
    with torch.device("meta"):
        built = spec.build()
    blocks = declared_head_blocks(spec)
    assert blocks == declared_head_blocks(built)
    packed = blocks["qkv_linear.wqkv.weight"]
    # Give every Q, K and V a unique tag before following TorchTitan's
    # [kv_group, q_heads_per_group + 2, head_dim, hidden] storage order.
    queries = torch.arange(6).reshape(kv, -1)
    keys = 10 + torch.arange(kv).view(kv, 1)
    values = 20 + torch.arange(kv).view(kv, 1)
    tags = torch.cat((queries, keys, values), dim=1)
    weight = tags.reshape(-1, 1, 1).expand(-1, 4, 24).clone().view(packed.shape)
    (views,) = packed.views(weight)
    assert views.shape == (6 + 2 * kv, 4, 24)
    assert torch.equal(views[:, 0, 0], tags.flatten())
    # An update to a single K head must not touch any V or repeated query.
    views[6 // kv].fill_(-1)
    tags[0, 6 // kv] = -1
    assert torch.equal(weight.view(kv, -1, 4, 24), tags[..., None, None].expand(-1, -1, 4, 24))


def test_fused_gqa_rejects_conflicting_declarations_even_when_total_rows_match():
    spec = _grouped(2)
    spec.qkv_linear.n_heads, spec.qkv_linear.n_kv_heads = 8, 1
    with pytest.raises(ValueError, match="shared KV"):
        declared_head_blocks(spec)
    spec = _grouped(2)
    spec.qkv_linear.wqkv.num_linears = 2
    with pytest.raises(ValueError, match="head boundaries"):
        declared_head_blocks(spec)
    spec = _grouped(2)
    spec.n_kv_heads = 4
    with pytest.raises(ValueError, match="head counts"):
        declared_head_blocks(spec)


def test_direct_mla_query_and_shared_key_are_not_repeated_per_query_head():
    attention = nn.Module()
    attention.n_heads = 5
    attention.qk_nope_head_dim, attention.qk_rope_head_dim = 4, 2
    attention.kv_lora_rank, attention.v_head_dim = 7, 3
    attention.wq = nn.Linear(11, 30, bias=False)
    attention.wkv_a = nn.Linear(11, 9, bias=False)
    attention.inner_attention = nn.Module()
    attention.inner_attention.packed_kv_head_dim = 7
    attention.inner_attention.wkv_b = nn.Linear(7, 35, bias=False)
    assert declared_head_blocks(attention) == {
        "wq.weight": HeadBlocks(5, (4, 2), 11),
        "wkv_a.weight": HeadBlocks(1, (7, 2), 11),
        "inner_attention.wkv_b.weight": HeadBlocks(5, (4, 3), 7),
    }
    attention.inner_attention.packed_kv_head_dim = 8
    with pytest.raises(ValueError, match="packed MLA"):
        declared_head_blocks(attention)


def test_incompatible_shared_query_and_latent_partitions_fail_before_an_update():
    attention = nn.Module()
    attention.n_heads = 2
    attention.qk_nope_head_dim, attention.qk_rope_head_dim = 2, 1
    attention.kv_lora_rank, attention.v_head_dim = 5, 2
    attention.wq_b = attention.wkv_a = nn.Linear(4, 6, bias=False)
    with pytest.raises(ValueError, match="incompatible head boundaries"):
        declared_head_blocks(attention)


@pytest.mark.parametrize("ranks", [2, 4, 12])
def test_uneven_heterogeneous_packed_heads_match_unsharded_direction(ranks):
    # Five logical heads. A storage split into two equal halves bisects
    # the third 8-row matrix. A compute split instead preserves all blocks.
    layout = HeadBlocks(5, (8, 4), 6)
    before = torch.randn(layout.shape, generator=torch.Generator().manual_seed(18))
    expected = before.clone()
    for head in expected.view(5, 12, 6):
        for block in (head[:8], head[8:]):
            quintic_direction_(block.unsqueeze(0), steps=3)

    sharding = layout.block_shard()
    count = sharding.num_blocks(before.shape[0])
    assert count == 10
    # Emulate FlexShard's contiguous compute partitions, including empty ranks.
    stride = (count + ranks - 1) // ranks
    result = []
    for rank in range(ranks):
        lo = sharding.block_start(min(count, rank * stride))
        hi = sharding.block_start(min(count, (rank + 1) * stride))
        local = before[lo:hi].clone()
        views = _matrix_batch_views_from_shape(local.shape, matrix_row_sizes=sharding.block_sizes, logical_row_start=lo)
        for view in views:
            quintic_direction_(view.view_as_matrix_batch(local), steps=3)
        result.append(local)
    torch.testing.assert_close(torch.cat(result), expected, atol=0, rtol=0)
    with pytest.raises(ValueError, match="complete"):
        layout.views(before[:30])


def test_v4_frozen_query_has_geometry_but_no_update_owner_or_alias():
    from tests.test_dist_muon_v4 import _small

    model = _small()
    query = model.layers[0].attention.wq_b
    query.weight.requires_grad_(False)
    plan = build_v4_plan(model)
    q = "layers.0.attention.wq_b.weight"
    assert declared_head_blocks(model.layers[0].attention)["wq_b.weight"] == HeadBlocks(3, (2,), 4)
    assert q in plan.matrix.frozen and q not in plan.matrix.matrices and q not in plan.logical_rows
    assert "layers.0.attention.wkv.weight" in plan.logical_rows


def test_k3_config_and_live_stage_keep_the_existing_block_map_and_group_order():
    model, spec = _k3_config_and_spec()
    pattern, layouts, buckets = build_kimi_k3_dist_muon_layout(spec, model.to_torchtitan_parallelism_config())
    roles = {
        0: {
            "q_proj": (128,),
            "k_proj": (128,),
            "v_proj": (128,),
            "forget_a": None,
            "forget_b": (128,),
            "output_gate": (128,),
            "output_proj": None,
        },
        3: {
            "wq_a": None,
            "wq_b": (128, 64),
            "wkv_a": (512, 64),
            "inner_attention.wkv_b": (128, 128),
            "gate": (128,),
            "wo": None,
        },
    }
    for i, entries in roles.items():
        prefix = f"layers.{i}.attention."
        expected = [f"{prefix}{key}.weight" for key in entries]
        assert [key for key in layouts if key.startswith(prefix)] == expected
        assert [key for bucket in buckets for key in bucket.patterns if key.startswith(prefix)] == expected
        with torch.device("meta"):
            live = spec.layers[i].attention.build()
        assert declared_head_blocks(spec.layers[i].attention) == declared_head_blocks(live)
        for key, sizes in entries.items():
            placement = Owned() if sizes is None else BlockShard(dim=0, block_sizes=sizes)
            layout = layouts[f"{prefix}{key}.weight"]
            assert dict(layout.shardings_by_mesh_axis) == {"dp_shard": placement, "dp_shard_cp": placement}
            assert layout.compute_dtype is torch.bfloat16
    assert pattern.startswith(r"^layers\.\d+\.")


@pytest.mark.parametrize(("index", "name", "period"), [(0, "q_proj", 128), (3, "wq_b", 192)])
def test_k3_rejects_one_whole_missing_head_without_claiming_any_parameter(index, name, period):
    model, spec = _k3_config_and_spec()
    pattern, layouts, _ = build_kimi_k3_dist_muon_layout(spec, model.to_torchtitan_parallelism_config())
    cfg = SimpleNamespace(pattern=pattern, compute_sharding_by_fqn=layouts)
    with torch.device("meta"):
        part = nn.Module()
        part.layers = nn.ModuleDict({str(index): spec.layers[index].build()})
    projection = getattr(part.layers[str(index)].attention, name)
    projection.weight = nn.Parameter(projection.weight[:-period])
    claimed = {"prior"}
    with pytest.raises(ValueError, match="head boundaries"):
        matrix_group(part, cfg, claimed)
    assert claimed == {"prior"}


def test_k3_rejects_reordered_blocks_even_when_the_row_total_is_unchanged():
    model, spec = _k3_config_and_spec()
    pattern, layouts, _ = build_kimi_k3_dist_muon_layout(spec, model.to_torchtitan_parallelism_config())
    key = "layers.3.attention.wq_b.weight"
    swapped = BlockShard(dim=0, block_sizes=(64, 128))
    layouts[key] = replace(layouts[key], shardings_by_mesh_axis={"dp_shard": swapped, "dp_shard_cp": swapped})
    with torch.device("meta"):
        part = nn.Module()
        part.layers = nn.ModuleDict({"3": spec.layers[3].build()})
    with pytest.raises(ValueError, match="head boundaries"):
        matrix_group(part, SimpleNamespace(pattern=pattern, compute_sharding_by_fqn=layouts), set())
