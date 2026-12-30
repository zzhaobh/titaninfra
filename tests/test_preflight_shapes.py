"""CPU-only geometry fixtures. No weights or distributed runtime are needed."""

import json
from collections import Counter
from dataclasses import FrozenInstanceError, asdict
from itertools import product
from math import prod

import pytest

from tests.conftest import make_test_model_config
from titaninfra.config import LoRAConfig
from titaninfra.planning import shapes

_MINI = "inkling2_loop/Mini"
_DEBUG = "inkling2_loop/debugmodel"
_W13 = "layers.0.feed_forward.routed_experts.w13.weight"
_W2 = "layers.0.feed_forward.routed_experts.w2.weight"


def _trace(name, shard, **kwargs):
    return shapes.inspect_shapes(make_test_model_config(name=name, **kwargs), dp_shard=shard)


def _by_name(report):
    return {name: layout for layout in report.layouts for name in layout.names}


@pytest.mark.parametrize("rl", [False, True])
def test_v4_mtp_alias_matches_direct_geometry_and_preflight(rl):
    from tests.test_preflight_mtp import _ordinary, _policy
    from titaninfra.config import ClusterConfig, preflight

    name = "deepseek_v4/16B-csa"
    recipe = {"rl": _policy(name)} if rl else _ordinary(name)
    model = recipe["rl"].model if rl else recipe["model"]
    direct = shapes.inspect_shapes(
        model, dp_shard=2 if rl else 1, layouts=False, train=recipe.get("train"), rl=recipe.get("rl")
    )
    planned = preflight(cluster=ClusterConfig(gpus_per_node=3 if rl else 1), **recipe).require_valid().shapes
    assert planned == direct
    assert (direct.num_layers, direct.effective_layers, direct.hidden_size, direct.num_heads) == (27, 28, 2048, 16)
    assert (direct.head_dim, direct.num_experts, direct.top_k) == (512, 64, 6)


@pytest.mark.parametrize("flavor", ["16B-unknown", "16B-csa-extra", "debugmodel-p3-other", "Pro-csa"])
def test_unknown_v4_mtp_suffix_never_inherits_predictors(flavor):
    from tests.test_preflight_mtp import _ordinary
    from titaninfra.config import ClusterConfig, preflight

    recipe = _ordinary(f"deepseek_v4/{flavor}")
    with pytest.raises(ValueError, match=flavor):
        shapes.inspect_shapes(dp_shard=1, layouts=False, **recipe)
    with pytest.raises(ValueError, match=flavor):
        preflight(cluster=ClusterConfig(gpus_per_node=1), **recipe).require_valid()


@pytest.mark.parametrize("rl", [False, True])
def test_v4_mtp_rejects_a_lost_prediction_layer_after_transforms(monkeypatch, rl):
    from dataclasses import replace

    from tests.test_preflight_mtp import _ordinary, _policy
    from titaninfra.engine import pretrain

    name = "deepseek_v4/debugmodel-p3"
    recipe = {"rl": _policy(name)} if rl else _ordinary(name)
    model = recipe["rl"].model if rl else recipe["model"]
    transform = pretrain._with_prediction_layers

    def lose_one_layer(spec, config, mtp):
        if mtp is None:
            return transform(spec, config, mtp)
        transformed = transform(replace(spec, num_nextn_predict_layers=2), config, mtp)
        assert len(transformed.mtp_layers) == 2
        return replace(transformed, mtp_layers=transformed.mtp_layers[:1])

    monkeypatch.setattr(pretrain, "_with_prediction_layers", lose_one_layer)
    with pytest.raises(ValueError, match="Expected 2 prediction layers"):
        shapes.inspect_shapes(
            model, dp_shard=2 if rl else 1, layouts=True, train=recipe.get("train"), rl=recipe.get("rl")
        )


def test_mini_counts_every_physical_weight_once_and_reuses_the_dist_muon_inventory():
    model = make_test_model_config(name=_MINI, ep=8, ep_backend="deepep")
    before = model.model_dump_json()
    report = shapes.inspect_shapes(model, dp_shard=8)
    assert report.pending == ()
    assert (report.num_layers, report.effective_layers) == (24, 48)
    assert (report.hidden_size, report.num_heads, report.num_kv_heads, report.head_dim) == (2304, 24, 8, 128)
    assert (report.num_experts, report.experts_per_rank, report.top_k) == (128, 16, 8)
    assert not report.tied_embeddings and not report.aliases
    assert report.global_parameters == sum(report.local_parameters) == 26_386_412_544
    assert report.global_vision_parameters == sum(report.local_vision_parameters) == 318_256_128
    rows = _by_name(report)
    assert len(rows) == sum(len(layout.names) for layout in report.layouts) == 669 + 422
    assert rows["vision_encoder.merger.linear_fc2.weight"].shape == (2304, 4096)
    inventory = shapes.mini_language_inventory()
    assert len(inventory) == 669
    assert all(rows[name].shape == shape for name, (shape, _) in inventory.items())
    assert Counter(role for _, role in inventory.values()) == {
        "dist_muon_dense_candidate": 184,
        "dist_muon_routed_expert_candidate": 48,
        "adamw_pending_small_matrix_storage_validation": 4,
        "adamw_existing": 433,
    }
    assert model.model_dump_json() == before and model.dp_shard == -1
    assert json.dumps(asdict(report)) == json.dumps(asdict(shapes.inspect_shapes(model, dp_shard=8)))
    with pytest.raises(FrozenInstanceError):
        report.num_layers = 1


def test_storage_tails_and_empty_ranks_keep_the_whole_newton_schulz_matrix():
    rows = _by_name(_trace(_MINI, 8, ep=8))
    assert rows["tok_embeddings.weight"].shape == (201024, 2304)
    head = rows["lm_head.weight"]
    assert head.shape == (200058, 2304)
    assert head.first_axis[-1] == (175056, 200058)
    assert head.local_shape(7) == (25002, 2304)
    for projection in ("k", "v"):
        conv = rows[f"layers.5.attention.{projection}_conv_weight"]
        assert conv.first_axis == ((0, 1), (1, 2), (2, 3), (3, 4)) + ((4, 4),) * 4
        assert conv.local_shape(0) == (1, 1024) and conv.local_shape(7) == (0, 1024)
        assert conv.muon_matrix_shape == conv.shape == (4, 1024)
    assert rows["layers.5.attn_query"].muon_matrix_shape == ()
    assert rows[_W13].local_shape(0) == (16, 2, 1152, 2304)
    assert rows[_W13].muon_matrix_shape == (1152, 2304)
    assert rows[_W2].local_shape(0) == (16, 2304, 1152)
    assert rows[_W2].muon_matrix_shape == (2304, 1152)


@pytest.mark.parametrize("shard", [4, 8, 16, 24, 32])
def test_expert_parallel_then_edp_slices_inside_each_expert_group(shard):
    ep = min(8, shard)
    report = _trace(_MINI, shard, ep=ep, dp_replicate=2)
    assert len(report.local_parameters) == shard
    assert sum(report.local_parameters) == report.global_parameters
    w13 = _by_name(report)[_W13]
    assert sorted(i for start, end in w13.first_axis for i in range(start, end)) == list(range(128))
    for rank, (start, end) in enumerate(w13.first_axis):
        own = rank % ep * (128 // ep)
        assert own <= start <= end <= own + 128 // ep
    if shard == 24:
        assert w13.first_axis[::8] == ((0, 6), (6, 12), (12, 16))


@pytest.mark.parametrize("shard,ep", [(1, 1), (3, 1), (4, 2), (6, 2)])
def test_reconstruct_debug_weights_including_expert_row_fallback(shard, ep):
    report = _trace(_DEBUG, shard, ep=ep)
    assert sum(report.local_parameters) == report.global_parameters == 954_944
    for layout in report.layouts:
        assert sum(prod(layout.local_shape(rank)) for rank in range(shard)) == prod(layout.shape)
    for name in (_W13, _W2):
        layout = _by_name(report)[name]
        assert bool(layout.matrix_rows) == (shard > 4)
        covered = []
        for rank, experts in enumerate(layout.first_axis):
            rows = layout.matrix_rows[rank] if layout.matrix_rows else (0, layout.shape[-2])
            covered.extend(product(range(*experts), range(*rows)))
        assert sorted(covered) == list(product(range(4), range(layout.shape[-2])))


def test_tied_qwen_embeddings_have_one_physical_allocation_and_stacked_gate_up_rows():
    report = _trace("qwen3/0.6B_titaninfra", 5)
    rows = _by_name(report)
    assert report.tied_embeddings and report.aliases == (("lm_head.weight", "tok_embeddings.weight"),)
    assert "lm_head.weight" not in rows
    assert report.global_parameters == sum(report.local_parameters) == 596_049_920
    assert report.global_vision_parameters == 0
    assert rows["layers.0.attention.qkv_linear.wqkv.weight"].shape == (4096, 1024)
    assert rows["layers.0.feed_forward.w13.weight"].local_shape(4) == (2, 612, 1024)


def test_qwen3_moe_keeps_both_vocab_weights_and_separates_ep_from_top_k():
    report = _trace("qwen3/30B-A3B", 8, ep=4, moe_top_k=6)
    rows = _by_name(report)
    assert not report.tied_embeddings and not report.aliases
    assert rows["lm_head.weight"].shape == rows["tok_embeddings.weight"].shape == (151936, 2048)
    assert report.global_parameters == sum(report.local_parameters) == 30_532_122_624
    assert (report.experts_per_rank, report.top_k) == (32, 6)
    assert rows[_W13].local_shape(0) == (16, 2, 768, 2048)
    assert not rows[_W13].muon_matrix_shape


def test_geometry_checks_do_not_materialize_inventories(monkeypatch):
    monkeypatch.setattr(shapes, "_inkling_language", lambda *_: pytest.fail("inventory requested"))
    report = shapes.inspect_shapes(make_test_model_config(name=_MINI, ep=4), dp_shard=8, layouts=False)
    assert report.num_experts == 128 and report.experts_per_rank == 32
    assert not report.pending and not report.layouts and report.global_parameters is None


@pytest.mark.parametrize(
    "name,shard,options,reason",
    [
        (_MINI, 12, {"ep": 8}, r"model.dp_shard=12.*model.ep=8"),
        (_MINI, -1, {}, r"model.dp_shard=-1.*positive"),
        (_MINI, 8, {"dp_shard": 4}, r"model.dp_shard=4.*exact quotient"),
        (_MINI, 8, {"moe_top_k": 129}, r"model.moe_top_k=129.*num_experts=128"),
        (_DEBUG, 8, {"ep": 8}, r"model.ep=8.*4 experts"),
        (_DEBUG, 4, {"ep": 2, "ep_backend": "deepep"}, r"model.ep_backend='deepep'.*256.*hidden_dim=64"),
        ("qwen3/0.6B", 2, {"pp": 2, "num_pp_microbatches": 2}, r"model.pp=1.*tied"),
        ("qwen3/30B-A3B", 1, {"tp": 8, "ep": 8}, r"model.tp=8.*num_kv_heads=4"),
        ("qwen3/30B-A3B", 2, {"tp": 2}, r"model.ep=1.*model.tp=2"),
        ("qwen3_5/35B-A3B", 2, {"tp": 4, "ep": 4}, r"model.tp=4.*num_kv_heads=2"),
        ("kimi_k2_7/Kimi-VL-A3B", 1, {"tp": 3, "ep": 3}, r"model.tp=3.*num_heads=16"),
        ("kimi_k2_7/Kimi-VL-A3B", 3, {"ep": 3}, r"model.ep=3.*num_experts=64"),
    ],
)
def test_conflicts_are_rejected_even_with_layouts_disabled(name, shard, options, reason):
    model = make_test_model_config(name=name, **options)
    with pytest.raises(ValueError, match=reason):
        shapes.inspect_shapes(model, dp_shard=shard, layouts=False)


def test_unknown_layouts_never_become_zero_cost_estimates():
    kimi = _trace("kimi_k2_7/Kimi-VL-A3B", 4, tp=2, ep=8)
    assert (kimi.num_heads, kimi.num_kv_heads, kimi.experts_per_rank) == (16, None, 8)
    qwen = _trace("qwen3/30B-A3B", 4, tp=2, ep=4)
    assert (qwen.num_heads, qwen.num_kv_heads, qwen.experts_per_rank) == (32, 4, 32)
    lora = _trace(_MINI, 4, lora=LoRAConfig(rank=8))
    unknown = _trace("unknown/not_a_registered_flavor", 1)
    for report in (kimi, qwen, lora, unknown):
        assert report.pending and not report.layouts
        assert report.global_parameters is None and not report.local_parameters
