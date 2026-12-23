"""The fixed Mini inventory validates metadata without building an optimizer."""

import pytest
import torch

pytest.importorskip("torchtitan")

from torchtitan.config.parallelism import ParallelismConfig

from titaninfra.models.inkling2_loop.flavors import model_registry
from titaninfra.models.inkling2_loop.training import layer_lr_overrides
from titaninfra.optimizers.inkling2_dist_muon_preflight import (
    _MESH,
    _inventory,
    build_inkling2_dist_muon_inventory,
)


def test_inkling2_dist_muon_inventory_counts_and_layouts():
    report = build_inkling2_dist_muon_inventory()
    assert report["scope"] == "text_only_meta_inventory"
    assert report["storage_layout_verified"] is False
    assert report["native_optimizer_verified"] is False
    assert report["optimizer_switch_enabled"] is False
    assert report["physical_loop_layers"] == list(range(6, 18))
    rows = {row["fqn"]: row for row in report["parameters"]}
    assert len(rows) == len(report["parameters"])
    counts = report["parameter_counts_by_role"]
    assert counts["dist_muon_dense_candidate"] == 184
    assert counts["dist_muon_routed_expert_candidate"] == 48
    assert counts["adamw_pending_small_matrix_storage_validation"] == 4
    assert counts["adamw_vision_inactive_for_text_only"] > 0
    assert sum(counts.values()) == len(rows)
    w13 = rows["layers.6.feed_forward.routed_experts.w13.weight"]
    assert w13["shape"] == [128, 2, 1152, 2304]
    assert w13["candidate_layout"]["expected_local_storage_shape"] == [32, 2, 1152, 2304]
    assert w13["candidate_layout"]["matrix_shape"] == [1152, 2304]
    assert w13["candidate_layout"]["shard_order_dim_0"] == ["ep", "edp_shard"]
    w2 = rows["layers.6.feed_forward.routed_experts.w2.weight"]
    assert w2["candidate_layout"]["expected_local_storage_shape"] == [32, 2304, 1152]
    assert w13["layer_lr_multiplier"] == w2["layer_lr_multiplier"] == 0.5
    dense = rows["layers.5.attention.wq.weight"]
    assert dense["candidate_layout"]["compute"]["dp_shard"] == "Owned()"
    assert dense["candidate_layout"]["expected_local_storage_shape"] == [768, 2304]
    for layer in (5, 11, 17, 23):
        for kind in ("k", "v"):
            conv = rows[f"layers.{layer}.attention.{kind}_conv_weight"]
            assert conv["role"] == "dist_muon_dense_candidate"
            assert conv["candidate_layout"]["expected_local_storage_shape"] == [1, 1024]

    for name in (
        "layers.6.feed_forward.router.gate.weight",
        "layers.6.attention.wgate.weight",
        "layers.6.message_gates.q.down_proj.weight",
        "layers.5.attn_query",
        "vision_encoder.layers.6.attn.wq.weight",
        "tok_embeddings.weight",
        "lm_head.weight",
        "message_query",
    ):
        assert rows[name]["candidate_layout"] is None
    assert rows["layers.6.feed_forward.router.gate.weight"]["layer_lr_multiplier"] == 0.5
    assert rows["vision_encoder.layers.6.attn.wq.weight"]["layer_lr_multiplier"] == 1.0
    assert rows["layers.5.attn_query"]["legacy_optimizer"] == "Muon"
    assert {int(name.split(".")[1]) for name, row in rows.items() if row["layer_lr_multiplier"] == 0.5} == set(
        range(6, 18)
    )


def test_inkling2_dist_muon_ep8_meta_inventory_preserves_matrix_boundaries():
    report = build_inkling2_dist_muon_inventory(ep=8)
    assert report["parallelism"] == {
        **_MESH,
        "data_parallel_replicate_degree": 1,
        "data_parallel_shard_degree": 8,
        "expert_parallel_degree": 8,
    }
    assert not any(
        report[key]
        for key in (
            "storage_layout_verified",
            "native_optimizer_verified",
            "optimizer_switch_enabled",
        )
    )
    assert report["isolated_runtime_evidence"]["ep8_expert"]["source"] == "W145"
    uneven_evidence = report["isolated_runtime_evidence"]["ep8_uneven_dense"]
    assert uneven_evidence["tested_fqns"] == [
        "layers.5.attention.k_conv_weight",
        "layers.5.attention.v_conv_weight",
    ]
    assert uneven_evidence["continuous_restore_mismatches"] == 0
    rows = {row["fqn"]: row for row in report["parameters"]}
    counts = report["parameter_counts_by_role"]
    assert counts["dist_muon_dense_candidate"] == 176
    assert counts["dist_muon_ep8_uneven_dense_owned_candidate"] == 8
    assert counts["adamw_pending_small_matrix_storage_validation"] == 4
    expert = "layers.6.feed_forward.routed_experts."
    for projection, local_shape in (
        ("w13", [16, 2, 1152, 2304]),
        ("w2", [16, 2304, 1152]),
    ):
        layout = rows[f"{expert}{projection}.weight"]["candidate_layout"]
        assert layout["expected_local_storage_shape"] == local_shape
        assert layout["matrix_shape"] == local_shape[-2:]
        assert layout["compute"] == {"edp_shard": "Replicate()", "ep": "Shard(0)"}
        assert layout["mesh_degrees"] == {"edp_shard": 1, "ep": 8}
        assert layout["shard_order_dim_0"] == ["ep"]
    dense = rows["layers.5.attention.wq.weight"]["candidate_layout"]
    assert dense["storage"] == {"dp_shard": "Shard(0)"}
    assert dense["expected_local_storage_shape"] == [384, 2304]
    assert dense["compute"] == {"dp_shard": "Owned()"}
    assert dense["matrix_shape"] == [3072, 2304]
    conv_names = {f"layers.{layer}.attention.{kind}_conv_weight" for layer in (5, 11, 17, 23) for kind in ("k", "v")}
    assert len(conv_names) == 8
    for name in conv_names:
        conv = rows[name]
        layout = conv["candidate_layout"]
        assert conv["shape"] == [4, 1024]
        assert conv["role"] == "dist_muon_ep8_uneven_dense_owned_candidate"
        assert conv["legacy_optimizer"] == "Muon"
        assert layout["storage"] == {"dp_shard": "Shard(0)"}
        assert layout["compute"] == {"dp_shard": "Owned()"}
        assert layout["global_matrix_shape"] == [4, 1024]
        assert layout["owned_compute"] == {
            "owner_policy": "one rank selected by the runtime Owned() plan receives the complete matrix",
            "whole_matrix_shape": [4, 1024],
            "newton_schulz_scope": "whole matrix on the unique owner; never per storage shard",
            "w183_isolated_probe_owner_rank": 0,
        }
        assert layout["local_storage_by_ep_rank"] == {
            "ranks_0_to_3": {"shape": [1, 1024], "offsets": [[0, 0], [1, 0], [2, 0], [3, 0]]},
            "ranks_4_to_7": {"shape": [0, 1024], "offset": [4, 0]},
        }
        assert layout["evidence"]["w183_probe_fqns"] == [
            "layers.5.attention.k_conv_weight",
            "layers.5.attention.v_conv_weight",
        ]

    # Preserve the four existing deferred small-matrix rows and their legacy
    # optimizer ownership; they remain outside this EP8 uneven-storage change.
    small = [row for row in rows.values() if row["role"] == "adamw_pending_small_matrix_storage_validation"]
    assert len(small) == 4
    assert all(row["candidate_layout"] is None for row in small)


@pytest.mark.parametrize("ep", [2, 16, True, 8.0])
def test_inkling2_dist_muon_inventory_rejects_unknown_topologies(ep):
    with pytest.raises(ValueError, match="only EP4 and EP8"):
        build_inkling2_dist_muon_inventory(ep=ep)


@pytest.fixture
def mini_meta():
    config = model_registry("Mini", parallelism=ParallelismConfig(**_MESH))
    with torch.device("meta"):
        return config.build()


@pytest.mark.parametrize("shape", [(128, 1, 1152, 2304), (128, 2, 576, 2304), (16, 2, 1152, 2304)])
def test_ep8_preflight_rejects_partial_w13_as_model_inventory(mini_meta, shape):
    fqn = "layers.6.feed_forward.routed_experts.w13"
    projection = mini_meta.get_submodule(fqn)
    projection.register_parameter("weight", torch.nn.Parameter(torch.empty(shape, device="meta")))
    with pytest.raises(ValueError, match=r"unrecognized Mini parameter or shape: .*routed_experts\.w13\.weight"):
        _inventory(mini_meta, layer_lr_overrides("Mini"), ep=8)


@pytest.mark.parametrize(
    ("fault", "expected_error"),
    [
        ("shape", r"unrecognized Mini parameter or shape: layers\.6\.attention\.wq\.weight"),
        ("unknown", r"unrecognized Mini parameter or shape: layers\.6\.attention\.unverified"),
        ("missing", r"incomplete Mini inventory: missing text parameters .*layers\.6\.attention\.wq\.weight"),
        ("alias", r"duplicate physical parameter or FQN in Mini inventory: layers\.7\.attention\.wq\.weight"),
        ("overlap", "unexpected physical-layer LR assignment"),
        ("frozen", r"requires an unsharded trainable meta parameter: layers\.6\.attention\.wq\.weight"),
    ],
)
def test_inkling2_dist_muon_inventory_fails_closed(mini_meta, fault, expected_error):
    # Own a fresh meta module per case so parameter registration changes cannot
    # leak through pytest monkeypatch restoration of the dynamic weight attribute.
    fqn = "layers.6.attention.wq.weight"
    peer_fqn = "layers.7.attention.wq.weight"
    named = dict(mini_meta.named_parameters())
    weight, peer = named[fqn], named[peer_fqn]
    assert weight is not peer
    assert weight.is_meta and weight.requires_grad and tuple(weight.shape) == (3072, 2304)
    projection = mini_meta.get_submodule(fqn.removesuffix(".weight"))
    assert projection._parameters["weight"] is weight
    rules = layer_lr_overrides("Mini")
    if fault == "shape":
        projection.register_parameter("weight", torch.nn.Parameter(torch.empty((1, 1), device="meta")))
    elif fault == "unknown":
        attention = mini_meta.get_submodule("layers.6.attention")
        attention.register_parameter("unverified", torch.nn.Parameter(torch.empty(4, device="meta")))
    elif fault == "missing":
        projection.register_parameter("weight", None)
    elif fault == "alias":
        projection.register_parameter("weight", peer)
    elif fault == "overlap":
        rules = {**rules, r"^layers\.6\.": 0.5}
    elif fault == "frozen":
        projection.register_parameter("weight", torch.nn.Parameter(weight.detach(), requires_grad=False))
    with pytest.raises(ValueError, match=expected_error):
        _inventory(mini_meta, rules)
