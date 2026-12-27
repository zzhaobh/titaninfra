"""A model can have known dimensions without supporting a particular adapter."""

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ClusterConfig, preflight
from titaninfra.config._decoder import decoder_shape, dist_muon_layout, grain_expert_layout, region_layout
from titaninfra.config._regions import apply_model_regions
from titaninfra.planning.shapes import inspect_shapes


@pytest.mark.parametrize(
    "name,experts,regions,matrices",
    [
        ("qwen3/8B", 0, "dense", None),
        ("qwen3/debugmodel_moe", 64, None, None),
        ("qwen3/30B-A3B_titaninfra", 128, None, None),
        ("qwen3_5/35B-A3B", 256, None, None),
        ("kimi_k2_7/Kimi-VL-A3B", 64, None, "kimi_vl"),
        ("inkling2_loop/Mini", 128, "loop", "loop"),
    ],
)
def test_known_geometry_and_independent_adapter_requirements(name, experts, regions, matrices):
    model = make_test_model_config(name=name)
    shape = decoder_shape(model)
    assert shape is not None and shape.experts == experts
    assert model.is_moe_model() is bool(experts)
    assert region_layout(model) == regions
    assert dist_muon_layout(model) == matrices
    assert inspect_shapes(model, dp_shard=8, layouts=False).num_experts == experts


def test_region_binding_rejects_an_unvalidated_layout_before_inspecting_layers():
    model = make_test_model_config(name="qwen3/debugmodel_moe")
    stale = type(model).model_construct(**{**model.model_dump(), "ac_save_regions": ["attention"]})
    with pytest.raises(ValueError, match="does not support explicit regions"):
        apply_model_regions(stale, object())


def test_unknown_geometry_remains_pending_and_cannot_claim_support():
    model = make_test_model_config(name="kimi_k3/Kimi-K3")
    assert dist_muon_layout(model) == "mla_kda"
    assert decoder_shape(model) is None
    assert inspect_shapes(model, dp_shard=8, layouts=False).pending
    with pytest.raises(ValidationError, match="extra_forbidden"):
        model.model_copy(update={"grain_expert_layout": {"experts": 128}})
    other = make_test_model_config(name="qwen3/235B-A22B_titaninfra")
    assert decoder_shape(other).experts == 128
    assert grain_expert_layout(other) is None
    assert dist_muon_layout(other) is None


@pytest.mark.parametrize(
    "name,layers,experts,top_k", [("qwen3/30B-A3B_titaninfra", 48, 128, 8), ("gpt_oss/20b_titaninfra", 24, 32, 4)]
)
def test_grain_worker_rechecks_every_routed_layer(name, layers, experts, top_k):
    layout = grain_expert_layout(make_test_model_config(name=name))
    assert layout is not None
    routers = ((experts, top_k),) * layers
    layout.verify(layer_count=layers, routers=routers)
    with pytest.raises(ValueError, match="routed layers"):
        layout.verify(layer_count=layers, routers=routers[:-1])
    with pytest.raises(ValueError, match="routed layers"):
        layout.verify(layer_count=layers + 1, routers=routers)
    for bad in ((experts // 2, top_k), (experts, top_k // 2)):
        with pytest.raises(ValueError, match=rf"layers\.{layers - 1}.*num_experts.*top_k"):
            layout.verify(layer_count=layers, routers=(*routers[:-1], bad))


@pytest.mark.parametrize(
    "optimizer",
    [
        {"name": "AdamW"},
        {"name": "MuonAdamW", "muon_gather_mode": True},
        {"name": "MuonAdamW", "muon_include_router": True},
    ],
)
def test_gpt_oss_error_explains_the_actual_admitted_optimizer(optimizer):
    model = make_test_model_config(
        name="gpt_oss/20b_titaninfra", ac_mode="full", param_dtype="bf16", attn_mask_type="block_causal"
    )
    train = make_test_train_config(
        optimizer=optimizer, steps=3, scheduler={"warmup_steps": 0}, grain_end_policy="cycle", global_batch_size=2
    )
    with pytest.raises(ValueError, match="GPT-OSS.*DP2.*MuonAdamW.*muon_gather_mode=False.*muon_include_router=False"):
        preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2)).require_valid()
