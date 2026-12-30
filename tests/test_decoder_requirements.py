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
        ("qwen3/8B", 0, "dense", "matrix"),
        ("qwen3/debugmodel_moe", 64, None, "matrix"),
        ("qwen3/30B-A3B_titaninfra", 128, None, "matrix"),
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
    assert dist_muon_layout(other) == "matrix"


@pytest.mark.parametrize("name", ["qwen2_5/7B-Instruct", "gpt_oss/20b_titaninfra"])
def test_text_projection_declaration_does_not_authorize_other_capabilities(name, monkeypatch):
    from titaninfra.config import _decoder

    model = make_test_model_config(name=name)
    shape = _decoder.matrix_decoder_shape(model)
    assert shape is not None and shape.ffn > 0
    assert decoder_shape(model) is None
    assert dist_muon_layout(model) == "matrix"
    renamed = type(model).model_construct(**{**vars(model), "name": "fixture/same_projections"})
    assert dist_muon_layout(renamed) is None
    # The adapter supplies the identical structure under another name.
    monkeypatch.setattr(_decoder, "matrix_decoder_shape", lambda _: shape)
    assert dist_muon_layout(renamed) == "matrix"
    assert grain_expert_layout(renamed) is None
    assert _decoder.replay_layout(renamed) is None
    for partial in (shape._replace(ffn=0), shape._replace(kv_heads=None), shape._replace(top_k=shape.experts + 1)):
        monkeypatch.setattr(_decoder, "matrix_decoder_shape", lambda _, value=partial: value)
        assert dist_muon_layout(renamed) is None


def test_geometry_alone_does_not_grant_matrix_ownership(monkeypatch):
    from titaninfra.config import _decoder

    shape = decoder_shape(make_test_model_config(name="qwen3/8B"))
    monkeypatch.setattr(_decoder, "decoder_shape", lambda _: shape)
    for name in ("qwen3_5/0.8B", "kimi_k2_7/debugmodel", "qwen3/unknown"):
        assert dist_muon_layout(make_test_model_config(name=name)) is None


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
        optimizer=optimizer, steps=3, scheduler={"warmup_steps": 0}, grain_end_policy="infinite", global_batch_size=2
    )
    with pytest.raises(
        ValueError, match="GPT-OSS.*DP2.*DistMuon.*MuonAdamW.*muon_gather_mode=False.*muon_include_router=False"
    ):
        preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2)).require_valid()


def test_replay_is_independent_of_export_and_warmup(monkeypatch):
    from dataclasses import replace

    from titaninfra.config import _decoder
    from titaninfra.config.expert_replay import ExpertReplayConfig

    policy = make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B")
    adapter = _decoder.rl_worker(policy)
    alias = policy.model_copy(update={"name": "fixture/equivalent"})
    replay_only = replace(adapter, weight_export=None, vllm_moe_jit=None)
    monkeypatch.setattr(_decoder, "rl_worker", lambda _: replay_only)
    assert _decoder.rl_weight_export(alias) is None
    replay = ExpertReplayConfig().resolve_policy(alias)
    assert replay.enabled and replay.top_k == 6
    replay.verify_binding(alias, layer_count=27, routed_slots=tuple(range(1, 27)))
    monkeypatch.setattr(_decoder, "rl_worker", lambda _: replace(adapter, replay=None))
    assert _decoder.rl_weight_export(policy) == "kimi_vl"
    with pytest.raises(ValueError, match="No verified R3 topology"):
        replay.resolve_policy(policy)


def test_layer_rates_do_not_depend_on_dist_muon(monkeypatch):
    from titaninfra.config import _decoder
    from titaninfra.config._dist_muon import validate_muon_layout

    train = make_test_train_config(optimizer={"name": "MuonAdamW", "layer_lr_overrides": {"layers": 0.5}})
    mini = make_test_model_config(name="inkling2_loop/Mini")
    dense = make_test_model_config(name="qwen3/0.6B")
    monkeypatch.setattr(_decoder, "dist_muon_layout", lambda _: None)
    assert validate_muon_layout(train, mini) is None
    monkeypatch.setattr(_decoder, "dist_muon_layout", lambda _: "loop")
    with pytest.raises(ValueError, match="MuonAdamW layer_lr_overrides"):
        validate_muon_layout(train, dense)
