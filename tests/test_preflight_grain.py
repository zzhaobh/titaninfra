"""Grain profile checks for static candidates and the actual worker allocation."""

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ClusterConfig, MoEBiasSchedule, preflight

_QWEN_MOE = "qwen3/30B-A3B_titaninfra"
_GPT_OSS = "gpt_oss/20b_titaninfra"
_MATRIX_GRAIN = (("qwen3/0.6B", 1, 1), (_QWEN_MOE, 2, 1), (_QWEN_MOE, 2, 2), (_GPT_OSS, 2, 1))


def _looping_text(**options):
    return make_test_train_config(steps=3, scheduler={"warmup_steps": 0}, grain_end_policy="infinite", **options)


def _matrix_grain(name, dp, ep):
    model = make_test_model_config(
        name=name,
        ep=ep,
        ac_mode="full",
        param_dtype="bf16" if name == _GPT_OSS else "fp32",
        attn_mask_type="block_causal",
    )
    train = _looping_text(
        global_batch_size=dp,
        optimizer={
            "name": "DistMuon",
            "muon_lr": 0.01,
            "muon_momentum": 0.95,
            "muon_nesterov": True,
            "muon_ns_steps": 5,
            "muon_weight_decay": 0.02,
            "muon_min_ndim_size": 4096,
            "muon_scale_factor": 0.2,
            "muon_ns_dtype": "bf16",
            "muon_gather_mode": True,
            "muon_include_router": False,
        },
    )
    return model, train


@pytest.mark.parametrize("name,dp,ep", _MATRIX_GRAIN)
def test_grain_matrix_and_legacy_optimizers_bind_separately(name, dp, ep):
    from titaninfra.config import StreamConfig
    from titaninfra.config._dist_muon import resolve_dist_muon
    from titaninfra.config._grain import validate_grain_decoder
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.engine.pretrain import build_model_spec
    from titaninfra.optimizers.dist_muon_container import MatrixDistMuonContainer, QKVDistMuonContainer
    from titaninfra.optimizers.mixed_optimizer import MixedOptimizersContainer

    model, train = _matrix_grain(name, dp, ep)
    assert train.freeze_params is None
    cluster = ClusterConfig(gpus_per_node=dp)
    streams = [StreamConfig(local="text.jsonl", tokenizer_name=model.family, data_type="text", proportion=1.0)]

    def bind(recipe, *, saved_matrix_layout=None):
        candidate = preflight(model=model, train=recipe, cluster=cluster).require_valid()
        assert candidate.mesh.dp_shard == dp
        assert validate_grain_decoder(model, recipe, world_size=dp) == ("dense" if dp == 1 else "dp2")
        return _build_optimizer_config(
            recipe, [], model, build_model_spec(model, recipe), streams=streams, saved_matrix_layout=saved_matrix_layout
        )

    decision = resolve_dist_muon(train, model, dp_shard=dp)
    assert (decision.layout, decision.ns_backend, decision.compile_ns) == ("qkv", "titaninfra", False)
    assert decision.max_nccl_ctas_for_comms == 0 and not decision.include_router
    native = bind(train)
    assert type(native) is QKVDistMuonContainer.Config
    restored = bind(train, saved_matrix_layout="matrix")
    assert type(restored) is MatrixDistMuonContainer.Config
    assert restored.matrix_signature != native.matrix_signature
    assert native.matrix_signature == bind(train, saved_matrix_layout="qkv").matrix_signature
    assert native.ns_backend == decision.ns_backend and native.max_nccl_ctas_for_comms == 0
    assert native.muon_min_ndim_size == 4096 and native.muon_scale_factor == 0.2
    assert (native.muon_lr, native.muon_weight_decay) == (0.01, 0.02)
    assert (native.adamw.lr, native.adamw.weight_decay) == (1e-4, 0.1)
    legacy = bind(_looping_text(global_batch_size=dp, optimizer={"name": "MuonAdamW"}))
    assert isinstance(legacy, MixedOptimizersContainer.Config)
    assert not legacy.muon_gather_mode and legacy.muon_scale_factor == 1.0


@pytest.mark.parametrize(
    "edit",
    [
        {"dist_muon_compile_ns": True},
        {"dist_muon_ns_backend": "torchtitan"},
        {"muon_ns_dtype": "fp32"},
        {"max_nccl_ctas_for_comms": 1},
    ],
)
def test_grain_text_does_not_inherit_other_adapters_execution_modes(edit):
    from titaninfra.config._grain import validate_grain_decoder

    model, train = _matrix_grain(_QWEN_MOE, 2, 1)
    edited = train.model_copy(update={"optimizer": edit})
    with pytest.raises(ValueError, match="eager BF16"):
        validate_grain_decoder(model, edited, world_size=2)
    with pytest.raises(ValueError, match="eager BF16"):
        preflight(model=model, train=edited, cluster=ClusterConfig(gpus_per_node=2)).require_valid()


@pytest.mark.parametrize(
    "name,dp,ep,edit,world,reason",
    [
        ("qwen3/0.6B", 1, 1, {}, 2, "DP1"),
        ("qwen3/0.6B", 1, 1, {"lora": {"rank": 8}}, 1, "lora"),
        (_QWEN_MOE, 2, 1, {}, 4, "DP2"),
        (_QWEN_MOE, 2, 1, {"dp_replicate": 2}, 4, "DP2"),
        (_QWEN_MOE, 2, 1, {"tp": 2}, 4, "DP2"),
        (_QWEN_MOE, 2, 1, {"pp": 2}, 4, "DP2"),
        (_QWEN_MOE, 2, 1, {"cp": 2}, 4, "DP2"),
        (_QWEN_MOE, 2, 2, {"ep_backend": "deepep"}, 2, "DP2"),
        (_GPT_OSS, 2, 2, {}, 2, "GPT-OSS"),
    ],
)
def test_grain_matrix_rejects_unsupported_worker_layouts(name, dp, ep, edit, world, reason):
    from titaninfra.config._grain import validate_grain_decoder

    model, train = _matrix_grain(name, dp, ep)
    edited = model.model_copy(update=edit)
    with pytest.raises(ValueError, match=reason):
        validate_grain_decoder(edited, train, world_size=world)


@pytest.mark.parametrize("name", ["inkling2_loop/Mini", "kimi_k2_7/Kimi-VL-A3B"])
def test_grain_defers_vision_freeze_requirement_until_model_binding(name):
    from titaninfra.config._grain import validate_grain_decoder

    _, train = _matrix_grain("qwen3/0.6B", 1, 1)
    model = make_test_model_config(name=name, attn_mask_type="block_causal")
    with pytest.raises(ValueError, match="vision_encoder"):
        validate_grain_decoder(model, train, world_size=1)


@pytest.mark.parametrize("name,ep", [(_QWEN_MOE, 1), (_QWEN_MOE, 2), ("gpt_oss/20b_titaninfra", 1)])
def test_grain_moe_dp2_rejects_larger_meshes_before_setup(monkeypatch, name, ep):
    from titaninfra.engine import pretrain

    model = make_test_model_config(name=name, ep=ep, ac_mode="full", param_dtype="bf16", attn_mask_type="block_causal")
    train = _looping_text(optimizer={"name": "MuonAdamW"}, global_batch_size=2)
    cluster = ClusterConfig(gpus_per_node=2)
    monkeypatch.setenv("WORLD_SIZE", "4")
    plan = preflight(model=model, train=train, cluster=cluster, node_counts=(1, 2))
    assert plan.valid_node_counts == (1,)
    assert plan.require_valid().mesh.dp_shard == 2
    assert plan.candidates[1].mesh.dp_shard == 4
    with pytest.raises(ValueError, match="Grain MoE.*model.dp_shard=4"):
        plan.require_valid(2)
    monkeypatch.setattr(pretrain, "worker_world_size", lambda: 4)
    monkeypatch.setattr(pretrain, "check_grain_runtime", lambda: pytest.fail("ran runtime setup"))
    with pytest.raises(ValueError, match="Grain MoE.*model.dp_shard=4"):
        pretrain.run_train(model, train, [])
    assert model.dp_shard == -1


def test_grain_rejects_vision_groups_without_a_decoder_adapter():
    from titaninfra.config._grain import validate_grain_decoder

    model = make_test_model_config(name="qwen3/0.6B")
    cluster = ClusterConfig(gpus_per_node=2)
    train = make_test_train_config(global_batch_size=2)
    preflight(model=model, train=train, cluster=cluster).require_valid()
    edited = train.model_copy(update={"vision_training": {"connector": {"lr_multiplier": 0.5}}})
    report = preflight(model=model, train=edited, cluster=cluster)
    with pytest.raises(ValueError, match="vision_training.*qwen3"):
        report.require_valid()
    assert "train.vision_training" in report.candidates[0].checks[-1].fields
    with pytest.raises(ValueError, match="vision_training.*qwen3"):
        validate_grain_decoder(model, edited, world_size=2)


def test_grain_dense_freeze_matches_real_parameters_and_counts_tied_storage_once():
    import torch

    from tests.training_controls import build_ordinary_config
    from titaninfra.config._grain import validate_grain_decoder

    cluster = ClusterConfig(gpus_per_node=2)
    model = make_test_model_config(name="qwen3/0.6B", ac_mode="full", attn_mask_type="block_causal")
    train = _looping_text(global_batch_size=2, freeze_params=[r"^(tok_embeddings|lm_head)\.weight$"])
    assert validate_grain_decoder(model, train, world_size=2) == "dense"
    plan = preflight(model=model, train=train, cluster=cluster, analyze_shapes=True)
    ranks = plan.require_valid().costs.ranks
    phases = [next(p for p in rank.phases if p.phase == "training") for rank in ranks]
    with torch.device("meta"):
        target = build_ordinary_config(model, train).model.build()
    owners = target._target_ownership
    assert owners.frozen_parameters == target.tok_embeddings.weight.numel()
    assert sum(p.weights_bytes for p in phases) == 4 * (owners.trainable_parameters + owners.frozen_parameters)
    assert sum(p.gradients_bytes for p in phases) == 4 * owners.trainable_parameters
    assert sum(p.optimizer_bytes for p in phases) == 8 * owners.trainable_parameters
    assert all(rate.role != "freeze" for rate in plan.explain(model=model, train=train).learning_rates)
    for pattern, message in (("vision_encoder", "matched no"), ("tok_embeddings", "shared"), (".*", "No trainable")):
        edited = train.model_copy(update={"freeze_params": [pattern]})
        report = preflight(model=model, train=edited, cluster=cluster, analyze_shapes=True)
        with pytest.raises(ValueError, match=message):
            report.require_valid()
        assert "train.freeze_params" in report.candidates[0].checks[-1].fields


@pytest.mark.parametrize("name", [_QWEN_MOE, "gpt_oss/20b_titaninfra"])
def test_grain_moe_freeze_requires_an_encoder_in_preflight_and_at_binding(name):
    from titaninfra.config import StreamConfig
    from titaninfra.config._grain import validate_grain_decoder
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.engine.pretrain import build_model_spec

    model = make_test_model_config(name=name, ac_mode="full", param_dtype="bf16", attn_mask_type="block_causal")
    train = _looping_text(optimizer={"name": "MuonAdamW"}, global_batch_size=2, freeze_params=[])
    cluster = ClusterConfig(gpus_per_node=2)
    preflight(model=model, train=train, cluster=cluster).require_valid()
    streams = [StreamConfig(local="text.jsonl", tokenizer_name=model.family, data_type="text", proportion=1.0)]
    spec = build_model_spec(model, train)
    _build_optimizer_config(train, [], model, spec, streams=streams)

    edited = train.model_copy(update={"freeze_params": ["vision_encoder"]})
    with pytest.raises(ValueError, match="unsupported Grain vision freeze layout"):
        _build_optimizer_config(edited, [], model, spec, streams=streams)
    report = preflight(model=model, train=edited, cluster=cluster)
    with pytest.raises(ValueError, match=r"train\.freeze_params.*Grain vision encoder"):
        report.require_valid()
    assert "train.freeze_params" in report.candidates[0].checks[-1].fields
    with pytest.raises(ValueError, match=r"train\.freeze_params.*Grain vision encoder"):
        validate_grain_decoder(model, edited, world_size=2)


@pytest.mark.parametrize("ep,backend,mask", [(1, "standard", "causal"), (8, "deepep", "block_causal")])
def test_grain_dp8_text_requires_exact_rows_and_one_replica(ep, backend, mask):
    model = make_test_model_config(name=_QWEN_MOE, ep=ep, ep_backend=backend, ac_mode="selective", attn_mask_type=mask)
    train = _looping_text(global_batch_size=8, seq_len=2048)
    cluster = ClusterConfig(gpus_per_node=8)
    plan = preflight(model=model, train=train, cluster=cluster, node_counts=(1, 2))
    assert plan.valid_node_counts == (1,)
    assert plan.require_valid().pending
    replica = model.model_copy(update={"dp_replicate": 2})
    with pytest.raises(ValueError, match="Grain MoE"):
        preflight(model=replica, train=train, cluster=ClusterConfig(nodes=2, gpus_per_node=8)).require_valid()
    with pytest.raises(ValueError, match=f"unsupported Grain EP{ep} text layout"):
        preflight(model=model, train=_looping_text(global_batch_size=16, seq_len=2048), cluster=cluster).require_valid()


@pytest.mark.parametrize(
    "name,model_options,train_options,reason",
    [
        ("gpt_oss/20b_titaninfra", {"param_dtype": "bf16", "ac_mode": "full"}, {"seq_len": 2048}, "GPT-OSS"),
        ("qwen3/debugmodel_moe", {}, {}, "Grain MoE"),
        ("qwen3/235B-A22B_titaninfra", {}, {}, "Grain MoE"),
        (_QWEN_MOE, {}, {"optimizer": {"name": "MuonAdamW", "muon_gather_mode": True}}, "Grain MoE"),
        (_QWEN_MOE, {"ep": 2, "ep_backend": "deepep"}, {}, "Grain MoE"),
        ("qwen3/0.6B", {"cp": 2}, {}, "unsupported CP"),
    ],
)
def test_grain_rejects_known_unsupported_layouts(name, model_options, train_options, reason):
    model = make_test_model_config(name=name, attn_mask_type="block_causal", **model_options)
    train = _looping_text(global_batch_size=2, **({"optimizer": {"name": "MuonAdamW"}} | train_options))
    with pytest.raises(ValueError, match=reason):
        preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=2)).require_valid()


@pytest.mark.parametrize("cp,fixed", [(2, False), (4, False), (4, True)])
def test_grain_cp_moe_resolves_shards_excluding_context_ranks(cp, fixed):
    model = make_test_model_config(
        name=_QWEN_MOE,
        ep=8,
        ep_backend="deepep",
        cp=cp,
        ac_mode="selective",
        compile=True,
        attn_mask_type="block_causal",
    )
    options = dict(local_batch_size=4, global_batch_size=32)
    if cp == 4:
        options = dict(
            local_batch_size=6,
            global_batch_size=96,
            optimizer={"name": "MuonAdamW", "muon_gather_mode": True, "muon_include_router": True},
            shuffle=True,
            shuffle_seed=9176,
        )
    if fixed:
        options.update(steps=50, grain_end_policy="infinite")
    train = make_test_train_config(
        grain_budget_policy="cumulative", seq_len=32768, scheduler={"warmup_steps": 0}, **options
    )
    cluster = ClusterConfig(nodes=cp, gpus_per_node=8)
    plan = preflight(model=model, train=train, cluster=cluster, node_counts=(1, cp))
    assert plan.valid_node_counts == (cp,)
    assert plan.require_valid().mesh.dp_shard == 8
    with pytest.raises(ValueError, match="unsupported CP SFT configuration"):
        plan.require_valid(1)
    bad = train.model_copy(update={"steps": 49})
    with pytest.raises(ValueError, match="unsupported CP SFT configuration"):
        preflight(model=model, train=bad, cluster=cluster).require_valid()


def test_grain_dense_cp_and_phased_moe_keep_distinct_sft_profiles():
    model = make_test_model_config(name="qwen2_5/32B-Instruct_titaninfra", cp=4, attn_mask_type="block_causal")
    train = make_test_train_config(grain_budget_policy="cumulative", local_batch_size=4, global_batch_size=64)
    cluster = ClusterConfig(nodes=4, gpus_per_node=8)
    assert preflight(model=model, train=train, cluster=cluster).require_valid().mesh.dp_shard == 8
    model = make_test_model_config(name=_QWEN_MOE, ep=8, ep_backend="deepep", attn_mask_type="block_causal")
    train = make_test_train_config(
        grain_budget_policy="cumulative",
        seq_len=36096,
        global_batch_size=32,
        moe_bias_schedule=MoEBiasSchedule(calibration_steps=100),
    )
    cluster = ClusterConfig(gpus_per_node=8)
    assert preflight(model=model, train=train, cluster=cluster).require_valid().pending
    with pytest.raises(ValueError, match="unsupported two-phase Grain layout"):
        preflight(model=model, train=train.model_copy(update={"seq_len": 32768}), cluster=cluster).require_valid()
