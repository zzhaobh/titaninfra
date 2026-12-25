"""Grain profile checks for static candidates and the actual worker allocation."""

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ClusterConfig, MoEBiasSchedule, preflight

_QWEN_MOE = "qwen3/30B-A3B_titaninfra"


def _cycle(**options):
    return make_test_train_config(steps=3, scheduler={"warmup_steps": 0}, grain_end_policy="cycle", **options)


@pytest.mark.parametrize("name,ep", [(_QWEN_MOE, 1), (_QWEN_MOE, 2), ("gpt_oss/20b_titaninfra", 1)])
def test_grain_moe_dp2_rejects_larger_meshes_before_setup(monkeypatch, name, ep):
    from titaninfra.engine import pretrain

    model = make_test_model_config(name=name, ep=ep, ac_mode="full", param_dtype="bf16", attn_mask_type="block_causal")
    train = _cycle(optimizer={"name": "MuonAdamW"}, global_batch_size=2)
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


@pytest.mark.parametrize(
    "name,optimizer,pattern",
    [
        ("qwen3/0.6B", "AdamW", "vision_encoder"),
        ("qwen2_5/debugmodel", "AdamW", "tok_embeddings"),
        (_QWEN_MOE, "MuonAdamW", "vision_encoder"),
        ("gpt_oss/20b_titaninfra", "MuonAdamW", "vision_encoder"),
    ],
)
def test_grain_freeze_requires_an_encoder_in_preflight_and_at_binding(name, optimizer, pattern):
    from titaninfra.config import StreamConfig
    from titaninfra.config._grain import validate_grain_decoder
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config
    from titaninfra.engine.pretrain import build_model_spec

    model = make_test_model_config(name=name, ac_mode="full", param_dtype="bf16", attn_mask_type="block_causal")
    train = _cycle(optimizer={"name": optimizer}, global_batch_size=2, freeze_params=[])
    cluster = ClusterConfig(gpus_per_node=2)
    preflight(model=model, train=train, cluster=cluster).require_valid()
    streams = [StreamConfig(local="text.jsonl", tokenizer_name=model.family, data_type="text", proportion=1.0)]
    spec = build_model_spec(model, train)
    _build_optimizer_config(train, [], model, spec, streams=streams)

    edited = train.model_copy(update={"freeze_params": [pattern]})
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
    train = _cycle(global_batch_size=8, seq_len=2048)
    cluster = ClusterConfig(gpus_per_node=8)
    plan = preflight(model=model, train=train, cluster=cluster, node_counts=(1, 2))
    assert plan.valid_node_counts == (1,)
    assert plan.require_valid().pending
    replica = model.model_copy(update={"dp_replicate": 2})
    with pytest.raises(ValueError, match="Grain MoE"):
        preflight(model=replica, train=train, cluster=ClusterConfig(nodes=2, gpus_per_node=8)).require_valid()
    with pytest.raises(ValueError, match=f"unsupported Grain EP{ep} text layout"):
        preflight(model=model, train=_cycle(global_batch_size=16, seq_len=2048), cluster=cluster).require_valid()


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
    train = _cycle(global_batch_size=2, **({"optimizer": {"name": "MuonAdamW"}} | train_options))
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
