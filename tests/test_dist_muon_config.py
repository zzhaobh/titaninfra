import json
import re
from inspect import signature

import pytest
import torch
from pydantic import ValidationError

from tests.conftest import _OPTIMIZER_DEFAULTS, make_test_model_config, make_test_train_config
from titaninfra.config import AdamWConfig, DistMuonConfig, StreamConfig, TrainConfig


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("muon_scale_factor", 0.7),
        ("muon_ns_dtype", "fp32"),
        ("muon_include_router", False),
        ("muon_gather_mode", True),
        ("muon_gather_mode", False),
        ("muon_qk_clip_tau", 30),
    ],
)
def test_k3_rejects_unapplied_algorithm_choices_before_build(field, value):
    train = make_test_train_config(optimizer={"name": "DistMuon"})
    original = train.model_dump()
    with pytest.raises(ValidationError, match=field):
        make_test_train_config(optimizer={"name": "DistMuon", field: value})
    with pytest.raises(ValidationError, match=field):
        train.model_copy(update={"optimizer": {field: value}})
    with pytest.raises(ValidationError, match=field):
        setattr(train.optimizer, field, value)
    assert train.model_dump() == original


@pytest.mark.parametrize(
    ("field", "bad", "kind"), [("lr", True, "value_error"), ("dist_muon_compile_ns", 1, "bool_type")]
)
def test_invalid_k3_inputs_report_only_the_offending_field(field, bad, kind):
    options = {**_OPTIMIZER_DEFAULTS, "name": "DistMuon"}
    original = DistMuonConfig.model_validate(options)
    before = original.model_dump_json(exclude_unset=True)
    with pytest.raises(ValidationError) as construct:
        DistMuonConfig.model_validate({**options, field: bad})
    with pytest.raises(ValidationError) as assign:
        setattr(original, field, bad)
    for error in (construct, assign):
        assert [(issue["loc"], issue["type"]) for issue in error.value.errors()] == [((field,), kind)]
    assert original.model_dump_json(exclude_unset=True) == before
    assert original.model_fields_set == set(options)


def _legacy_k3_manifest():
    # A full legacy dump recorded matrix-selection defaults inherited from
    # MuonAdamW even though K3 selected by name and included the router.
    return {
        "local_batch_size": 1,
        "global_batch_size": -1,
        "seq_len": 4096,
        "max_grad_norm": 1.0,
        "data_backend": "torchtitan",
        "optimizer_name": "DistMuon",
        "optimizer_implementation": "fused",
        "optimizer_state_dtype": "fp32",
        "lr": 1e-4,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.1,
        "lr_decay_type": "cosine",
        "min_lr_ratio": 0.1,
        "warmup_steps": 200,
        "muon_lr": 0.02,
        "muon_momentum": 0.95,
        "muon_nesterov": True,
        "muon_ns_steps": 5,
        "muon_weight_decay": 0.0,
        "muon_scale_factor": 1.0,
        "muon_include_router": False,
        "muon_min_ndim_size": 4096,
        "muon_gather_mode": False,
        "muon_qk_clip_tau": None,
        "muon_ns_dtype": "bf16",
    }


def test_k3_effective_defaults_and_legacy_manifest_are_replayable():
    train = make_test_train_config(optimizer={"name": "DistMuon"})
    current = train.model_dump(mode="json")
    opt = current["optimizer"]
    assert opt["muon_scale_factor"] == 0.2 and opt["muon_include_router"] is True
    assert opt["muon_ns_dtype"] == "bf16"
    assert opt["dist_muon_ns_backend"] == "titaninfra"
    assert not {"muon_min_ndim_size", "muon_gather_mode", "muon_qk_clip_tau"}.intersection(opt)
    assert TrainConfig.model_validate(current).model_dump(mode="json") == current
    legacy = _legacy_k3_manifest()
    original = json.dumps(legacy)
    with pytest.raises(ValidationError, match="data_backend"):
        TrainConfig.model_validate(legacy)
    with pytest.raises(ValidationError, match="muon_scale_factor"):
        train.model_copy(update={"optimizer": {"muon_scale_factor": legacy["muon_scale_factor"]}})
    migrated = TrainConfig.from_manifest(legacy)
    # Old named-matrix manifests must retain both the old reader and the old NS backend.
    assert train.uses_grain and not migrated.uses_grain
    reference = dict(current, data_loading="full_preload", grain_budget_policy="exact")
    reference["optimizer"] = {**opt, "dist_muon_ns_backend": "torchtitan"}
    assert migrated.model_dump(mode="json") == reference
    historical = {**reference, "optimizer": {k: v for k, v in opt.items() if k != "dist_muon_ns_backend"}}
    assert TrainConfig.from_manifest(historical).model_dump(mode="json") == reference
    assert {"muon_scale_factor", "muon_include_router", "muon_gather_mode", "muon_min_ndim_size"}.isdisjoint(
        migrated.optimizer.model_fields_set
    )
    assert {"muon_scale_factor", "muon_include_router"}.isdisjoint(migrated.optimizer.model_dump(exclude_unset=True))
    for options in ({"exclude_unset": True}, {"exclude_defaults": True}):
        restored = TrainConfig.model_validate_json(migrated.model_dump_json(**options))
        assert restored.optimizer == migrated.optimizer
        for fresh, backend in ((train, "titaninfra"), (migrated, "torchtitan")):
            wire = fresh.model_dump(mode="json", **options)
            assert wire["optimizer"]["dist_muon_ns_backend"] == backend
            assert TrainConfig.from_manifest(wire).optimizer.dist_muon_ns_backend == backend
    for key, value in (("muon_scale_factor", 0.7), ("muon_qk_clip_tau", 30), ("muon_min_ndim_size", 4096.0)):
        with pytest.raises(ValueError, match=key):
            TrainConfig.from_manifest({**legacy, key: value})
    assert json.dumps(legacy) == original


@pytest.mark.parametrize("explicit", [False, True])
def test_k3_compact_export_preserves_order_without_marking_defaults_explicit(explicit):
    fixed = {"muon_scale_factor": 0.2, "muon_include_router": True}
    saved = _legacy_k3_manifest() | (fixed if explicit else {}) | {"max_nccl_ctas_for_comms": 0}
    opt = TrainConfig.from_manifest(saved).optimizer
    fields = opt.model_fields_set.copy()
    selected = {*fixed, "max_nccl_ctas_for_comms"}
    compact = json.loads(opt.model_dump_json(exclude_defaults=True, include=selected))
    assert list(compact.items()) == [*fixed.items(), ("max_nccl_ctas_for_comms", 0)]
    assert opt.model_dump(exclude_defaults=True, exclude_unset=True, include=set(fixed)) == (fixed if explicit else {})
    assert opt.model_dump(exclude_defaults=True, include=set(fixed), exclude={"muon_include_router"}) == {
        "muon_scale_factor": 0.2
    }
    assert opt.model_fields_set == fields


@pytest.mark.parametrize("compiled", [False, True])
def test_legacy_mini_requires_explicit_scale_and_router_across_exports(compiled):
    saved = {
        **_legacy_k3_manifest(),
        "data_backend": "grain",
        "dist_muon_compile_ns": compiled,
        "muon_gather_mode": True,
        "muon_scale_factor": 0.2,
        "freeze_params": ["vision_encoder"],
    }
    original = json.dumps(saved)
    expected = {"muon_scale_factor": 0.2, "muon_include_router": False}
    for field in expected:
        with pytest.raises(ValueError, match=f"Mini DistMuon requires explicit Muon settings: {field}"):
            TrainConfig.from_manifest({key: value for key, value in saved.items() if key != field})
    train = TrainConfig.from_manifest(saved)
    assert expected.keys() <= train.optimizer.model_fields_set
    compact = json.loads(train.model_dump_json(exclude_defaults=True))["optimizer"]
    # Dict equality and a successful round trip both miss reordering of historical JSON.
    keys = list(compact)
    start = keys.index("dist_muon_compile_ns")
    assert keys[start : start + 4] == ["dist_muon_compile_ns", "muon_scale_factor", "muon_include_router", "muon_lr"]
    for options in ({}, {"exclude_unset": True}, {"exclude_defaults": True}):
        wire = train.model_dump(mode="json", **options)
        assert expected.items() <= wire["optimizer"].items()
        restored = TrainConfig.model_validate(wire)
        assert restored.optimizer == train.optimizer
        assert expected.keys() <= restored.optimizer.model_fields_set
    assert json.dumps(saved) == original


def test_optimizer_edits_recompute_only_omitted_k3_defaults():
    train = make_test_train_config()
    with pytest.raises(ValidationError, match="muon_qk_clip_tau"):
        train.model_copy(update={"optimizer": {"muon_qk_clip_tau": 30}})
    replacement = {**_OPTIMIZER_DEFAULTS, "name": "DistMuon"}
    k3 = train.model_copy(update={"optimizer": replacement})
    assert isinstance(k3.optimizer, DistMuonConfig)
    assert k3.optimizer.muon_include_router and k3.optimizer.muon_scale_factor == 0.2
    assert isinstance(train.optimizer, AdamWConfig)
    assert {"muon_include_router", "muon_scale_factor"}.isdisjoint(train.optimizer.model_dump())
    with pytest.raises(ValidationError, match="muon_include_router"):
        train.model_copy(update={"optimizer": {**replacement, "muon_include_router": False}})
    # A new branch has to declare its own rates and moment policy.
    with pytest.raises(ValidationError, match="state_dtype"):
        train.model_copy(update={"optimizer": {"name": "DistMuon"}})
    assert k3.model_copy(update={"optimizer": train.optimizer}) == train


def _k3_config_and_spec():
    from titaninfra.engine.pretrain import _load_model_spec

    model_config = make_test_model_config(
        name="kimi_k3/debugmodel",
        attn_backend="flex",
    )
    model_spec = _load_model_spec(
        "kimi_k3",
        "debugmodel",
        parallelism=model_config.to_torchtitan_parallelism_config(),
        seq_len=128,
        attn_backend="varlen",
    )
    return model_config, model_spec


def test_k3_resolves_the_adapter_before_compile_and_roles(monkeypatch):
    from titaninfra.config import _decoder
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config

    model, spec = _k3_config_and_spec()
    legacy = TrainConfig.from_manifest(_legacy_k3_manifest())
    old = _build_optimizer_config(legacy, [], model, spec).optimizers[0]
    assert old.ns_backend == "torchtitan" and old.compile_ns is False
    monkeypatch.setattr(_decoder, "dist_muon_layout", lambda _: "mla_kda")
    renamed = make_test_model_config(name="qwen3/debugmodel", attn_backend="varlen", attn_mask_type="block_causal")
    streams = [StreamConfig(local="tokens.jsonl", family=renamed.family, tokenizer_name=renamed.family)]
    for settings in ({}, {"dist_muon_compile_ns": False}):
        train = make_test_train_config(optimizer={"name": "DistMuon", **settings}, seq_len=128, steps=512)
        config = _build_optimizer_config(train, [], renamed, spec, streams=streams)
        assert config.grain_mla_kda
        fresh = config.optimizers[0]
        assert fresh.ns_backend == "titaninfra" and fresh.compile_ns is False
        assert fresh.max_nccl_ctas_for_comms == old.max_nccl_ctas_for_comms == 8
        assert fresh.compute_sharding_by_fqn == old.compute_sharding_by_fqn
        assert fresh.bucket_configs == old.bucket_configs
    with pytest.raises(ValueError, match="eager BF16|dist_muon_compile_ns"):
        train = make_test_train_config(optimizer={"name": "DistMuon", "dist_muon_compile_ns": True})
        _build_optimizer_config(train, [], model, spec)
    with pytest.raises(ValueError, match="muon_min_ndim_size|explicit Muon settings|named matrices"):
        train = make_test_train_config(optimizer={"name": "DistMuon", "muon_min_ndim_size": 4096})
        _build_optimizer_config(train, [], model, spec)


def test_k3_dist_muon_has_layout_for_every_selected_parameter():
    from torchtitan.components.optim import AdamW, DistMuon

    from titaninfra.engine._pretrain_helpers import _build_optimizer_config

    model_config, model_spec = _k3_config_and_spec()
    assert "model_spec" in signature(_build_optimizer_config).parameters
    model_config = model_config.model_copy(update={"attn_backend": "varlen", "attn_mask_type": "block_causal"})
    train_config = make_test_train_config(optimizer={"name": "DistMuon"}, seq_len=128, steps=512)
    optimizer = _build_optimizer_config(
        train_config,
        [],
        model_config,
        model_spec=model_spec,
        streams=[StreamConfig(local="tokens.jsonl", family=model_config.family, tokenizer_name=model_config.family)],
    )
    assert optimizer.grain_mla_kda
    dist_muon = next(config for config in optimizer.optimizers if isinstance(config, DistMuon.Config))

    adamw = next(config for config in optimizer.optimizers if isinstance(config, AdamW.Config))
    assert optimizer.optimizers[0] is dist_muon and optimizer.optimizers[-1] is adamw
    assert adamw.lr == train_config.optimizer.lr == 1e-4
    assert adamw.weight_decay == train_config.optimizer.weight_decay == 0.1
    assert dist_muon.lr == train_config.optimizer.muon_lr == 0.02
    assert dist_muon.weight_decay == train_config.optimizer.muon_weight_decay == 0.0
    assert dist_muon.momentum == train_config.optimizer.muon_momentum == 0.95
    assert dist_muon.nesterov is train_config.optimizer.muon_nesterov is True
    assert dist_muon.ns_steps == train_config.optimizer.muon_ns_steps == 5
    assert dist_muon.compute_sharding_by_fqn
    assert dist_muon.bucket_configs
    assert dist_muon.max_nccl_ctas_for_comms == 8
    assert dist_muon.ns_backend == "titaninfra" and dist_muon.compile_ns is False
    assert dist_muon.adjust_lr_fn == "match_rms_adamw" and train_config.optimizer.muon_scale_factor == 0.2
    assert train_config.optimizer.muon_include_router is True
    assert any(name.endswith(".router.gate.weight") for name in dist_muon.compute_sharding_by_fqn)
    assert all(layout.compute_dtype == torch.bfloat16 for layout in dist_muon.compute_sharding_by_fqn.values())
    from titaninfra.engine.pretrain import _apply_attn_backend

    model_spec = _apply_attn_backend(model_spec, "flex")
    with torch.device("meta"):
        model = model_spec.build()
    parameter_names = dict(model.named_parameters()).keys()
    selected = {name for name in parameter_names if re.search(dist_muon.pattern, name)}
    assert dist_muon.compute_sharding_by_fqn.keys() == selected
    assert not re.search(dist_muon.pattern, "layers.3.attention.inner_attentionXwkv_b.weight")
    assert len(selected) == 228
    assert sum(".routed_experts." in name for name in selected) == 32
    assert len(dist_muon.bucket_configs) == 17
    assert sorted(name for b in dist_muon.bucket_configs for name in b.patterns) == sorted(selected)
    assert all(not re.search(r"\.beta\.|_conv\.|_norm\.|_res_proj\.", name) for name in selected)
    claimed = set()
    group = dist_muon.parameter_group(model, claimed)
    assert group["param_names"] == [name for name in parameter_names if name in selected]
    assert claimed == selected and len(set(group["params"])) == len(selected)
    assert "layers.0.attention.q_proj.weight" in dist_muon.compute_sharding_by_fqn
    assert any(name.endswith("feed_forward.routed_experts.w13.weight") for name in dist_muon.compute_sharding_by_fqn)


@pytest.mark.parametrize(
    ("name", "tp", "message"),
    [("qwen3/0.6B", 1, "DistMuon.*kimi_k3.*qwen3"), ("kimi_k3/debugmodel", 2, "DistMuon.*model.tp=1")],
)
def test_dist_muon_layout_checked_before_launch(tmp_path, monkeypatch, name, tp, message):
    from titaninfra.engine import pretrain

    model = make_test_model_config(name=name, tp=tp, attn_backend="varlen", attn_mask_type="block_causal")
    train = make_test_train_config(optimizer={"name": "DistMuon"}, dump_folder=str(tmp_path))
    monkeypatch.setattr(pretrain, "worker_world_size", lambda: pytest.fail("reached worker setup"))
    with pytest.raises(ValueError, match=message):
        pretrain.run_train(model, train, [])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("name", "tp", "message", "reads_world"),
    [
        ("qwen3/0.6B", 1, "DistMuon.*kimi_k3.*qwen3", False),
        ("kimi_k3/debugmodel", 2, "DistMuon.*model.tp=1", False),
        ("kimi_k3/debugmodel", 1, "WORLD_SIZE=3.*LOCAL_WORLD_SIZE=2", True),
    ],
)
def test_public_trainer_checks_dist_muon_before_allocation(tmp_path, monkeypatch, name, tp, message, reads_world):
    from unittest.mock import Mock

    from titaninfra import OfflineTrainer
    from titaninfra.utils import distributed

    model = make_test_model_config(name=name, tp=tp, attn_backend="varlen", attn_mask_type="block_causal")
    train = make_test_train_config(optimizer={"name": "DistMuon"}, dump_folder=str(tmp_path))
    before = model.model_dump_json(), train.model_dump_json()
    # A supported K3 layout still has to bind the launcher's actual allocation.
    world = Mock(return_value=3)
    monkeypatch.setattr(distributed, "worker_world_size", world)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("TITANINFRA_PLAN", str(tmp_path / "unread-plan.json"))
    with pytest.raises(ValueError, match=message):
        OfflineTrainer(model, train, []).run()
    assert world.call_count == int(reads_world)
    assert (model.model_dump_json(), train.model_dump_json()) == before
    assert not list(tmp_path.iterdir())


def test_dist_muon_rejects_tensor_parallel_k3():
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config

    model_config, model_spec = _k3_config_and_spec()
    model_config.tp = 2
    train_config = make_test_train_config(optimizer={"name": "DistMuon"})
    with pytest.raises(ValueError, match="tensor_parallel_degree=1"):
        _build_optimizer_config(
            train_config,
            [],
            model_config,
            model_spec=model_spec,
        )


def test_dist_muon_rejects_non_k3_models():
    from titaninfra.engine._pretrain_helpers import _build_optimizer_config

    model_config = make_test_model_config(name="qwen3/0.6B")
    train_config = make_test_train_config(optimizer={"name": "DistMuon"})
    assert "model_spec" in signature(_build_optimizer_config).parameters
    with pytest.raises(ValueError, match="kimi_k3"):
        _build_optimizer_config(
            train_config,
            [],
            model_config,
            model_spec=object(),
        )
