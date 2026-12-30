"""Optimizer and schedule contracts without importing a training runtime."""

import pytest
from pydantic import ValidationError

from titaninfra.config import (
    AdamWConfig,
    ConstantSchedulerConfig,
    CosineSchedulerConfig,
    DistMuonConfig,
    LinearSchedulerConfig,
    MuonAdamWConfig,
    SqrtSchedulerConfig,
    TrainConfig,
)

_TRAIN = {"local_batch_size": 1, "global_batch_size": 4, "seq_len": 2048, "max_grad_norm": 1.0}
_ADAM = {"lr": 5e-6, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1, "state_dtype": "fp32"}
_MUON = {
    "muon_lr": 0.02,
    "muon_momentum": 0.95,
    "muon_nesterov": True,
    "muon_ns_steps": 5,
    "muon_weight_decay": 0.0,
    "muon_min_ndim_size": 4096,
    "muon_scale_factor": 0.2,
    "muon_ns_dtype": "bf16",
    "muon_gather_mode": True,
    "muon_include_router": False,
}
_MINI = {**_ADAM, **_MUON, "dist_muon_compile_ns": False}


def test_only_applicable_fields_are_visible_on_each_optimizer():
    common = {*_ADAM, "name", "implementation", "layer_lr_overrides"}
    muon = common | {*_MUON, "muon_ns_inductor_deterministic"}
    assert set(AdamWConfig.model_fields) == common | {"adamw_moment_cpu_offload_fraction"}
    assert set(MuonAdamWConfig.model_fields) == muon | {"muon_qk_clip_tau"}
    assert set(DistMuonConfig.model_fields) == muon | {
        "dist_muon_compile_ns",
        "dist_muon_ns_backend",
        "max_nccl_ctas_for_comms",
    }
    schema = TrainConfig.model_json_schema()["properties"]
    for key, names in (
        ("optimizer", {"AdamW", "MuonAdamW", "DistMuon"}),
        ("scheduler", {"cosine", "linear", "sqrt", "constant"}),
    ):
        tag = schema[key]["discriminator"]
        assert tag["propertyName"] == "name"
        assert set(tag["mapping"]) == names


def test_legacy_and_inactive_keys_are_never_inferred_as_live_inputs():
    defaults = {
        **_TRAIN,
        "optimizer": AdamWConfig(**_ADAM),
        "scheduler": CosineSchedulerConfig(warmup_steps=0, min_lr_ratio=0),
    }
    for key in ("optimizer_name", "optimizer_implementation", "optimizer_state_dtype", "max_grad_norm", "muon_lr"):
        with pytest.raises(ValidationError, match=key):
            TrainConfig.model_validate({**defaults, "optimizer": {**_ADAM, "name": "AdamW", key: None}})
    with pytest.raises(ValidationError, match="muon_qk_clip_tau"):
        DistMuonConfig(**_ADAM, muon_qk_clip_tau=None)
    with pytest.raises(ValidationError, match="dist_muon_compile_ns"):
        MuonAdamWConfig(**_MINI)
    with pytest.raises(ValidationError, match="adamw_moment_cpu_offload_fraction"):
        DistMuonConfig(**_MINI, adamw_moment_cpu_offload_fraction=0.0)
    with pytest.raises(ValidationError, match="lr_decay_type"):
        CosineSchedulerConfig(warmup_steps=0, min_lr_ratio=0, lr_decay_type="cosine")
    for section, values, wrong_tag in (
        ("optimizer", _ADAM, "adamw"),
        ("scheduler", {"warmup_steps": 0, "min_lr_ratio": 0}, "Cosine"),
    ):
        with pytest.raises(ValidationError, match="union_tag_not_found") as missing:
            TrainConfig.model_validate({**defaults, section: values})
        with pytest.raises(ValidationError, match="union_tag_invalid") as invalid:
            TrainConfig.model_validate({**defaults, section: {**values, "name": wrong_tag}})
        assert missing.value.errors()[0]["loc"] == invalid.value.errors()[0]["loc"] == (section,)


def test_k3_preserves_implicit_matrix_policy_and_explicit_rates():
    k3 = DistMuonConfig(**_ADAM)
    assert k3.implementation == "fused"
    assert k3.muon_include_router and k3.muon_scale_factor == 0.2 and k3.muon_ns_dtype == "bf16"
    assert k3.dist_muon_compile_ns is k3.max_nccl_ctas_for_comms is None
    assert k3.dist_muon_ns_backend == "titaninfra"
    assert k3.model_fields_set == set(_ADAM)
    assert k3.model_dump(exclude_unset=True) == {"name": "DistMuon", **_ADAM, "dist_muon_ns_backend": "titaninfra"}
    fixed = k3.model_copy(update={"muon_scale_factor": 0.2, "muon_include_router": True})
    assert fixed.model_fields_set == {*_ADAM, "muon_scale_factor", "muon_include_router"}
    assert fixed.model_dump(exclude_unset=True)["muon_include_router"] is True
    for field in ("muon_lr", "muon_momentum", "muon_nesterov", "muon_ns_steps", "muon_weight_decay"):
        assert k3.model_dump()[field] == _MUON[field]
    assert not {"muon_gather_mode", "muon_min_ndim_size"} & k3.model_dump().keys()
    modified = k3.model_copy(update={"muon_lr": 8e-6, "muon_weight_decay": 0.02, "max_nccl_ctas_for_comms": 0})
    assert modified.muon_lr == 8e-6 and modified.lr == 5e-6 and modified.muon_weight_decay == 0.02
    assert modified.model_dump(include={"max_nccl_ctas_for_comms"}) == {"max_nccl_ctas_for_comms": 0}
    assert DistMuonConfig.model_validate_json(modified.model_dump_json()) == modified


def test_k3_rejects_inactive_controls_including_legacy_defaults():
    k3 = DistMuonConfig(**_ADAM)
    for key, value in {
        "muon_min_ndim_size": 4096,
        "muon_gather_mode": False,
        "muon_include_router": False,
        "muon_scale_factor": 1.0,
        "muon_ns_dtype": "fp32",
        "dist_muon_ns_backend": "unregistered",
        "muon_ns_inductor_deterministic": False,
    }.items():
        with pytest.raises(ValidationError, match=key):
            k3.model_copy(update={key: value})
    for invalid in (False, -1, 2**31, 1.5, "8"):
        with pytest.raises(ValidationError, match="max_nccl_ctas_for_comms"):
            k3.model_copy(update={"max_nccl_ctas_for_comms": invalid})
    for invalid in (1, 0, "false", []):
        with pytest.raises(ValidationError, match="dist_muon_compile_ns"):
            DistMuonConfig(**_ADAM, dist_muon_compile_ns=invalid)
    k3.dist_muon_compile_ns = False
    assert k3.dist_muon_compile_ns is False and k3.model_fields_set == {*_ADAM, "dist_muon_compile_ns"}
    for backend in ("titaninfra", "torchtitan"):
        edited = k3.model_copy(update={"dist_muon_ns_backend": backend})
        assert edited.dist_muon_ns_backend == backend and edited.muon_include_router
        assert not {"muon_min_ndim_size", "muon_gather_mode"}.intersection(edited.model_dump())


def test_required_muon_inputs_must_be_supplied_even_when_equal_to_defaults():
    for cls, options in ((MuonAdamWConfig, {**_ADAM, **_MUON}), (DistMuonConfig, _MINI)):
        for key in _MUON:
            if cls is DistMuonConfig and key in ("muon_gather_mode", "muon_include_router"):
                inferred = cls.model_validate({field: value for field, value in options.items() if field != key})
                assert getattr(inferred, key) is _MUON[key]
                assert key not in inferred.model_fields_set
                continue
            with pytest.raises(ValidationError, match=key):
                cls.model_validate({field: value for field, value in options.items() if field != key})
        optimizer = cls.model_validate(options)
        assert optimizer.lr == _ADAM["lr"] and optimizer.muon_lr == _MUON["muon_lr"]
        assert optimizer.model_dump(include=set(_MUON), exclude_defaults=True) == _MUON


def test_mini_full_matrices_and_eager_reference_restrictions():
    mini = DistMuonConfig(**_MINI)
    assert mini.dist_muon_ns_backend == "titaninfra" and "dist_muon_ns_backend" not in mini.model_fields_set
    for key, value in {
        "muon_gather_mode": False,
        "muon_include_router": True,
        "muon_min_ndim_size": 2,
        "muon_scale_factor": 1.0,
    }.items():
        with pytest.raises(ValidationError, match="full matrices"):
            mini.model_copy(update={key: value})
    # A threshold of one selects the hybrid matrix contract, whose router
    # ownership conflicts with the explicit Mini AdamW router setting.
    with pytest.raises(ValidationError, match="V4 hybrid DistMuon requires muon_include_router=True"):
        mini.model_copy(update={"muon_min_ndim_size": 1})
    with pytest.raises(ValidationError, match="compiled Mini DistMuon"):
        mini.model_copy(update={"muon_ns_inductor_deterministic": False})
    compiled = mini.model_copy(update={"dist_muon_compile_ns": True, "muon_ns_inductor_deterministic": False})
    assert compiled.model_dump()["muon_ns_inductor_deterministic"] is False
    native = mini.model_copy(update={"dist_muon_ns_backend": "torchtitan"})
    for key, value in (
        ("dist_muon_compile_ns", True),
        ("muon_ns_dtype", "fp32"),
        ("muon_ns_inductor_deterministic", False),
    ):
        with pytest.raises(ValidationError, match="eager BF16"):
            native.model_copy(update={key: value})


def test_adamw_moment_precision_offload_and_matrix_precision_are_independent():
    adam = AdamWConfig(**_ADAM)
    assert "adamw_moment_cpu_offload_fraction" not in adam.model_dump()
    for implementation in ("fused", "fused_opt_states_bf16"):
        bf16 = adam.model_copy(
            update={"implementation": implementation, "state_dtype": "bf16", "adamw_moment_cpu_offload_fraction": 0.5}
        )
        assert bf16.state_dtype == "bf16" and bf16.adamw_moment_cpu_offload_fraction == 0.5
        mini = DistMuonConfig.model_validate(
            {**_MINI, "implementation": implementation, "state_dtype": "bf16", "muon_ns_dtype": "fp32"}
        )
        assert mini.state_dtype == "bf16" and mini.muon_ns_dtype == "fp32"
    for implementation in ("foreach", "for-loop"):
        fp32 = adam.model_copy(update={"implementation": implementation})
        with pytest.raises(ValidationError, match="requires implementation"):
            fp32.state_dtype = "bf16"
        with pytest.raises(ValidationError, match="requires fused"):
            fp32.adamw_moment_cpu_offload_fraction = 0.1
    with pytest.raises(ValidationError, match="requires state_dtype='bf16'"):
        adam.implementation = "fused_opt_states_bf16"
    with pytest.raises(ValidationError, match="requires state_dtype='fp32'"):
        MuonAdamWConfig.model_validate({**_ADAM, **_MUON, "state_dtype": "bf16"})


def test_scalar_and_group_rules_reject_invalid_updates_without_mutating_order():
    rates = {"router": 0.1, "router.bias": 0.0}
    opt = MuonAdamWConfig(**_ADAM, **_MUON, layer_lr_overrides=rates, muon_qk_clip_tau=1.0)
    assert list(MuonAdamWConfig.model_validate_json(opt.model_dump_json()).layer_lr_overrides.items()) == list(
        rates.items()
    )
    for invalid in ({"": 0}, {"(": 1}, {"q": True}, {"k": -1}, {"v": float("inf")}, {"gate": "0.2"}):
        with pytest.raises(ValidationError, match="layer_lr_overrides"):
            opt.layer_lr_overrides = invalid
    for key, invalid in (
        ("lr", 0),
        ("muon_lr", "1e-5"),
        ("muon_lr", True),
        ("muon_momentum", 1),
        ("muon_weight_decay", float("nan")),
        ("muon_ns_steps", 21),
        ("muon_qk_clip_tau", False),
        ("muon_qk_clip_tau", 0),
    ):
        with pytest.raises(ValidationError, match=key):
            opt.model_copy(update={key: invalid})
    assert list(opt.layer_lr_overrides.items()) == list(rates.items())


def test_each_schedule_preserves_warmup_choice_through_dense_and_sparse_exports():
    for cls, name in (
        (CosineSchedulerConfig, "cosine"),
        (LinearSchedulerConfig, "linear"),
        (SqrtSchedulerConfig, "sqrt"),
        (ConstantSchedulerConfig, "constant"),
    ):
        for warmup in ({"warmup_steps": 0}, {"warmup_steps": 200}, {"warmup_ratio": 0.1}):
            scheduler = cls(min_lr_ratio=0.2, decay_ratio=0.3, **warmup)
            for options in ({}, {"exclude_unset": True}, {"exclude_defaults": True}):
                assert scheduler.model_dump(**options) == {
                    "name": name,
                    "min_lr_ratio": 0.2,
                    "decay_ratio": 0.3,
                    **warmup,
                }
            assert scheduler.model_dump(include={"min_lr_ratio"}) == {"min_lr_ratio": 0.2}
            assert "name" not in scheduler.model_dump(exclude={"name"})


def test_warmup_cannot_be_guessed_and_decay_bounds_apply_to_all_modes():
    for invalid in ({}, {"warmup_ratio": None}, {"warmup_steps": 0, "warmup_ratio": 0.1}):
        with pytest.raises(ValidationError, match="exactly one"):
            CosineSchedulerConfig(min_lr_ratio=0.1, **invalid)
    with pytest.raises(ValidationError, match="min_lr_ratio"):
        ConstantSchedulerConfig(warmup_steps=0)
    for key, invalid in (("warmup_steps", -1), ("warmup_ratio", 0), ("decay_ratio", 1.1), ("min_lr_ratio", True)):
        with pytest.raises(ValidationError, match=key):
            LinearSchedulerConfig.model_validate({"warmup_steps": 0, "min_lr_ratio": 0, key: invalid})


def test_nested_edits_validate_a_replacement_and_keep_the_original_unchanged():
    original = TrainConfig(
        **_TRAIN,
        freeze_params=["vision_encoder"],
        optimizer=AdamWConfig(**_ADAM, adamw_moment_cpu_offload_fraction=0.5),
        scheduler=CosineSchedulerConfig(warmup_steps=200, min_lr_ratio=0.1),
    )
    edited = original.model_copy(update={"optimizer": {"lr": 1e-5}, "scheduler": {"decay_ratio": 0.2}})
    assert edited.optimizer.lr == 1e-5 and edited.scheduler.decay_ratio == 0.2
    edited.optimizer.lr = 2e-5
    edited.scheduler.decay_ratio = 0.3
    before = edited.model_dump(exclude_unset=True)
    with pytest.raises(ValidationError, match="exactly one"):
        edited.scheduler.warmup_ratio = 0.2
    with pytest.raises(ValidationError, match="requires fused"):
        edited.optimizer.implementation = "foreach"
    assert edited.model_dump(exclude_unset=True) == before
    with pytest.raises(ValidationError, match="exactly one"):
        edited.model_copy(update={"scheduler": {"warmup_ratio": 0.1}})
    replaced = edited.model_copy(
        update={
            "optimizer": {"name": "DistMuon", **_MINI},
            "scheduler": {"name": "sqrt", "min_lr_ratio": 0, "warmup_ratio": 0.1},
        }
    )
    assert isinstance(replaced.optimizer, DistMuonConfig) and isinstance(replaced.scheduler, SqrtSchedulerConfig)
    assert original.optimizer.lr == 5e-6 and original.scheduler.decay_ratio is None
    for options in ({}, {"exclude_unset": True}, {"exclude_defaults": True}):
        assert TrainConfig.model_validate_json(replaced.model_dump_json(**options)) == replaced
