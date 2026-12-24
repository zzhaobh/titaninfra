"""Exercise typed optimization settings through training, RL and saved recipes."""

import json

import pytest
from pydantic import ValidationError

from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import (
    AdamWConfig,
    ColocatedGPUConfig,
    CosineSchedulerConfig,
    DisjointGPUConfig,
    DistMuonConfig,
    LinearSchedulerConfig,
    MuonAdamWConfig,
    RLConfig,
    TrainConfig,
)
from titaninfra.config.train import resolve_warmup_steps

_TRAIN = dict(local_batch_size=1, global_batch_size=4, seq_len=2048, max_grad_norm=1.0, steps=2, ckpt_interval=1)
_ADAM = dict(lr=1e-4, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1, state_dtype="fp32")
_MUON = dict(
    muon_lr=0.02,
    muon_momentum=0.95,
    muon_nesterov=True,
    muon_ns_steps=5,
    muon_weight_decay=0.0,
    muon_min_ndim_size=4096,
    muon_scale_factor=1.0,
    muon_ns_dtype="bf16",
    muon_gather_mode=False,
    muon_include_router=False,
)


def _train(**fields):
    return TrainConfig(
        **_TRAIN,
        optimizer=AdamWConfig(**_ADAM),
        scheduler=CosineSchedulerConfig(warmup_steps=200, min_lr_ratio=0.1),
        **fields,
    )


def _archive(**updates):
    # A saved input independent of the current serializers and model defaults.
    return (
        dict(
            **_TRAIN,
            optimizer_name="AdamW",
            lr=1e-4,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.1,
            optimizer_state_dtype="fp32",
            lr_decay_type="cosine",
            min_lr_ratio=0.1,
            warmup_steps=200,
        )
        | updates
    )


@pytest.mark.parametrize("section", ["optimizer", "scheduler"])
def test_typed_sections_require_settings_and_reject_bare_strings(section):
    assert TrainConfig.model_fields[section].discriminator == "name"
    payload = _train(num_workers=1).model_dump()
    tag = payload.pop(section)["name"]
    with pytest.raises(ValidationError) as missing:
        TrainConfig.model_validate(payload)
    assert [(item["loc"], item["type"]) for item in missing.value.errors()] == [((section,), "missing")]
    for reader in (TrainConfig.model_validate, TrainConfig.from_manifest):
        with pytest.raises(ValidationError, match=section):
            reader(payload | {section: tag})


def test_all_retired_fields_are_rejected_even_beside_complete_typed_sections():
    flat = _archive(
        **_MUON,
        optimizer_implementation="fused",
        layer_lr_overrides=None,
        adamw_moment_cpu_offload_fraction=0.0,
        muon_qk_clip_tau=None,
        muon_ns_inductor_deterministic=None,
        dist_muon_ns_backend=None,
        dist_muon_compile_ns=None,
        max_nccl_ctas_for_comms=None,
        warmup_ratio=None,
        decay_ratio=None,
    )
    for key in _TRAIN:
        del flat[key]
    assert set(flat).isdisjoint(TrainConfig.model_fields)
    mixed = _train().model_dump() | flat
    for reader in (TrainConfig.model_validate, TrainConfig.from_manifest):
        with pytest.raises(ValidationError) as error:
            reader(mixed)
        assert {item["loc"] for item in error.value.errors() if item["type"] == "extra_forbidden"} == {
            (key,) for key in flat
        }


@pytest.mark.parametrize("options", [{}, {"exclude_unset": True}, {"exclude_defaults": True}])
def test_dump_keeps_tags_required_matrix_inputs_and_the_explicit_warmup_default(options):
    train = _train().model_copy(update={"optimizer": MuonAdamWConfig(**_ADAM, **_MUON)})
    raw = train.model_dump_json(**options)
    fields = json.loads(raw)
    assert fields["optimizer"]["name"] == "MuonAdamW"
    assert fields["optimizer"].items() >= _MUON.items()
    assert fields["scheduler"]["name"] == "cosine"
    assert fields["scheduler"]["warmup_steps"] == 200
    assert "warmup_ratio" not in fields["scheduler"]
    assert not {"lr", "optimizer_name", "warmup_steps", "lr_decay_type"}.intersection(fields)
    assert TrainConfig.model_validate_json(raw) == train
    assert TrainConfig.from_manifest(fields) == train


def test_same_branch_updates_validate_the_nested_field_and_preserve_provenance():
    source = _train()
    changed = source.model_copy(update={"optimizer": {"lr": 3e-4}, "scheduler": {"min_lr_ratio": 0.2}})
    assert (changed.optimizer.lr, changed.scheduler.min_lr_ratio) == (3e-4, 0.2)
    assert (source.optimizer.lr, source.scheduler.min_lr_ratio) == (1e-4, 0.1)
    assert source.optimizer.model_fields_set == changed.optimizer.model_fields_set
    assert source.scheduler.model_fields_set == changed.scheduler.model_fields_set
    assert changed.model_fields_set == source.model_fields_set
    assert "implementation" not in changed.optimizer.model_fields_set
    for tag in ({}, {"name": "AdamW"}):
        with pytest.raises(ValidationError) as error:
            source.model_copy(update={"optimizer": {**tag, "muon_lr": 0.02}})
        assert [(item["loc"], item["type"]) for item in error.value.errors()] == [
            (("optimizer", "muon_lr"), "extra_forbidden")
        ]
    with pytest.raises(ValidationError, match="set exactly one"):
        source.model_copy(update={"scheduler": {"warmup_ratio": 0.5}})
    assert resolve_warmup_steps(source, 1000) == 200


@pytest.mark.parametrize("reverse", [False, True])
def test_invalid_optimizer_edit_reports_all_independent_fields_in_schema_order(reverse):
    train = _train()
    original = train.model_dump_json()
    fields = [obj.model_fields_set.copy() for obj in (train, train.optimizer, train.scheduler)]
    patch = {"optimizer": {"beta1": 1.5, "lr": True}, "local_batch_size": 0, "seq_len": 0, "steps": 0, "extra": True}
    if reverse:
        patch = dict(reversed(patch.items()))
    before = json.dumps(patch)
    with pytest.raises(ValidationError) as error:
        train.model_copy(update=patch, deep=reverse)
    assert [(issue["loc"], issue["type"]) for issue in error.value.errors()] == [
        (("local_batch_size",), "greater_than_equal"),
        (("seq_len",), "greater_than_equal"),
        (("steps",), "greater_than_equal"),
        (("optimizer", "AdamW", "lr"), "value_error"),
        (("optimizer", "AdamW", "beta1"), "less_than"),
        (("extra",), "extra_forbidden"),
    ]
    assert json.dumps(patch) == before
    assert train.model_dump_json() == original
    assert fields == [obj.model_fields_set for obj in (train, train.optimizer, train.scheduler)]


def test_invalid_mixed_choices_reuse_only_the_current_branch_and_keep_rl_prefix():
    recipe = _make_config(train=_train())
    original = recipe.model_dump_json()
    edits = {
        "scheduler": {"warmup_ratio": 0.25},
        "optimizer": {"name": "MuonAdamW", **_ADAM},
        "seq_len": 0,
    }
    with pytest.raises(ValidationError) as error:
        recipe.model_copy(update={"train": edits})
    issues = error.value.errors()
    assert [issue["loc"] for issue in issues] == [
        ("train", "seq_len"),
        ("train", "optimizer", "MuonAdamW"),
        ("train", "scheduler", "cosine"),
    ]
    assert "requires explicit Muon settings" in issues[1]["msg"]
    assert "warmup_steps=200, warmup_ratio=0.25" in issues[2]["msg"]
    assert recipe.model_dump_json() == original


def test_changing_union_tags_requires_complete_replacements_and_drops_old_settings():
    source = _train(data_loading="full_preload")
    with pytest.raises(ValidationError, match="min_lr_ratio"):
        source.model_copy(update={"scheduler": {"name": "linear", "warmup_ratio": 0.1}})
    with pytest.raises(ValidationError, match="state_dtype"):
        source.model_copy(update={"optimizer": {"name": "DistMuon"}})
    changed = source.model_copy(
        update={
            "optimizer": {"name": "DistMuon", **_ADAM},
            "scheduler": {"name": "linear", "warmup_ratio": 0.1, "min_lr_ratio": 0.0},
        }
    )
    assert isinstance(changed.optimizer, DistMuonConfig)
    assert changed.optimizer.muon_scale_factor == 0.2 and changed.optimizer.muon_include_router
    assert "muon_scale_factor" not in changed.optimizer.model_fields_set
    assert isinstance(changed.scheduler, LinearSchedulerConfig)
    assert "warmup_steps" not in changed.scheduler.model_fields_set
    assert resolve_warmup_steps(changed, 37) == 3
    changed.optimizer = AdamWConfig(**_ADAM)
    assert isinstance(changed.optimizer, AdamWConfig)
    assert "muon_lr" not in changed.model_dump()["optimizer"]
    assert isinstance(source.scheduler, CosineSchedulerConfig)


def test_failed_assignment_and_parent_revalidation_reject_cross_domain_changes():
    train = _train(data_loading="full_preload")
    before = train.model_dump_json()
    original_fields = train.model_fields_set.copy()
    offload = {"adamw_moment_cpu_offload_fraction": 0.25}
    with pytest.raises(ValidationError, match="adamw_moment_cpu_offload_fraction"):
        train.optimizer = AdamWConfig(**_ADAM, **offload)
    with pytest.raises(ValidationError, match="adamw_moment_cpu_offload_fraction"):
        train.model_copy(update={"optimizer": offload})
    assert train.model_dump_json() == before and train.model_fields_set == original_fields
    train.optimizer.adamw_moment_cpu_offload_fraction = 0.25
    with pytest.raises(ValidationError, match="adamw_moment_cpu_offload_fraction"):
        TrainConfig.model_validate(train)
    train.optimizer.adamw_moment_cpu_offload_fraction = 0
    train.optimizer.layer_lr_overrides = {"layers": 0.75}
    train.optimizer.layer_lr_overrides["layers"] = False
    with pytest.raises(ValidationError, match="layer_lr_overrides"):
        TrainConfig.model_validate(train)


def test_edited_optimizer_cannot_enable_grain_only_offload_before_launch():
    from titaninfra import Trainer
    from titaninfra.config import ClusterConfig, preflight
    from titaninfra.rl import RLTrainer

    rl = _make_config(train=_train())
    ordinary = _train(data_loading="full_preload")
    for train in (ordinary, rl.train):
        train.optimizer.adamw_moment_cpu_offload_fraction = 0.25

    # Fail before resolving devices or reading training data.
    for launch in (
        lambda: Trainer(rl.model, ordinary, []),
        lambda: preflight(model=rl.model, train=ordinary, cluster=ClusterConfig(gpus_per_node=4)),
        lambda: RLConfig.model_validate(rl),
        lambda: preflight(rl=rl, cluster=ClusterConfig(gpus_per_node=4)),
        lambda: RLTrainer(rl).run(),
    ):
        with pytest.raises(ValidationError, match="adamw_moment_cpu_offload_fraction"):
            launch()


def test_legacy_readers_validate_flat_fields_without_accepting_mixed_or_inactive_overrides():
    saved = _archive(**_MUON, muon_qk_clip_tau=None)
    original = json.dumps(saved)
    with pytest.raises(ValidationError, match="optimizer_name"):
        TrainConfig.model_validate(saved)
    restored = TrainConfig.from_manifest(saved)
    assert isinstance(restored.optimizer, AdamWConfig)
    assert restored == _train() and json.dumps(saved) == original
    assert "implementation" not in restored.optimizer.model_fields_set
    for key, value in (("muon_lr", 0.03), ("muon_nesterov", 1), ("muon_ns_steps", 5.0), ("muon_qk_clip_tau", 1)):
        with pytest.raises(ValidationError, match=key):
            TrainConfig.from_manifest(saved | {key: value})
    with pytest.raises(ValidationError, match="muon_lr"):
        TrainConfig.from_manifest(_archive(muon_lr=0.02))
    current = restored.model_dump()
    for field in ("optimizer_name", "lr", "lr_decay_type", "warmup_steps"):
        with pytest.raises(ValidationError, match=field):
            TrainConfig.from_manifest(current | {field: saved[field]})


def test_copied_action_sft_rate_migrates_only_for_the_original_profile():
    saved = _archive(
        data_backend="grain",
        grain_budget_policy="cumulative",
        grain_end_policy="infinite",
        global_batch_size=8,
        optimizer_state_dtype="bf16",
        lr=5e-6,
        warmup_steps=0,
        **{**_MUON, "muon_lr": 5e-6},
    )
    train = TrainConfig.from_manifest(saved)
    assert isinstance(train.optimizer, AdamWConfig) and train.optimizer.lr == 5e-6
    assert train.optimizer.state_dtype == "bf16" and train.scheduler.warmup_steps == 0
    assert "muon_lr" not in train.model_dump()["optimizer"] and saved["muon_lr"] == 5e-6
    with pytest.raises(ValidationError, match="muon_lr"):
        TrainConfig.from_manifest(saved | {"steps": 3})


def test_historical_k3_inactive_defaults_do_not_enable_mini_or_qk_clip():
    saved = _archive(optimizer_name="DistMuon", data_backend="in_memory", **_MUON, muon_qk_clip_tau=None)
    original = json.dumps(saved)
    train = TrainConfig.from_manifest(saved)
    assert json.dumps(saved) == original
    assert train.data_loading == "full_preload" and isinstance(train.optimizer, DistMuonConfig)
    assert train.optimizer.dist_muon_compile_ns is None
    assert train.optimizer.muon_scale_factor == 0.2 and train.optimizer.muon_include_router
    assert not {"muon_qk_clip_tau", "muon_gather_mode", "muon_min_ndim_size"}.intersection(
        train.model_dump()["optimizer"]
    )
    assert TrainConfig.model_validate_json(train.model_dump_json()) == train
    for key, value in (("muon_qk_clip_tau", 30), ("muon_gather_mode", True), ("muon_scale_factor", 0.3)):
        with pytest.raises(ValidationError, match=key):
            TrainConfig.from_manifest(saved | {key: value})


def test_mini_requires_the_same_freeze_policy_on_restore_and_assignment():
    matrix = {**_MUON, "muon_scale_factor": 0.2, "muon_gather_mode": True}
    saved = _archive(
        optimizer_name="DistMuon",
        data_backend="grain",
        dist_muon_compile_ns=False,
        freeze_params=["vision_encoder"],
        muon_qk_clip_tau=None,
        **matrix,
    )
    train = TrainConfig.from_manifest(saved)
    assert train.uses_grain and isinstance(train.optimizer, DistMuonConfig)
    assert train.optimizer.dist_muon_compile_ns is False
    assert TrainConfig.model_validate_json(train.model_dump_json(exclude_unset=True)) == train
    with pytest.raises(ValidationError, match="freeze_params"):
        train.freeze_params = []
    assert train.freeze_params == ["vision_encoder"]
    with pytest.raises(ValidationError, match="freeze_params"):
        TrainConfig.from_manifest(saved | {"freeze_params": None})


@pytest.mark.parametrize("source_kind", ["ordinary", "typed_mapping", "rollout"])
def test_rollout_binding_isolates_mutable_training_settings_in_both_directions(source_kind):
    source = _train(logging={"run_id": "original"})
    source.optimizer.layer_lr_overrides = {"layers": 0.5}
    if source_kind == "rollout":
        source = _make_config(train=source).train
    inputs = source
    if source_kind == "typed_mapping":
        inputs = dict(**_TRAIN, optimizer=source.optimizer, scheduler=source.scheduler, logging=source.logging)

    before = source.model_dump_json()
    bound = _make_config(train=inputs).train
    assert bound is not source and bound.optimizer is not source.optimizer and bound.scheduler is not source.scheduler
    assert bound.model_fields_set == source.model_fields_set
    assert bound.optimizer.model_fields_set == source.optimizer.model_fields_set
    assert bound.scheduler.model_fields_set == source.scheduler.model_fields_set
    assert bound.receives_rollouts and not bound.uses_grain and bound.num_workers == 0
    assert "data_loading" not in bound.model_dump()
    assert "num_workers" not in bound.model_fields_set

    bound.optimizer.layer_lr_overrides["layers"] = 0.25
    bound.optimizer.lr = 2e-4
    bound.scheduler.warmup_steps = 7
    bound.logging.run_id = "bound"
    assert source.model_dump_json() == before
    source.optimizer.lr = 3e-4
    source.scheduler.warmup_steps = 9
    source.logging.run_id = "source"
    assert bound.optimizer.lr == 2e-4 and bound.optimizer.layer_lr_overrides == {"layers": 0.25}
    assert (bound.scheduler.warmup_steps, bound.logging.run_id) == (7, "bound")


def test_rebinding_an_edited_rollout_train_rechecks_cross_domain_constraints():
    original = _make_config(train=_train())
    original.train.optimizer.adamw_moment_cpu_offload_fraction = 0.25
    before = original.model_dump_json()
    with pytest.raises(ValidationError, match="adamw_moment_cpu_offload_fraction"):
        _make_config(train=original.train)
    assert original.model_dump_json() == before


def test_rollout_binding_and_historical_scheduler_keep_input_provenance():
    source = _train()
    recipe = _make_config(train=source)
    assert recipe.train.receives_rollouts and not recipe.train.uses_grain
    assert source.uses_grain and not source.receives_rollouts
    saved = recipe.model_dump(mode="json")
    saved["train"] = _archive(data_backend="torchtitan", optimizer_implementation="foreach", warmup_ratio=0.5)
    del saved["train"]["warmup_steps"]
    original = json.dumps(saved)
    restored = RLConfig.from_manifest(saved)
    assert json.dumps(saved) == original
    assert restored.train.receives_rollouts and restored.train.optimizer.implementation == "foreach"
    assert "implementation" in restored.train.optimizer.model_fields_set
    assert resolve_warmup_steps(restored.train, restored.train.steps) == 1
    raw = restored.model_dump_json()
    section = json.loads(raw)["train"]
    assert "data_loading" not in section and "warmup_steps" not in section["scheduler"]
    assert RLConfig.model_validate_json(raw) == restored
    with pytest.raises(ValidationError) as error:
        restored.model_copy(update={"train": {"optimizer": {"muon_lr": 0.4}}})
    assert error.value.errors()[0]["loc"] == ("train", "optimizer", "muon_lr")


def test_placement_union_still_accepts_a_complete_branch_switch_and_reports_local_typos():
    source = _make_config()
    assert isinstance(source.resources, DisjointGPUConfig)
    shared = source.model_copy(update={"resources": {"placement": "colocated", "gpus": 2}})
    assert isinstance(shared.resources, ColocatedGPUConfig)
    assert shared.resources.trainer_gpus == shared.resources.generator_gpus == 2
    with pytest.raises(ValidationError) as error:
        source.model_copy(update={"resources": {"trainer_gpu": 1}})
    assert error.value.errors()[0]["loc"] == ("resources", "trainer_gpu")
