"""Validate recipe edits before allocating a model, workers or devices."""

import json
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from tests.conftest import _MUON_DEFAULTS, _OPTIMIZER_DEFAULTS
from tests.conftest import make_test_train_config as train
from titaninfra.config import AdamWConfig, MuonAdamWConfig, TrainConfig
from titaninfra.config.train import resolve_prefetch_depth


@pytest.mark.parametrize("loading", ["streaming", "full_preload"])
def test_loss_count_requires_the_ordinary_chunked_wrapper(loading):
    plain = train(data_loading=loading)
    assert plain.chunked_loss is False and plain.loss_num_chunks == 1
    assert TrainConfig.model_validate_json(plain.model_dump_json()) == plain
    message = r"train\.loss_num_chunks=4.*train\.chunked_loss=True"
    with pytest.raises(ValidationError, match=message):
        train(data_loading=loading, loss_num_chunks=4)
    with pytest.raises(ValidationError, match=message):
        plain.loss_num_chunks = 4
    assert plain.loss_num_chunks == 1 and "loss_num_chunks" not in plain.model_fields_set
    active = plain.model_copy(update={"chunked_loss": True, "loss_num_chunks": 4})
    with pytest.raises(ValidationError, match=message):
        active.model_copy(update={"chunked_loss": False})
    assert TrainConfig.from_manifest(active.model_dump()) == active
    assert active.model_copy(update={"chunked_loss": False, "loss_num_chunks": 1}) == plain

    archived = plain.model_dump(mode="json") | {"loss_num_chunks": 4}
    original = json.dumps(archived)
    with pytest.raises(ValidationError, match=message):
        TrainConfig.model_validate_json(original)
    assert TrainConfig.from_manifest(archived) == plain
    assert json.dumps(archived) == original
    with pytest.raises(ValidationError, match="loss_num_chunks"):
        TrainConfig.from_manifest(archived | {"loss_num_chunks": 0})


@pytest.mark.parametrize(
    ("options", "field", "invalid", "message"),
    [
        ({"state_dtype": "bf16"}, "implementation", "foreach", "bf16.*foreach"),
        ({"implementation": "for-loop"}, "state_dtype", "bf16", "bf16.*for-loop"),
        ({}, "implementation", "fused_opt_states_bf16", "fused_opt_states_bf16.*fp32"),
        (
            {"state_dtype": "bf16", "implementation": "fused_opt_states_bf16"},
            "state_dtype",
            "fp32",
            "fused_opt_states_bf16.*fp32",
        ),
        ({"name": "MuonAdamW"}, "state_dtype", "bf16", "MuonAdamW.*state_dtype"),
        ({"state_dtype": "bf16"}, "name", "MuonAdamW", "MuonAdamW.*state_dtype"),
    ],
)
def test_incompatible_moment_policy_is_rejected_on_every_edit_path(options, field, invalid, message):
    original = train(optimizer=options)
    explicit = original.model_dump(exclude_unset=True)
    manifest = original.model_dump()
    assert TrainConfig.from_manifest(manifest) == original
    # A different tag replaces the complete branch. Editing a single numeric
    # choice must also recheck the unchanged implementation and state policy.
    change = {field: invalid}
    if field == "name":
        change = {**explicit["optimizer"], **_MUON_DEFAULTS, **change}
    for source, read in ((explicit, TrainConfig.model_validate), (manifest, TrainConfig.from_manifest)):
        with pytest.raises(ValidationError, match=message):
            read({**source, "optimizer": {**source["optimizer"], **change}})
    with pytest.raises(ValidationError, match=message):
        original.model_copy(update={"optimizer": change})
    with pytest.raises(ValidationError, match=message):
        if field == "name":
            original.optimizer = change
        else:
            setattr(original.optimizer, field, invalid)
    assert original.model_dump(exclude_unset=True) == explicit


def test_moment_policy_can_change_atomically_with_its_implementation():
    original = train(optimizer={"implementation": "foreach"})
    updated = original.model_copy(
        update={"optimizer": {"state_dtype": "bf16", "implementation": "fused_opt_states_bf16"}}
    )
    assert TrainConfig.model_validate_json(updated.model_dump_json()) == updated
    assert updated.optimizer.state_dtype == "bf16"
    assert original.optimizer.implementation == "foreach"
    assert original.optimizer.state_dtype == "fp32"


@pytest.mark.parametrize(
    "field,value",
    [
        *_MUON_DEFAULTS.items(),
        ("muon_lr", 0.08),
        ("muon_nesterov", False),
        ("muon_ns_steps", 6),
        ("muon_qk_clip_tau", None),
        ("muon_ns_inductor_deterministic", None),
        ("dist_muon_compile_ns", None),
        ("dist_muon_ns_backend", None),
        ("max_nccl_ctas_for_comms", None),
    ],
)
def test_adamw_rejects_even_explicit_muon_defaults(field, value):
    recipe = train()
    before = recipe.model_dump_json()
    assert field not in recipe.optimizer.model_dump()
    assert field not in recipe.optimizer.model_fields_set
    with pytest.raises(ValidationError, match=field) as error:
        train(optimizer={field: value})
    assert error.value.errors()[0]["loc"] == ("optimizer", "AdamW", field)
    with pytest.raises(ValidationError, match=field):
        recipe.model_copy(update={"optimizer": {field: value}})
    with pytest.raises(ValidationError, match=field):
        setattr(recipe.optimizer, field, value)
    assert recipe.model_dump_json() == before and field not in recipe.optimizer.model_fields_set


def test_adamw_migrates_only_the_complete_historical_muon_block():
    recipe = train()
    current = recipe.model_dump(mode="json")
    assert not set(_MUON_DEFAULTS).intersection(current["optimizer"])
    assert TrainConfig.model_validate_json(recipe.model_dump_json()) == recipe
    # The signed input predates the two tagged choices. Keep its original
    # names and values independent of the new models' resolved defaults.
    archived = {
        "local_batch_size": 1,
        "global_batch_size": -1,
        "seq_len": 4096,
        "max_grad_norm": 1.0,
        "optimizer_name": "AdamW",
        "optimizer_implementation": "fused",
        "optimizer_state_dtype": "fp32",
        "lr": 1e-4,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.1,
        "warmup_steps": 200,
        "min_lr_ratio": 0.1,
        "lr_decay_type": "cosine",
    }
    legacy = dict(archived, **_MUON_DEFAULTS, muon_qk_clip_tau=None)
    original = json.dumps(legacy)
    with pytest.raises(ValidationError, match="muon_lr"):
        TrainConfig.model_validate(legacy)
    assert TrainConfig.from_manifest(legacy).model_dump(mode="json") == current
    for key, value in (("muon_lr", 1e-4), ("muon_nesterov", 1), ("muon_ns_steps", 5.0), ("muon_qk_clip_tau", 1)):
        with pytest.raises(ValidationError, match=key):
            TrainConfig.from_manifest(legacy | {key: value})
    with pytest.raises(ValidationError, match="muon_lr"):
        TrainConfig.from_manifest(archived | {"muon_lr": 0.02})
    assert json.dumps(legacy) == original
    with pytest.raises(ValidationError, match="muon_lr"):
        recipe.model_copy(update={"optimizer": {**_OPTIMIZER_DEFAULTS, "name": "MuonAdamW"}})
    active = recipe.model_copy(update={"optimizer": {**_OPTIMIZER_DEFAULTS, "name": "MuonAdamW", **_MUON_DEFAULTS}})
    assert isinstance(active.optimizer, MuonAdamWConfig) and isinstance(recipe.optimizer, AdamWConfig)
    assert TrainConfig.from_manifest(active.model_dump()) == active
    assert active.optimizer.model_dump(include=set(_MUON_DEFAULTS)) == _MUON_DEFAULTS


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("optimizer_name", "AdamW"),
        ("lr", 1e-4),
        ("optimizer_implementation", "fused"),
        ("optimizer_state_dtype", "fp32"),
        ("warmup_steps", 200),
        ("lr_decay_type", "cosine"),
        ("min_lr_ratio", 0.1),
    ],
)
def test_nested_choices_reject_duplicate_flat_sources_even_when_equal(field, value):
    recipe = train()
    values = recipe.model_dump(mode="json")
    mixed = {**values, field: value}
    with pytest.raises(ValidationError, match=field):
        TrainConfig.model_validate(mixed)
    with pytest.raises(ValueError):
        TrainConfig.from_manifest(mixed)
    with pytest.raises(ValidationError, match=field):
        recipe.model_copy(update={field: value})
    assert recipe.model_dump(mode="json") == values


@pytest.mark.parametrize("field", ["lr", "muon_lr"])
@pytest.mark.parametrize("bad", [0, -1e-6, True, float("nan"), float("inf"), float("-inf")])
def test_rates_require_finite_positive_numbers(field, bad):
    recipe = train(optimizer={"name": "MuonAdamW", "lr": 1e-8, "muon_lr": 1e-8})
    values = recipe.model_dump(exclude_unset=True)
    with pytest.raises(ValidationError, match=field):
        TrainConfig(**{**values, "optimizer": {**values["optimizer"], field: bad}})
    with pytest.raises(ValidationError, match=field):
        recipe.model_copy(update={"optimizer": {field: bad}})
    with pytest.raises(ValidationError, match=field):
        setattr(recipe.optimizer, field, bad)
    assert recipe.model_dump(exclude_unset=True) == values
    assert TrainConfig.model_validate_json(recipe.model_dump_json()) == recipe


@pytest.mark.parametrize("bad", [True, -0.01, float("inf"), float("nan")])
def test_layer_rates_may_be_zero_but_not_negative_or_nonfinite(bad):
    recipe = train(optimizer={"layer_lr_overrides": {"layer": 0.0, "head": 0.25}})
    with pytest.raises(ValidationError, match="layer_lr_overrides"):
        train(optimizer={"layer_lr_overrides": {"layer": bad}})
    with pytest.raises(ValidationError, match="layer_lr_overrides"):
        recipe.model_copy(update={"optimizer": {"layer_lr_overrides": {"layer": bad}}})
    changed = recipe.model_copy(update={"optimizer": {"layer_lr_overrides": {"head": 1.0}}})
    assert changed.optimizer.layer_lr_overrides == {"head": 1.0}
    assert recipe.optimizer.layer_lr_overrides == {"layer": 0.0, "head": 0.25}


def test_layer_rates_accept_read_only_mappings_and_keep_pattern_order():
    rates = MappingProxyType({"head": 0.0, ".*": 0.25})
    recipe = train(optimizer={"layer_lr_overrides": rates})
    assert list(recipe.optimizer.layer_lr_overrides.items()) == list(rates.items())
    assert train().model_copy(update={"optimizer": {"layer_lr_overrides": rates}}) == recipe
    assert TrainConfig.model_validate_json(recipe.model_dump_json()) == recipe


@pytest.mark.parametrize(
    "rates",
    [{" ": 1}, {"(": 1}, {1: 1}, {"head": True}, {"head": -1}, {"head": float("nan")}, {"head": float("inf")}],
)
def test_read_only_layer_rates_reject_invalid_inputs_before_coercion(rates):
    recipe = train(optimizer={"layer_lr_overrides": {"head": 0.25}})
    before = recipe.model_dump_json()
    update = {"optimizer": {"layer_lr_overrides": MappingProxyType(rates)}}
    with pytest.raises(ValidationError, match="layer_lr_overrides"):
        train(**update)
    with pytest.raises(ValidationError, match="layer_lr_overrides"):
        recipe.model_copy(update=update)
    assert recipe.model_dump_json() == before


@pytest.mark.parametrize(
    ("field", "valid", "invalid"),
    [
        ("global_batch_size", -1, -2),
        ("global_batch_size", 1, 0),
        ("global_batch_size", 1, True),
        ("global_batch_size", 1, 1.5),
        ("local_batch_size", 1, True),
        ("eval_steps", -1, -2),
        ("eval_steps", 1, 0),
        ("prefetch_depth", 1, 0),
        ("prefetch_depth", 64, 65),
        ("prefetch_depth", 2, True),
        ("steps", 1, True),
        ("log_interval", 1, 0),
        ("ckpt_interval", 1, 0),
        ("grain_checkpoint_hash_workers", 8, 9),
        ("comm_init_timeout_seconds", 1, 0),
        ("async_checkpoint", "disabled", "background"),
        ("wandb_mode", "offline", "offlien"),
    ],
)
def test_field_boundaries_on_build_reload_and_override(field, valid, invalid):
    recipe = train(**{field: valid})
    reloaded = TrainConfig.model_validate_json(recipe.model_dump_json())
    assert getattr(reloaded, field) == valid
    for build in (lambda: train(**{field: invalid}), lambda: reloaded.model_copy(update={field: invalid})):
        with pytest.raises(ValidationError, match=field) as error:
            build()
        assert error.value.errors()[0]["loc"] == (field,)
    assert getattr(reloaded, field) == valid


@pytest.mark.parametrize(
    ("owner", "tag", "field", "valid", "invalid"),
    [
        ("scheduler", "cosine", "warmup_steps", 0, -1),
        ("scheduler", "cosine", "warmup_ratio", 1.0, 0.0),
        ("optimizer", "AdamW", "beta1", 0.0, 1.0),
        ("optimizer", "AdamW", "beta2", 0.99, 1.0),
        ("optimizer", "AdamW", "eps", 1e-8, float("inf")),
        ("optimizer", "AdamW", "weight_decay", 0, True),
    ],
)
def test_choice_boundaries_on_build_reload_and_override(owner, tag, field, valid, invalid):
    recipe = train(**{owner: {field: valid}})
    reloaded = TrainConfig.model_validate_json(recipe.model_dump_json())
    assert getattr(getattr(reloaded, owner), field) == valid
    change = {owner: {field: invalid}}
    with pytest.raises(ValidationError, match=field) as built:
        train(**change)
    assert built.value.errors()[0]["loc"] == (owner, tag, field)
    with pytest.raises(ValidationError, match=field) as edited:
        reloaded.model_copy(update=change)
    assert edited.value.errors()[0]["loc"] == (owner, field)
    assert reloaded == recipe


def test_parent_rechecks_mutated_optimizer_constraints_and_rule_values():
    npu = train(use_torchtitan_npu=True)
    assert npu.uses_grain
    npu.optimizer.adamw_moment_cpu_offload_fraction = 0.5
    with pytest.raises(ValidationError, match="adamw_moment_cpu_offload_fraction"):
        npu.model_copy(update={"steps": 4})
    rules = train(optimizer={"layer_lr_overrides": {"head": 1.0}})
    rules.optimizer.layer_lr_overrides["head"] = True
    with pytest.raises(ValidationError, match="layer_lr_overrides"):
        rules.model_copy(update={"steps": 4})


def test_ordinary_vision_groups_require_streaming():
    controls = {"backbone": {"freeze": True}}
    with pytest.raises(ValidationError, match="vision_training.*streaming"):
        train(data_loading="full_preload", vision_training=controls)
    recipe = train(vision_training=controls)
    with pytest.raises(ValidationError, match="vision_training.*streaming"):
        recipe.data_loading = "full_preload"
    assert recipe.uses_grain and recipe.vision_training.backbone.freeze


def test_nested_edits_keep_explicit_defaults_and_validate_the_parent():
    recipe = train(
        scheduler={"warmup_ratio": 0.1},
        vision_training={"backbone": {"freeze": False, "lr_multiplier": 0.1}, "connector": {"freeze": True}},
        logging={"metrics": {"interval": 2}, "profiling": {"kineto": False}},
    )
    copied = recipe.model_copy(update={"vision_training": {"backbone": {"lr_multiplier": 0.25}}}, deep=True)
    assert copied.vision_training.backbone.freeze is False
    assert copied.vision_training.backbone.lr_multiplier == 0.25
    assert recipe.vision_training.backbone.lr_multiplier == 0.1
    assert copied.vision_training.connector == recipe.vision_training.connector
    assert copied.model_fields_set == recipe.model_fields_set
    assert copied.logging.model_fields_set == {"metrics", "profiling"}
    assert copied.logging.profiling.model_fields_set == {"kineto"}
    assert not copied.model_fields_set.intersection({"steps", "log_interval"})
    assert (
        "warmup_steps" not in copied.scheduler.model_fields_set and "warmup_ratio" in copied.scheduler.model_fields_set
    )
    with pytest.raises(ValidationError, match="freeze_params"):
        copied.model_copy(update={"freeze_params": ["vision_encoder"]})
    with pytest.raises(ValidationError, match="lr_multiplier") as error:
        copied.model_copy(update={"vision_training": {"backbone": {"lr_multiplier": 0}}})
    assert error.value.errors()[0]["loc"] == ("vision_training", "backbone", "lr_multiplier")
    assert copied.vision_training.backbone.lr_multiplier == 0.25


def test_omitted_defaults_stay_implicit_through_edits_and_failed_assignment():
    recipe = train(
        scheduler={"warmup_ratio": 0.2}, grain_budget_policy="cumulative", moe_bias_schedule={"calibration_steps": 3}
    )
    old = recipe.model_fields_set.copy()
    assert recipe.grain_phased
    with pytest.raises(ValidationError, match="calibration_steps"):
        recipe.steps = 100
    assert recipe.model_fields_set == old
    assert recipe.grain_phased
    changed = recipe.model_copy(update={"moe_bias_schedule": {"calibration_multiplier": 12.0}})
    assert changed.model_fields_set == old
    assert changed.moe_bias_schedule.calibration_steps == 3
    assert changed.grain_phased
    with pytest.raises(ValidationError, match="warmup_steps.*warmup_ratio"):
        changed.model_copy(update={"scheduler": {"warmup_steps": 0}})
    steps = changed.model_copy(update={"scheduler": {"warmup_ratio": None, "warmup_steps": 0}})
    assert steps.scheduler.warmup_steps == 0 and steps.grain_phased
    assert TrainConfig.model_validate_json(steps.model_dump_json()).grain_phased


def test_legacy_prefetch_roundtrip_and_conflicting_override():
    source = train().model_dump() | {"prefetch_factor": 5}
    cfg = TrainConfig.from_manifest(source)
    assert source["prefetch_factor"] == 5 and "prefetch_depth" not in source
    for sparse in (True, False):
        payload = cfg.model_dump_json(exclude_unset=sparse)
        assert "prefetch_factor" not in payload
        restored = TrainConfig.model_validate_json(payload)
        assert resolve_prefetch_depth(restored) == 5
        assert resolve_prefetch_depth(restored.model_copy(update={"prefetch_depth": 4})) == 4
    with pytest.raises(ValueError, match="prefetch"):
        TrainConfig.from_manifest(source | {"prefetch_depth": 4})


@pytest.mark.parametrize(
    ("name", "invalid"),
    [
        ("num_workers", -1),
        ("num_workers", 65),
        ("num_workers", None),
        ("num_workers", 1.0),
        ("num_workers", False),
        ("worker_cpu_cores", 0),
        ("worker_cpu_cores", True),
        ("worker_cpu_cores", "2"),
        ("multimodal_worker_cpu_ratio", 0),
        ("multimodal_worker_cpu_ratio", True),
        ("multimodal_worker_cpu_ratio", None),
        ("multimodal_worker_cpu_ratio", float("nan")),
        ("multimodal_worker_cpu_ratio", float("inf")),
    ],
)
def test_archive_checks_worker_values_before_discarding_them(name, invalid):
    payload = train().model_dump(mode="json") | {name: invalid}
    for backend in ("grain", "in_memory", "torchtitan"):
        archive = payload | {"data_backend": backend}
        with pytest.raises(ValueError, match=rf"Invalid saved train\.{name}"):
            TrainConfig.from_manifest(archive)
        assert archive[name] is invalid


def test_archived_full_preload_discards_only_inactive_worker_fields():
    inline = train(data_loading="full_preload")
    payload = inline.model_dump(mode="json") | {"num_workers": 0, "worker_cpu_cores": None}
    restored = TrainConfig.from_manifest(payload)
    assert restored == inline
    assert restored.model_dump(mode="json") == inline.model_dump(mode="json")
    streaming = restored.model_copy(update={"data_loading": "streaming"})
    assert streaming.uses_grain and streaming.prefetch_depth == 2
    assert "prefetch_depth" not in streaming.model_fields_set


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("grain_device_memory_budget", 256 << 20),
        ("grain_max_bytes", 0),
        ("grain_max_pixels", 1024),
        ("grain_checkpoint_hash_workers", 4),
        ("grain_checkpoint_hash_workers", 8),
    ],
)
def test_grain_budgets_require_the_grain_consumer(name, value):
    recipe = train(**{name: value})
    assert getattr(recipe, name) == value
    with pytest.raises(ValidationError, match=name):
        recipe.data_loading = "full_preload"
    assert recipe.data_loading == "streaming"
    inline = train(data_loading="full_preload")
    payload = inline.model_dump(mode="json") | {name: value}
    with pytest.raises(ValidationError, match=name):
        TrainConfig.model_validate(payload)
    with pytest.raises(ValidationError, match=name):
        TrainConfig.from_manifest(payload)
    legacy = dict(payload, data_backend="in_memory")
    del legacy["data_loading"]
    original = json.dumps(legacy)
    assert TrainConfig.from_manifest(legacy) == inline
    assert json.dumps(legacy) == original


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_workers", 4),
        ("prefetch_factor", 2),
        ("prefetch_depth", 2),
        ("worker_cpu_cores", 2),
        ("multimodal_worker_cpu_ratio", 1.0),
    ],
)
def test_full_preload_rejects_grain_workers_before_launch(name, value):
    current = train(data_loading="full_preload")
    with pytest.raises(ValidationError, match=name):
        train(data_loading="full_preload", **{name: value})
    with pytest.raises(ValidationError, match=name):
        current.model_copy(update={name: value})
    with pytest.raises(ValidationError, match=name):
        setattr(current, name, value)
    assert name not in current.model_fields_set
    payload = current.model_dump(mode="json") | {name: value}
    with pytest.raises(ValidationError, match=name):
        TrainConfig.from_manifest(payload)
    # Worker options are rejected before the old backend alias. Prefetch
    # options are checked after the alias.
    first = "data_backend" if name in {"prefetch_factor", "prefetch_depth"} else name
    for backend in ("in_memory", "torchtitan"):
        archive = dict(payload, data_backend=backend)
        del archive["data_loading"]
        original = json.dumps(archive)
        with pytest.raises(ValidationError, match=rf"Remove train\.{first}"):
            TrainConfig.model_validate_json(original)
        assert TrainConfig.from_manifest(archive) == current
        assert json.dumps(archive) == original


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("persistent_workers", False),
        ("pin_memory", True),
        ("image_decode_workers", 4),
        ("image_decode_prefetch", 2),
        ("skip_corrupted_samples", False),
        ("max_consecutive_errors", 10),
    ],
)
def test_retired_loader_switches_only_enter_through_historical_reader(name, value):
    assert name not in TrainConfig.model_fields
    for backend, loading in (("grain", "streaming"), ("in_memory", "full_preload")):
        cfg = train(data_loading=loading)
        old = cfg.model_dump(mode="json") | {name: value, "data_backend": backend}
        del old["data_loading"]
        with pytest.raises(ValidationError, match=name):
            TrainConfig.model_validate(old)
        with pytest.raises(ValidationError, match=name):
            cfg.model_copy(update={name: value})
        assert TrainConfig.from_manifest(old) == cfg
        assert old[name] == value


def test_legacy_manifest_has_a_closed_list_of_retired_keys():
    fields = train(data_loading="full_preload").model_dump(exclude_unset=True)
    del fields["data_loading"]
    legacy = dict(fields, data_backend="torchtitan", ckpt_dir="saved", train_on_inputs=False, encoder_mode="jinja")
    original = legacy.copy()
    with pytest.raises(ValidationError, match="data_backend"):
        TrainConfig.model_validate_json(json.dumps(legacy))
    with pytest.raises(ValidationError, match="train_on_inputs"):
        TrainConfig.model_validate({**fields, "train_on_inputs": False})
    restored = TrainConfig.from_manifest(legacy)
    assert legacy == original
    assert restored.ckpt_subdir == "saved" and restored.data_loading == "full_preload"
    assert not {"train_on_inputs", "encoder_mode", "ckpt_dir"}.intersection(restored.model_dump())
    with pytest.raises(ValidationError, match="ckpt_dir.*ckpt_subdir"):
        TrainConfig.from_manifest({**legacy, "ckpt_subdir": "other"})
    with pytest.raises(ValidationError, match="learing_rate"):
        TrainConfig.from_manifest({**legacy, "learing_rate": 0.01})
    with pytest.raises(ValidationError, match="learing_rate"):
        restored.model_copy(update={"learing_rate": 0.01})
    with pytest.raises(ValidationError, match="retired data options"):
        TrainConfig.from_manifest({**legacy, "predownload": 64})


def test_identity_edits_keep_the_bound_resources_and_project():
    recipe = train(logging={"project": "demo", "diagnostics": {"resources": {"enabled": True}}})
    recipe.logging.run_id = "first"
    assert recipe.logging.diagnostics.resources.enabled
    assert "resources" not in recipe.logging.model_fields_set
    copied = recipe.model_copy(update={"optimizer": {"lr": 3e-4}})
    assert copied.logging.diagnostics.resources == recipe.logging.diagnostics.resources
    assert copied.logging.diagnostics.resources.enabled and copied.logging.run_id == "first"
    assert copied.wandb_project == "demo" and "wandb_project" not in copied.model_fields_set


def test_identity_edits_on_default_logging_survive_parent_edits():
    recipe = train()
    assert "logging" not in recipe.model_fields_set
    recipe.logging.run_id = "first"
    recipe.logging.attempt = 2
    sparse = type(recipe).model_validate_json(recipe.model_dump_json(exclude_unset=True))
    assert sparse.logging.run_id == "first" and sparse.logging.attempt == 2
    assert "logging" not in recipe.model_fields_set
    assert "logging" not in recipe.model_dump(exclude_unset=True, exclude={"logging"})
    assert recipe.model_dump(exclude_unset=True, include={"logging": {"attempt"}}) == {"logging": {"attempt": 2}}
    with pytest.raises(ValidationError, match="project"):
        recipe.logging.project = "lab"
    scoped = recipe.model_copy(update={"logging": {"project": "lab"}})
    copied = scoped.model_copy(update={"steps": 2})
    assert copied.logging.run_id == "first" and copied.logging.attempt == 2
    assert copied.logging.project == copied.wandb_project == "lab"
    assert copied.logging.model_fields_set == {"project", "run_id", "attempt"}
    assert recipe.logging.project is None
