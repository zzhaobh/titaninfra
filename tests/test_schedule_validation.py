"""W342 schedule validation at recipe, edit and manifest boundaries."""

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_train_config
from titaninfra.config import (
    BlockMetricsConfig,
    CheckpointSchedule,
    LoggingConfig,
    MetricQueueConfig,
    MetricsConfig,
    MoEHealthConfig,
    PeriodicDiagnosticsConfig,
    ProbeConfig,
    ProfilingConfig,
    ResourceMonitorConfig,
    RLDiagnosticsConfig,
    RolloutParityConfig,
    TensorBoardConfig,
    TrainConfig,
)
from titaninfra.config.schedule import resolve_schedule


@pytest.mark.parametrize("model", [MetricsConfig, CheckpointSchedule, PeriodicDiagnosticsConfig, ProbeConfig])
@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_schedule_intervals_are_positive_update_counts(model, bad):
    valid = model(interval=1)
    with pytest.raises(ValidationError, match="interval"):
        model.model_validate({"interval": bad})
    with pytest.raises(ValidationError, match="interval"):
        valid.model_copy(update={"interval": bad})
    assert valid.interval == 1


@pytest.mark.parametrize("name", ["moe_health", "sv_entropy", "weight_norm"])
@pytest.mark.parametrize("sparse", [False, True])
def test_inherited_probe_interval_rechecked_on_parent_and_child_edits(name, sparse):
    params = {"interval": 3, name: {"enabled": True, "offset": 2}}
    probes = PeriodicDiagnosticsConfig(**params)
    assert getattr(probes, name).interval is None
    with pytest.raises(ValidationError, match=rf"{name}.offset=2.*interval=2"):
        probes.model_copy(update={"interval": 2})
    with pytest.raises(ValidationError, match=rf"{name}.offset=3.*interval=3"):
        PeriodicDiagnosticsConfig(interval=3, **{name: {"offset": 3}})
    with pytest.raises(ValidationError, match="offset=2.*interval=2"):
        probes.model_copy(update={name: {"interval": 2}})
    explicit = probes.model_copy(update={name: {"interval": 4}, "interval": 1})
    assert getattr(explicit, name).interval == 4

    train = make_test_train_config(logging={"diagnostics": params})
    restored = TrainConfig.model_validate_json(train.model_dump_json(exclude_unset=sparse))
    assert resolve_schedule(restored) == resolve_schedule(train)
    assert getattr(resolve_schedule(restored).due(2), name)
    with pytest.raises(ValidationError, match=rf"{name}.offset=2.*interval=2") as exc:
        restored.model_copy(update={"logging": {"diagnostics": {"interval": 2}}})
    assert exc.value.errors()[0]["loc"] == ("logging", "diagnostics")
    assert getattr(resolve_schedule(restored).diagnostics, name).interval == 3


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("name", ["moe_health", "sv_entropy", "weight_norm"])
@pytest.mark.parametrize("pinned", [False, True])
def test_parent_interval_edit_after_reload_preserves_matching_explicit_values(name, pinned, sparse):
    probe = {"enabled": True}
    if pinned:
        probe["interval"] = 10
    original = make_test_train_config(logging={"diagnostics": {"interval": 10, name: probe}})
    patch = {"logging": {"diagnostics": {"interval": 20}}}
    expected = resolve_schedule(original.model_copy(update=patch))
    contents = original.model_dump(mode="json", exclude_unset=sparse)
    logging = contents["logging"]
    if sparse:
        assert "_inherited_intervals" not in logging
        assert logging["diagnostics"][name] == probe
    else:
        assert logging["diagnostics"] == resolve_schedule(original).diagnostics.model_dump(mode="json")
        assert (name in logging["_inherited_intervals"]) is not pinned
    for restored in (
        TrainConfig.model_validate(contents),
        TrainConfig.model_validate_json(original.model_dump_json(exclude_unset=sparse)),
    ):
        assert restored.model_dump(mode="json", exclude_unset=sparse) == contents
        updated = restored.model_copy(update=patch)
        assert resolve_schedule(updated) == expected
        assert getattr(expected.diagnostics, name).interval == (10 if pinned else 20)
        assert getattr(expected.due(10), name) is pinned
        assert getattr(expected.due(20), name)
        assert getattr(resolve_schedule(restored).diagnostics, name).interval == 10


@pytest.mark.parametrize("sparse", [False, True])
def test_retired_diagnostics_cannot_override_a_typed_schedule(sparse):
    original = make_test_train_config(logging={"diagnostics": {"sv_entropy": {"interval": 10}}})
    restored = TrainConfig.model_validate_json(original.model_dump_json(exclude_unset=sparse))
    for patch in ({"sv_entropy_interval": 10}, {"diagnostics": {"sv_entropy_interval": 10}}):
        with pytest.raises(ValidationError, match="sv_entropy_interval|train.diagnostics"):
            restored.model_copy(update=patch)
    assert resolve_schedule(restored).diagnostics.sv_entropy.interval == 10


def test_older_full_schedule_with_no_inheritance_record_keeps_its_concrete_periods():
    original = make_test_train_config(logging={"diagnostics": {"interval": 10, "weight_norm": {"enabled": True}}})
    older = original.model_dump()
    older["logging"].pop("_inherited_intervals")
    restored = TrainConfig.model_validate(older)
    assert resolve_schedule(restored) == resolve_schedule(original)
    assert restored.model_dump() == older
    changed = restored.model_copy(update={"logging": {"diagnostics": {"interval": 20}}})
    assert resolve_schedule(changed).diagnostics.weight_norm.interval == 10


@pytest.mark.parametrize("marker", [None, [], "weight_norm", ["unknown"], ["sv_entropy", "sv_entropy"], [True]])
def test_invalid_inheritance_metadata_rejected(marker):
    original = make_test_train_config(logging={"diagnostics": {"interval": 10}})
    fields = original.model_dump()
    fields["logging"]["_inherited_intervals"] = marker
    with pytest.raises(ValidationError, match="_inherited_intervals"):
        TrainConfig.model_validate(fields)
    with pytest.raises(ValidationError, match="_inherited_intervals"):
        LoggingConfig.model_validate(fields["logging"])


def test_inheritance_metadata_requires_consistent_complete_effective_schedule():
    original = make_test_train_config(logging={"diagnostics": {"interval": 10}})
    fields = original.model_dump()
    fields["logging"]["diagnostics"]["weight_norm"]["interval"] = 11
    with pytest.raises(ValidationError, match="weight_norm.interval.*diagnostics.interval"):
        TrainConfig.model_validate(fields)
    fields = original.model_dump()
    fields["logging"]["diagnostics"]["sv_entropy"].pop("offset")
    with pytest.raises(ValidationError, match="_inherited_intervals.*complete"):
        TrainConfig.model_validate(fields)
    fields = original.model_dump()
    fields["logging"]["_inherited_intervals"] = ["weight_norm"]
    fields["logging"]["diagnostics"]["moe_health"]["interval"] = None
    with pytest.raises(ValidationError, match="_inherited_intervals.*complete"):
        TrainConfig.model_validate(fields)
    fields = original.model_dump()
    fields["diagnostics"] = {"sv_entropy_interval": 10}
    with pytest.raises(ValidationError, match="train.diagnostics"):
        TrainConfig.model_validate(fields)
    with pytest.raises(ValidationError, match="_inherited_intervals") as error:
        original.model_copy(update={"logging": original.model_dump()["logging"]})
    assert error.value.errors()[0]["loc"] == ("logging", "_inherited_intervals")


def test_probe_interval_can_be_pinned_and_reset_after_reload():
    recipe = make_test_train_config(logging={"diagnostics": {"interval": 10}})
    pinned = recipe.model_copy(update={"logging": {"diagnostics": {"weight_norm": {"interval": 10}}}})
    restored = TrainConfig.model_validate_json(pinned.model_dump_json())
    reset = restored.model_copy(update={"logging": {"diagnostics": {"weight_norm": {"interval": None}}}})
    patch = {"logging": {"diagnostics": {"interval": 20}}}
    assert resolve_schedule(restored.model_copy(update=patch)).diagnostics.weight_norm.interval == 10
    assert resolve_schedule(reset.model_copy(update=patch)).diagnostics.weight_norm.interval == 20


def test_interval_conflicts_and_single_sided_manifest_edits():
    metrics = {"metrics": {"interval": 3, "flush_interval_seconds": 2}}
    pattern = r"log_interval=4.*logging.metrics.interval=3"
    with pytest.raises(ValidationError, match=pattern):
        make_test_train_config(log_interval=4, logging=metrics)
    nested = make_test_train_config(logging=metrics)
    with pytest.raises(ValidationError, match=pattern):
        nested.model_copy(update={"log_interval": 4})
    assert nested.log_interval == 3

    matching = make_test_train_config(log_interval=3, logging=metrics)
    restored = TrainConfig.model_validate_json(matching.model_dump_json())
    assert resolve_schedule(restored) == resolve_schedule(matching)
    for first, second in ((4, 5), (1, 3)):
        old = restored.model_copy(update={"log_interval": first})
        assert old.log_interval == old.logging.metrics.interval == first
        new = old.model_copy(update={"logging": {"metrics": {"interval": second}}})
        assert new.log_interval == new.logging.metrics.interval == second
        assert new.logging.metrics.flush_interval_seconds == 2
    with pytest.raises(ValidationError, match=pattern):
        restored.model_copy(update={"log_interval": 4, "logging": metrics})
    with pytest.raises(ValidationError, match="interval") as exc:
        restored.model_copy(update={"logging": {"metrics": {"interval": 0}}})
    assert ("logging", "metrics", "interval") in {error["loc"] for error in exc.value.errors()}
    assert restored.log_interval == restored.logging.metrics.interval == 3


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("replacement", [None, CheckpointSchedule(interval=9)])
def test_replacing_checkpoint_discards_previous_schedule_mirrors(sparse, replacement):
    initial = {"enabled": False, "interval": 7, "save_first": True, "keep_latest_k": 4}
    recipe = make_test_train_config(logging={"enabled": False, "checkpoint": initial})
    restored = TrainConfig.model_validate_json(recipe.model_dump_json(exclude_unset=sparse))
    expected = make_test_train_config(logging={"enabled": False, "checkpoint": replacement})
    for source in (recipe, restored):
        updated = source.model_copy(update={"logging": {"checkpoint": replacement}})
        assert resolve_schedule(updated) == resolve_schedule(expected)
        assert updated.logging.save_weights
        assert not source.logging.save_weights and source.ckpt_interval == 7
        partial = source.model_copy(update={"logging": {"checkpoint": {"interval": 9}}})
        assert not partial.logging.save_weights and partial.ckpt_interval == 9
        assert partial.keep_latest_k == 4 and partial.enable_first_step_checkpoint


def test_logging_replacement_resets_mirrors_but_respects_new_explicit_inputs():
    recipe = make_test_train_config(logging={"checkpoint": {"interval": 7}, "metrics": {"interval": 4}})
    for source in (recipe, TrainConfig.model_validate_json(recipe.model_dump_json())):
        updated = source.model_copy(update={"logging": LoggingConfig(enabled=False), "ckpt_interval": 17})
        assert updated.ckpt_interval == 17
        assert updated.log_interval == MetricsConfig().interval
        with pytest.raises(ValidationError, match="ckpt_interval=17.*checkpoint.interval=9"):
            source.model_copy(update={"logging": {"checkpoint": CheckpointSchedule(interval=9)}, "ckpt_interval": 17})
    legacy = make_test_train_config(ckpt_interval=7, log_interval=4)
    preserved = legacy.model_copy(update={"logging": LoggingConfig(enabled=False)})
    assert (preserved.ckpt_interval, preserved.log_interval) == (7, 4)


def test_manifest_rebases_checkpoint_and_archive_switches():
    train = make_test_train_config(logging={"checkpoint": {"interval": 13}, "wandb": {"enabled": True}})
    restored = TrainConfig.model_validate(train.model_dump())
    edited = restored.model_copy(
        update={"logging": {"save_weights": False, "project": "lab", "wandb": {"enabled": False}}}
    )
    assert not edited.logging.save_weights and not resolve_schedule(edited).checkpoint.enabled
    assert not edited.enable_wandb and edited.wandb_project == "lab"
    restored_switches = edited.model_copy(
        update={"logging": {"checkpoint": {"enabled": True}}, "enable_wandb": True, "ckpt_interval": 1}
    )
    assert restored_switches.logging.wandb.enabled and restored_switches.logging.save_weights
    assert restored_switches.logging.checkpoint.interval == restored_switches.ckpt_interval == 1
    assert restored.logging.save_weights and restored.enable_wandb and restored.ckpt_interval == 13


@pytest.mark.parametrize("flag", ["last_save_model_only", "last_save_in_hf"])
def test_logs_only_rejects_requested_final_export_in_either_update_order(flag):
    logs_only = {"save_weights": False}
    export = {"last_save_model_only": True, flag: True}
    with pytest.raises(ValidationError, match="save_weights=False.*final"):
        make_test_train_config(data_loading="full_preload", logging=logs_only, **export)
    disabled = make_test_train_config(data_loading="full_preload", logging=logs_only)
    with pytest.raises(ValidationError, match="save_weights=False.*final"):
        disabled.model_copy(update=export)
    enabled = make_test_train_config(data_loading="full_preload", **export)
    with pytest.raises(ValidationError, match="save_weights=False.*final"):
        enabled.model_copy(update={"logging": logs_only})
    assert enabled.logging.save_weights and not disabled.last_save_model_only


def test_logging_aliases_preserve_explicit_choices_and_atomic_assignment():
    config = LoggingConfig(checkpoint={"enabled": False})
    assert not config.save_weights and "save_weights" not in config.model_fields_set
    with pytest.raises(ValidationError, match="save_weights=True.*checkpoint.enabled=False"):
        config.save_weights = True
    assert not config.save_weights and "save_weights" not in config.model_fields_set
    with pytest.raises(ValidationError, match="attempt"):
        config.attempt = False
    assert config.attempt is None
    config.attempt = 1
    assert config.attempt == 1 and not config.save_weights
    matching = LoggingConfig(save_weights=False, checkpoint={"enabled": False})
    assert matching.model_copy(update={"save_weights": True}).checkpoint.enabled
    copied = matching.model_copy(update={"checkpoint": {"enabled": True}})
    assert copied.save_weights and not copied.model_copy(update={"save_weights": False}).checkpoint.enabled
    with pytest.raises(ValidationError, match="checkpoint"):
        copied.model_copy(update={"checkpoint": "disabled"})
    with pytest.raises(ValidationError, match="resources"):
        LoggingConfig(resources={"enabled": False}, diagnostics={"resources": {"enabled": True}})


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("matching_alias", [False, True])
def test_standalone_logging_reload_retains_switch_ownership(sparse, enabled, matching_alias):
    resources = {"enabled": enabled, "queue_capacity": 17}
    aliases = {"save_weights": enabled} if matching_alias else {}
    config = LoggingConfig(checkpoint={"enabled": enabled}, diagnostics={"resources": resources}, **aliases)
    data = config.model_dump(exclude_unset=sparse)
    assert ("save_weights" in data) is matching_alias
    assert "resources" not in data
    restored = LoggingConfig.model_validate_json(config.model_dump_json(exclude_unset=sparse))
    assert ("save_weights" in restored.model_fields_set) is matching_alias
    assert restored.save_weights is enabled and restored.diagnostics.resources.enabled is enabled
    assert restored.diagnostics.resources.model_fields_set == set(resources)
    if matching_alias:
        restored.save_weights = not enabled
        assert restored.checkpoint.enabled is not enabled
    else:
        with pytest.raises(ValidationError, match="save_weights.*checkpoint.enabled"):
            restored.save_weights = not enabled
        assert restored.save_weights is enabled
    with pytest.raises(ValidationError, match="resources"):
        restored.model_copy(update={"resources": resources})
    updated = restored.model_copy(update={"diagnostics": {"resources": {"enabled": not enabled}}})
    assert updated.diagnostics.resources.queue_capacity == 17
    assert updated.diagnostics.resources.enabled is not enabled
    assert config.save_weights is enabled and config.diagnostics.resources.enabled is enabled


def test_diagnostic_patch_preserves_other_inputs_and_failed_edits_are_atomic():
    original = make_test_train_config(
        logging={
            "diagnostics": {
                "sv_entropy": {"enabled": True, "interval": 7},
                "resources": {"enabled": True, "queue_capacity": 12},
            }
        }
    )
    restored = TrainConfig.model_validate(original.model_dump())
    updated = restored.model_copy(
        update={
            "logging": {
                "diagnostics": {
                    "sv_entropy": {"interval": 9},
                    "resources": {"interval_seconds": 2},
                }
            }
        }
    )
    probes = resolve_schedule(updated).diagnostics
    assert probes.sv_entropy.enabled and probes.sv_entropy.interval == 9
    assert probes.resources.queue_capacity == 12 and probes.resources.interval_seconds == 2
    with pytest.raises(ValidationError, match="interval") as exc:
        updated.model_copy(update={"logging": {"diagnostics": {"sv_entropy": {"interval": 0}}}})
    assert exc.value.errors()[0]["loc"] == ("logging", "diagnostics", "sv_entropy", "interval")
    assert restored.logging.diagnostics.sv_entropy.interval == 7
    assert restored.logging.diagnostics.resources.interval_seconds == 5


@pytest.mark.parametrize(
    ("model", "field", "invalid"),
    [
        (LoggingConfig, "save_weights", 1),
        (LoggingConfig, "log_root", "  "),
        (LoggingConfig, "run_id", " "),
        (LoggingConfig, "log_intervl", 1),
        (MetricsConfig, "flush_interval_seconds", float("nan")),
        (MetricQueueConfig, "timeout_seconds", float("inf")),
        (RolloutParityConfig, "max_ulp", float("inf")),
        (ResourceMonitorConfig, "scrape_timeout_seconds", True),
        (BlockMetricsConfig, "accuracy", 0),
        (BlockMetricsConfig, "entropy", True),
        (LoggingConfig, "enabled", 1),
        (LoggingConfig, "preset", "debug"),
        (LoggingConfig, "resources", {}),
        (TensorBoardConfig, "enabled", 1),
        (MetricsConfig, "enabled", 0),
        (MoEHealthConfig, "loop_drift", "false"),
        (ProfilingConfig, "kineto", 1),
        (ProfilingConfig, "memory_snapshot", "yes"),
        (ProfilingConfig, "nsys_moe", 0),
        (ProfilingConfig, "nsys_range", "4:3"),
        (ProfilingConfig, "nsys_range", "0:2"),
        (ProfilingConfig, "nsys_range", "1:02"),
        (RLDiagnosticsConfig, "block_metrics", {}),
        (RLDiagnosticsConfig, "record_rollouts", 1),
        (RLDiagnosticsConfig, "resources", {}),
        (RLDiagnosticsConfig, "enable_profiling", False),
        (PeriodicDiagnosticsConfig, "block_metrics", True),
    ],
)
def test_invalid_switches_and_limits_rejected_at_input_and_copy(model, field, invalid):
    with pytest.raises(ValidationError, match=field):
        model(**{field: invalid})
    with pytest.raises(ValidationError, match=field):
        model().model_copy(update={field: invalid})


def test_profiler_period_covers_active_and_warmup_steps():
    config = ProfilingConfig(kineto=True, profile_freq=5, profile_active=2, profile_warmup=3)
    with pytest.raises(ValidationError, match="profile_freq=4.*profile_warmup=3.*profile_active=2"):
        config.model_copy(update={"profile_freq": 4})
    inactive = ProfilingConfig(kineto=False, profile_freq=4)
    with pytest.raises(ValidationError, match="profile_freq=4"):
        inactive.model_copy(update={"kineto": True})
    assert not inactive.kineto and config.profile_freq == 5


def test_typed_defaults_keep_old_cadences_and_independent_checkpoint():
    train = make_test_train_config(log_interval=13, ckpt_interval=7)
    policy = resolve_schedule(train)
    assert policy.enabled and policy.metrics.enabled and policy.tensorboard
    assert not policy.wandb and not policy.trackio
    assert policy.metrics.interval == 13 and not policy.due(1).metrics
    assert policy.due(13).metrics and policy.due(7).checkpoint
    assert policy.diagnostics.moe_health.loop_drift
    assert policy.diagnostics.moe_health.mode == "window"
    assert not policy.diagnostics.resources.enabled
    assert not policy.profiling.kineto and not policy.profiling.memory_snapshot
    assert not hasattr(LoggingConfig, "preset")
    assert {"enabled", "profiling", "rl", "tensorboard", "resources"}.isdisjoint(train.model_dump()["logging"])

    for candidate in (train, TrainConfig.model_validate_json(train.model_dump_json())):
        assert resolve_schedule(candidate, rl=True).metrics.interval == 1
        assert resolve_schedule(candidate, rl=True).due(1).metrics
    explicit = make_test_train_config(logging={"metrics": {"interval": 4}})
    assert not resolve_schedule(explicit, rl=True).due(3).metrics
    assert resolve_schedule(explicit, rl=True).due(4).metrics


@pytest.mark.parametrize("sparse", [False, True])
def test_master_switch_skips_probes_and_preserves_requested_values_across_reload(sparse):
    logging = LoggingConfig(
        enabled=False,
        metrics=MetricsConfig(interval=3),
        diagnostics=PeriodicDiagnosticsConfig(
            interval=3,
            moe_health=MoEHealthConfig(enabled=True, ep_reduce_interval=3),
            sv_entropy={"enabled": True},
            weight_norm={"enabled": True},
            resources=ResourceMonitorConfig(enabled=True, vllm_scrape=True, training_memory=True),
            block_metrics=BlockMetricsConfig(enabled=True),
        ),
        profiling=ProfilingConfig(kineto=True, memory_snapshot=True),
        rl=RLDiagnosticsConfig(
            record_rollouts=True,
            rollout_parquet=True,
            block_metrics=True,
            metric_queue=MetricQueueConfig(),
            record_gae_evidence=True,
            logprob_ulp=True,
            parity=RolloutParityConfig(mode="native"),
            inkling2_forward_probe=True,
            weight_ulp_sample_size=81,
        ),
        wandb={"enabled": True},
        trackio={"enabled": True},
        checkpoint=CheckpointSchedule(interval=5, save_first=True, save_last=True),
    )
    train = make_test_train_config(logging=logging, data_loading="streaming")
    restored = TrainConfig.model_validate_json(train.model_dump_json(exclude_unset=sparse))
    plan = resolve_schedule(restored)
    assert plan == resolve_schedule(train)
    assert not plan.enabled and not plan.has_metrics and not plan.metrics.enabled
    assert not plan.tensorboard and not plan.trackio and not plan.wandb
    probes = plan.diagnostics
    assert not probes.block_metrics.enabled
    assert not probes.resources.enabled and not probes.resources.vllm_scrape and not probes.resources.training_memory
    assert not probes.moe_health.loop_drift and not probes.moe_health.ep_reduce_interval
    assert not probes.moe_health.enabled and not probes.sv_entropy.enabled and not probes.weight_norm.enabled
    assert plan.profiling == ProfilingConfig()
    assert plan.rl == RLDiagnosticsConfig(weight_ulp_sample_size=81)
    for step in range(1, 8):
        due = plan.due(step, final=step == 7)
        assert not any((due.metrics, due.moe_health, due.sv_entropy, due.weight_norm, due.ep_reduce))
        assert due.checkpoint is (step in {1, 5, 7})

    requested = resolve_schedule(restored, effective=False)
    reenabled = resolve_schedule(restored.model_copy(update={"logging": {"enabled": True}}))
    assert requested.diagnostics == reenabled.diagnostics
    assert requested.profiling == reenabled.profiling == logging.profiling
    assert requested.rl == reenabled.rl == logging.rl
    assert reenabled.tensorboard and reenabled.wandb and reenabled.trackio
    assert reenabled.due(3).metrics and reenabled.due(3).moe_health and reenabled.due(3).ep_reduce
    assert reenabled.diagnostics.resources.training_memory and reenabled.diagnostics.resources.vllm_scrape
    assert reenabled.rl.needs_rollout_groups and reenabled.rl.metric_queue is not None
    assert not restored.logging.enabled and logging.diagnostics.moe_health.interval is None


@pytest.mark.parametrize("feature", ["moe_health", "sv_entropy", "weight_norm", "resources", "block_metrics"])
def test_probes_keep_their_sinks_without_periodic_scalars(feature):
    train = make_test_train_config(
        data_loading="streaming",
        logging={"metrics": {"enabled": False}, "trackio": {}, "wandb": {}, "checkpoint": {"enabled": False}},
    )
    plan = resolve_schedule(train)
    assert not plan.has_metrics and not plan.tensorboard and not plan.wandb and not plan.trackio
    assert not plan.due(10, final=True).checkpoint
    updated = train.model_copy(update={"logging": {"diagnostics": {feature: {"enabled": True}}}})
    with_probe = resolve_schedule(updated)
    assert with_probe.has_metrics and with_probe.tensorboard and with_probe.wandb and with_probe.trackio
    assert not with_probe.due(100).metrics
    assert getattr(with_probe.diagnostics, feature).enabled
    if feature in {"moe_health", "sv_entropy", "weight_norm"}:
        assert getattr(with_probe.due(100), feature)


def test_journal_can_keep_scalar_reports_without_any_sdk():
    train = make_test_train_config(
        logging={
            "tensorboard": {"enabled": False},
            "wandb": {"enabled": False},
            "trackio": {"enabled": False},
        }
    )
    plan = resolve_schedule(train)
    assert plan.has_metrics and plan.due(train.log_interval).metrics
    assert not plan.tensorboard and not plan.wandb and not plan.trackio
    queued = train.model_copy(update={"logging": {"rl": {"metric_queue": {"max_items": 3}}}})
    assert resolve_schedule(queued, rl=True).rl.metric_queue is None
    assert resolve_schedule(queued, effective=False, rl=True).rl.metric_queue.max_items == 3


def test_rl_artifacts_do_not_require_scalar_projection_and_drift_does_not_gate_counts():
    train = make_test_train_config(
        logging={
            "metrics": {"enabled": False},
            "rl": {"record_rollouts": True, "metric_queue": {"max_items": 12}},
        }
    )
    plan = resolve_schedule(train, rl=True)
    assert plan.rl.needs_rollout_groups and not plan.has_metrics
    assert not plan.tensorboard and plan.rl.metric_queue is None
    enabled = resolve_schedule(train.model_copy(update={"logging": {"rl": {"block_metrics": True}}}), rl=True)
    assert enabled.has_metrics and enabled.tensorboard and enabled.rl.metric_queue.max_items == 12
    assert enabled.rl.needs_rollout_groups

    moe = make_test_train_config(
        logging={
            "diagnostics": {
                "moe_health": {
                    "enabled": True,
                    "loop_drift": False,
                    "mode": "window",
                    "interval": 2,
                    "ep_reduce_interval": 3,
                }
            }
        }
    )
    plan = resolve_schedule(moe)
    assert plan.diagnostics.moe_health.mode == "window" and not plan.diagnostics.moe_health.loop_drift
    assert plan.due(2).moe_health and plan.due(3).ep_reduce


def test_profiler_sessions_are_exclusive_and_disabled_settings_are_recoverable():
    with pytest.raises(ValidationError, match="kineto.*nsys_range"):
        ProfilingConfig(kineto=True, nsys_range="5:7")
    nsys = ProfilingConfig(nsys_range="1:1", nsys_moe=True)
    with pytest.raises(ValidationError, match="kineto.*nsys_range"):
        nsys.model_copy(update={"kineto": True})
    train = make_test_train_config(data_loading="streaming", logging={"enabled": False, "profiling": nsys})
    assert resolve_schedule(train).profiling == ProfilingConfig()
    restored = TrainConfig.model_validate(train.model_dump())
    assert resolve_schedule(restored.model_copy(update={"logging": {"enabled": True}})).profiling == nsys


def test_model_schedule_rejects_only_effective_unsupported_features():
    from tests.conftest import make_test_model_config
    from titaninfra.config.schedule import validate_model_schedule

    model = make_test_model_config(name="deepseek_v3/16B", pp=2)
    for options in ({"block_metrics": True}, {"metric_queue": {"max_items": 2}}):
        train = make_test_train_config(logging={"metrics": {"enabled": False}, "rl": options})
        with pytest.raises(ValueError, match="train.logging.rl.*RLConfig"):
            validate_model_schedule(model, train)
        validate_model_schedule(model, train.model_copy(update={"logging": {"enabled": False}}))
    disabled = make_test_train_config(logging={"enabled": False, "diagnostics": {"weight_norm": {"enabled": True}}})
    validate_model_schedule(model, disabled)
    with pytest.raises(ValueError, match="weight_norm.*PP1"):
        validate_model_schedule(model, disabled.model_copy(update={"logging": {"enabled": True}}))
