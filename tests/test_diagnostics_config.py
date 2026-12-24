import pytest


def train(**opts):
    from titaninfra.config import AdamWConfig, CosineSchedulerConfig, TrainConfig

    return TrainConfig(
        local_batch_size=1,
        global_batch_size=1,
        seq_len=256,
        steps=10,
        optimizer=AdamWConfig(
            lr=0.001,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            weight_decay=0.1,
            state_dtype="fp32",
        ),
        scheduler=CosineSchedulerConfig(
            min_lr_ratio=0.1,
            warmup_steps=1,
        ),
        max_grad_norm=1,
        **opts,
    )


def test_one_owner_and_atomic_edit():
    from titaninfra.config import BlockMetricsConfig, LoggingConfig, TrainConfig
    from titaninfra.config.schedule import resolve_schedule

    assert not hasattr(LoggingConfig, "preset")
    assert "diagnostics" not in TrainConfig.model_fields
    cfg = train(logging={
        "diagnostics": {
            "block_metrics": BlockMetricsConfig(enabled=True),
            "moe_health": {"enabled": True},
            "resources": {"enabled": True},
        },
        "profiling": {"kineto": True},
    })
    assert cfg.block_metrics.enabled and cfg.logging.diagnostics.moe_health.enabled
    assert cfg.logging.diagnostics.resources.enabled and cfg.logging.profiling.kineto
    before = cfg.model_dump()
    with pytest.raises(ValueError, match="profile_freq"):
        cfg.model_copy(update={"logging": {"profiling": {"profile_freq": 1}}})
    assert cfg.model_dump() == before
    edited = cfg.model_copy(update={"logging": {"profiling": {"kineto": False}}})
    assert not edited.logging.profiling.kineto and cfg.logging.profiling.kineto
    assert resolve_schedule(edited).diagnostics == resolve_schedule(cfg).diagnostics


@pytest.mark.parametrize("old", [
    {"diagnostics": {}},
    {"enable_profiling": False},
    {"enable_sv_entropy_monitor": True},
    {"block_metrics": False},
    {"logging": {"resources": {"enabled": True}}},
    {"logging": {"preset": "debug"}},
])
def test_recipe_rejects_retired_owners(old):
    with pytest.raises(ValueError):
        train(**old)
    with pytest.raises(ValueError):
        train().model_copy(update=old)


@pytest.mark.parametrize("sparse", [False, True])
def test_first_logging_edit_after_reload_preserves_implicit_and_explicit_ownership(sparse):
    patch = {"logging": {
        "metrics": {"interval": 3},
        "checkpoint": {"interval": 7, "keep_latest_k": 2, "save_first": True},
        "wandb": {"enabled": True},
    }}
    cfg = train()
    restored = type(cfg).model_validate_json(cfg.model_dump_json(exclude_unset=sparse))
    edited = restored.model_copy(update=patch)
    assert edited.model_dump() == cfg.model_copy(update=patch).model_dump()
    assert edited.enable_wandb and edited.log_interval == 3
    assert edited.ckpt_interval == 7 and edited.enable_first_step_checkpoint
    for field, value in (("enable_wandb", False), ("log_interval", 10), ("ckpt_interval", 500)):
        explicit = train(**{field: value})
        restored = type(cfg).model_validate_json(explicit.model_dump_json(exclude_unset=sparse))
        with pytest.raises(ValueError, match=field):
            restored.model_copy(update=patch)


def test_master_masks_work_without_destroying_user_choices_or_save_schedule():
    from titaninfra.config.schedule import resolve_schedule

    cfg = train(logging={
        "enabled": False,
        "metrics": {"interval": 4},
        "diagnostics": {
            "interval": 4,
            "resources": {"enabled": True, "training_memory": True},
            "block_metrics": {"enabled": True},
            "moe_health": {"enabled": True, "ep_reduce_interval": 4},
            "sv_entropy": {"enabled": True},
            "weight_norm": {"enabled": True},
        },
        "checkpoint": {"interval": 4, "save_last": True},
        "profiling": {"kineto": True},
        "wandb": {"enabled": True},
        "trackio": {"enabled": True},
    })
    plan = resolve_schedule(cfg)
    assert not cfg.block_metrics.enabled
    assert not any((plan.metrics.enabled, plan.has_metrics, plan.tensorboard, plan.trackio, plan.wandb))
    assert not plan.profiling.kineto and not plan.diagnostics.resources.enabled
    assert vars_for_due(plan.due(4)) == {"checkpoint"}
    assert plan.due(5, final=True).checkpoint
    assert not plan.due(5).checkpoint
    restored = type(cfg).model_validate_json(cfg.model_dump_json())
    assert resolve_schedule(restored) == plan
    assert restored.logging.diagnostics.moe_health.interval is None
    assert restored.logging.diagnostics.resources.training_memory
    on = restored.model_copy(update={"logging": {"enabled": True}})
    assert on.block_metrics.enabled
    active = resolve_schedule(on)
    assert active.profiling.kineto and active.trackio and active.wandb
    assert vars_for_due(active.due(4)) == {
        "metrics", "moe_health", "ep_reduce", "sv_entropy", "weight_norm", "checkpoint"
    }


def vars_for_due(due):
    from dataclasses import asdict

    return {key for key, value in asdict(due).items() if value}


def test_probe_validation_and_nested_copy():
    with pytest.raises(ValueError, match="block_metrics"):
        train(data_loading="full_preload", logging={"diagnostics": {"block_metrics": {"enabled": True}}})
    with pytest.raises(ValueError, match="nsys_range"):
        train(data_loading="full_preload", logging={"profiling": {"nsys_range": "1:3"}})
    with pytest.raises(ValueError, match="kineto"):
        train(logging={"profiling": {"kineto": True, "nsys_range": "1:3"}})
    with pytest.raises(ValueError, match="ep_reduce_interval"):
        train(logging={"diagnostics": {"moe_health": {"ep_reduce_interval": -1}}})


def test_rl_diagnostics_only_under_training_logging():
    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.config import RLConfig, RLDiagnosticsConfig
    from titaninfra.config.schedule import resolve_schedule

    base = _make_config()
    assert "diagnostics" not in RLConfig.model_fields
    with pytest.raises(ValueError, match="diagnostics"):
        base.model_copy(update={"diagnostics": {}})
    with pytest.raises(ValueError, match="unsupported RL"):
        base.model_copy(update={"train": {"logging": {"profiling": {"kineto": True}}}})
    with pytest.raises(ValueError, match="unsupported RL"):
        base.model_copy(update={"train": {"logging": {"diagnostics": {"moe_health": {"enabled": True}}}}})
    on = base.model_copy(update={"train": {"logging": {
        "rl": RLDiagnosticsConfig(block_metrics=True, record_rollouts=True, logprob_ulp=True),
        "diagnostics": {"resources": {"enabled": True, "vllm_scrape": True}},
    }}})
    assert on.train.logging.rl.needs_rollout_groups
    assert on.train.logging.rl.block_metrics and on.train.logging.diagnostics.resources.vllm_scrape
    off = on.model_copy(update={"train": {"logging": {"enabled": False}}})
    assert off.train.logging.rl == on.train.logging.rl
    effective = resolve_schedule(off.train, rl=True)
    assert not effective.rl.needs_rollout_groups
    assert not effective.rl.block_metrics and not effective.rl.logprob_ulp
    assert not effective.diagnostics.resources.vllm_scrape
    assert RLConfig.model_validate_json(off.model_dump_json()).train.logging.rl == on.train.logging.rl


@pytest.mark.parametrize("sparse", [False, True])
def test_rl_export_single_owner(sparse):
    import json
    from copy import deepcopy

    from tests.rl.public_config_fixtures import _make_config

    cfg = _make_config().model_copy(update={"train": {"logging": {
        "diagnostics": {"resources": {"enabled": True}},
        "rl": {"record_rollouts": True},
    }}})
    for obj in (cfg, cfg.model_copy(deep=True), deepcopy(cfg)):
        data = obj.model_dump(mode="json", exclude_unset=sparse)
        assert data == json.loads(obj.model_dump_json(exclude_unset=sparse))
        assert "diagnostics" not in data and "diagnostics" not in data["train"]
        logging = data["train"]["logging"]
        assert "resources" not in logging and "resources" not in logging["rl"]
        assert logging["rl"]["record_rollouts"] and logging["diagnostics"]["resources"]["enabled"]
        logging["diagnostics"]["resources"]["enabled"] = False
        restored = type(cfg).model_validate(data)
        assert not restored.train.logging.diagnostics.resources.enabled


def test_archived_ordinary_controls_are_read_only():
    from copy import deepcopy

    from titaninfra.config import TrainConfig

    old = train(log_interval=5).model_dump(mode="json")
    old["diagnostics"] = {
        "resources": {"enabled": True}, "enable_moe_health_monitor": True, "block_metrics": True,
        "enable_profiling": True, "profile_memory": True, "profile_freq": 8,
    }
    untouched = deepcopy(old)
    cfg = TrainConfig.from_manifest(old)
    assert old == untouched
    assert cfg.logging.diagnostics.resources.enabled and cfg.block_metrics.enabled
    assert cfg.logging.diagnostics.moe_health.mode == "window"
    assert cfg.logging.diagnostics.moe_health.interval == 5
    assert cfg.logging.profiling.kineto and cfg.logging.profiling.memory_snapshot
    assert cfg.logging.profiling.profile_freq == 8
    assert TrainConfig.model_validate(cfg.model_dump()).model_dump() == cfg.model_dump()
    old["logging"]["resources"] = {"enabled": False}
    with pytest.raises(ValueError, match="resources"):
        TrainConfig.from_manifest(old)
    with pytest.raises(ValueError, match="unknown"):
        TrainConfig.from_manifest({**untouched, "diagnostics": {"unknown": True}})


def test_legacy_rl_monitoring_migration_preserves_original_payload():
    from copy import deepcopy

    from tests.rl.public_config_fixtures import _make_config
    from titaninfra.config import RLConfig

    raw = _make_config().model_dump(mode="json")
    raw["train"]["logging"].pop("rl", None)
    raw["diagnostics"] = {"block_metrics": {"enabled": True}, "resources": {"enabled": True}, "logprob_ulp": True}
    before = deepcopy(raw)
    loaded = RLConfig.from_manifest(raw)
    assert raw == before
    assert loaded.train.logging.rl.logprob_ulp and loaded.train.logging.rl.block_metrics
    assert loaded.train.logging.diagnostics.resources.enabled
    raw["train"]["logging"]["rl"] = {"logprob_ulp": False}
    with pytest.raises(ValueError, match="duplicate"):
        RLConfig.from_manifest(raw)


@pytest.mark.parametrize("wandb", [True, False])
@pytest.mark.parametrize("trackio", [True, False])
def test_archive_backend_switches(wandb, trackio):
    from titaninfra.config import LoggingConfig, TrackioConfig, WandbConfig

    logging = LoggingConfig(wandb=WandbConfig(enabled=wandb), trackio=TrackioConfig(enabled=trackio))
    cfg = train(logging=logging, wandb_run_id="sdk-id")
    assert cfg.enable_wandb is wandb and cfg.wandb_mode == "offline"
    assert cfg.logging.trackio.enabled is trackio and cfg.logging.trackio.mode == "local"
    assert cfg.wandb_project == "titaninfra" and cfg.wandb_run_id == "sdk-id"
    assert cfg.logging.run_id is None
    payload = cfg.model_dump()
    assert type(cfg).model_validate(payload).model_dump() == payload
    updated = cfg.model_copy(update={"logging": {"project": "lab", "wandb": {"enabled": not wandb}}})
    assert updated.enable_wandb is not wandb and updated.wandb_project == "lab"
    with pytest.raises(ValueError, match="enable_wandb"):
        cfg.model_copy(update={"enable_wandb": not wandb})


def test_archive_legacy_recipe_and_conflicts():
    cfg = train(enable_wandb=True, wandb_project="old", wandb_mode="online")
    assert cfg.logging.archive_project is None
    assert {"project", "experiment_name", "wandb", "trackio"}.isdisjoint(cfg.model_dump()["logging"])
    assert cfg.enable_wandb and cfg.wandb_mode == "online" and cfg.wandb_project == "old"
    assert not train(logging={"trackio": {}}).enable_wandb
    for key, value in (("enable_wandb", False), ("wandb_mode", "online"), ("wandb_project", "other")):
        with pytest.raises(ValueError, match=key):
            train(logging={"project": "lab", "wandb": {}}, **{key: value})


@pytest.mark.parametrize("name", ["", ".", "..", "/abc", "../abc", "a\\b", "a\n", "a" * 161])
def test_archive_unsafe_names(name):
    from titaninfra.config import LoggingConfig

    for field in ("project", "experiment_name"):
        with pytest.raises(ValueError):
            LoggingConfig(**{field: name})


@pytest.mark.parametrize("opts", [{"project": "trackio"}, {"wandb": {"mode": "online"}},
                                  {"trackio": {"enabled": 1}}, {"trackio": {"mode": "cloud"}}])
def test_archive_invalid_options(opts):
    with pytest.raises(ValueError):
        train(logging=opts)


def test_schedule_independent_due_resume_and_empty_draws():
    from dataclasses import FrozenInstanceError

    from titaninfra.config.schedule import resolve_schedule

    config = train(logging={
        "metrics": {"interval": 3},
        "diagnostics": {
            "interval": 7,
            "moe_health": {"enabled": True},
            "sv_entropy": {"enabled": True, "interval": 11},
        },
        "checkpoint": {"interval": 13, "save_first": False, "save_last": False},
    })
    schedule = resolve_schedule(config)
    assert config.log_interval == 3 and config.ckpt_interval == 13
    assert schedule.diagnostics.sv_entropy.enabled and schedule.diagnostics.sv_entropy.interval == 11
    assert schedule.diagnostics.moe_health.enabled
    due = {u: schedule.due(u, final=u == 26) for u in range(1, 27)}
    for key, steps in {
        "metrics": [3, 6, 9, 12, 15, 18, 21, 24],
        "moe_health": [7, 14, 21],
        "sv_entropy": [11, 22],
        "checkpoint": [13, 26],
        "weight_norm": [],
        "ep_reduce": [],
    }.items():
        assert [u for u, flags in due.items() if getattr(flags, key)] == steps
    with pytest.raises(FrozenInstanceError):
        due[1].metrics = True
    restored = resolve_schedule(type(config).model_validate_json(config.model_dump_json()))
    assert restored == schedule
    completed = 13
    actual = {}
    for valid in [False, True, False] + [True] * 12:
        if valid:
            completed += 1
            actual[completed] = restored.due(completed, final=completed == 26)
    assert actual == {u: flags for u, flags in due.items() if u > 13}
    for invalid in (True, 0, -1, 1.5):
        with pytest.raises(ValueError):
            schedule.due(invalid)


def test_schedule_aliases_offsets_and_save_reasons():
    from titaninfra.config.schedule import resolve_schedule

    cfg = train(
        log_interval=10,
        ckpt_interval=15,
        enable_first_step_checkpoint=True,
        keep_latest_k=4,
        logging={
            "metrics": {"flush_interval_seconds": 2},
            "diagnostics": {
                "interval": 250,
                "sv_entropy": {"enabled": True, "interval": 7},
                "moe_health": {"enabled": True, "offset": 25, "ep_reduce_interval": 13},
                "weight_norm": {"enabled": True, "interval": 5, "offset": 1},
            },
            "checkpoint": {"save_last": True},
        },
    )
    plan = resolve_schedule(cfg)
    assert [u for u in range(1, 27) if plan.due(u).sv_entropy] == [7, 14, 21]
    assert [u for u in range(1, 1001) if plan.due(u).moe_health] == [25, 275, 525, 775]
    assert plan.due(13).ep_reduce and not plan.due(13).moe_health
    assert plan.due(1).weight_norm and not plan.due(5).weight_norm
    assert plan.metrics.interval == 10 and plan.metrics.flush_interval_seconds == 2
    assert plan.checkpoint.interval == 15 and plan.checkpoint.keep_latest_k == 4
    assert plan.due(1).checkpoint and plan.due(1, final=True).checkpoint is True
    assert not plan.due(2).checkpoint and plan.due(2, final=True).checkpoint
    assert resolve_schedule(type(cfg).model_validate(cfg.model_dump())) == plan
    disabled = cfg.model_copy(update={"logging": {"checkpoint": {"enabled": False}}})
    assert not disabled.logging.save_weights
    assert not any(resolve_schedule(disabled).due(u, final=True).checkpoint for u in (1, 2, 15))


def test_schedule_nested_override_and_alias_conflicts():
    from titaninfra.config import LoggingConfig
    from titaninfra.config.schedule import resolve_schedule

    original = train(logging=LoggingConfig(
        metrics={"interval": 1},
        checkpoint={"interval": 500},
        diagnostics={
            "interval": 50,
            "moe_health": {"enabled": True, "ep_reduce_interval": 100},
            "sv_entropy": {"enabled": True, "interval": 100, "asynchronous": True},
        },
    ))
    patch = {"diagnostics": {"moe_health": {"interval": 10}}}
    copied = original.model_copy(update={"logging": patch})
    cfg = type(original).model_validate_json(original.model_dump_json()).model_copy(update={"logging": patch})
    plan = resolve_schedule(cfg)
    assert resolve_schedule(copied) == plan
    assert resolve_schedule(original).diagnostics.moe_health.interval == 50
    assert plan.diagnostics.moe_health.interval == 10 and plan.diagnostics.moe_health.ep_reduce_interval == 100
    assert plan.checkpoint.interval == 500
    assert plan.diagnostics.sv_entropy.max_snapshot_bytes == 256 << 20
    assert plan.diagnostics.sv_entropy.asynchronous and plan.diagnostics.sv_entropy.max_pending == 1
    for update in ({"log_interval": 8}, {"ckpt_interval": 25}, {"moe_health_ep_reduce_interval": 0},
                   {"log_interval": True}, {"enable_moe_health_monitor": False}):
        with pytest.raises(ValueError):
            original.model_copy(update=update)
    with pytest.raises(ValueError, match="save_weights"):
        train(logging={"save_weights": True, "checkpoint": {"enabled": False}})
    with pytest.raises(ValueError, match="diagnostics"):
        train(logging={"diagnostics": {"resources": {"enabled": True}}}, diagnostics={"resources": {"enabled": False}})
    assert {"metrics", "diagnostics", "checkpoint"}.isdisjoint(train().model_dump()["logging"])


@pytest.mark.parametrize("invalid", [
    {"metrics": {"interval": True}},
    {"metrics": {"flush_interval_seconds": float("inf")}},
    {"checkpoint": {"keep_latest_k": 1}},
    {"checkpoint": {"save_first": 1}},
    {"diagnostics": {"interval": 0}},
    {"diagnostics": {"interval": 3, "moe_health": {"offset": 3}}},
    {"diagnostics": {"moe_health": {"mode": "rolling"}}},
    {"diagnostics": {"sv_entropy": {"on_busy": "block"}}},
    {"diagnostics": {"sv_entropy": {"max_pending": 0}}},
    {"diagnostics": {"sv_entropy": {"max_snapshot_bytes": -1}}},
    {"diagnostics": {"weight_norm": {"offset": -1}}},
])
def test_schedule_invalid_inputs(invalid):
    with pytest.raises(ValueError):
        train(logging=invalid)
    with pytest.raises(ValueError):
        train(logging={"metrics": {"interval": 1}}).model_copy(update={"logging": invalid})


@pytest.mark.parametrize("probe", ["moe_health", "sv_entropy", "weight_norm"])
def test_model_schedule_rejects_pipeline_probes_before_model_build(probe):
    from tests.conftest import make_test_model_config
    from titaninfra.config.schedule import validate_model_schedule

    model = make_test_model_config(name="deepseek_v3/16B", pp=2)
    with pytest.raises(ValueError, match=rf"{probe}.*PP1"):
        validate_model_schedule(model, train(logging={"diagnostics": {probe: {"enabled": True}}}))
    validate_model_schedule(model, train(logging={"diagnostics": {probe: {"enabled": False}}}))


def test_model_schedule_keeps_legacy_and_metrics_only_pipeline_paths():
    from tests.conftest import make_test_model_config
    from titaninfra.config.schedule import validate_model_schedule

    model = make_test_model_config(name="deepseek_v3/16B", pp=2)
    validate_model_schedule(model, train(logging={"checkpoint": {"interval": 5}}))
    validate_model_schedule(model, train(logging={"metrics": {"interval": 2}}))
    validate_model_schedule(model, train(logging={"enabled": False, "diagnostics": {"moe_health": {"enabled": True}}}))
    with pytest.raises(ValueError, match="moe_health.*PP1"):
        validate_model_schedule(model, train(logging={"metrics": {"interval": 2}, "diagnostics": {"moe_health": {"enabled": True}}}))


@pytest.mark.parametrize("tp,ep", [(1, 8), (2, 1), (2, 4)])
def test_model_schedule_allows_non_pipeline_sharding(tp, ep):
    from tests.conftest import make_test_model_config
    from titaninfra.config.schedule import validate_model_schedule

    model = make_test_model_config(name="deepseek_v3/16B", tp=tp, ep=ep)
    probes = {key: {"enabled": True} for key in ("moe_health", "sv_entropy", "weight_norm")}
    validate_model_schedule(model, train(logging={"diagnostics": probes}))


def test_model_schedule_inkling_global_request_is_rank_local(caplog):
    from tests.conftest import make_test_model_config
    from titaninfra.config.schedule import validate_model_schedule

    model = make_test_model_config(name="inkling2_loop/Mini", ep=8)
    cfg = train(logging={"diagnostics": {"moe_health": {"enabled": True, "ep_reduce_interval": 10}}})
    before = cfg.model_dump()
    validate_model_schedule(model, cfg)
    assert "rank-local on EP8" in caplog.text and "ep_reduce_interval=10" in caplog.text
    assert cfg.model_dump() == before
    caplog.clear()
    local = cfg.model_copy(update={"logging": {"diagnostics": {"moe_health": {"ep_reduce_interval": 0}}}})
    validate_model_schedule(model, local)
    assert "rank-local" not in caplog.text
    for axis in ("tp", "cp"):
        with pytest.raises(ValueError, match="inkling2_loop requires tp=cp=pp=1"):
            model.model_copy(update={axis: 2})
        # Bypass the recipe validator only to exercise the independent dispatcher guard.
        unchecked = type(model).model_construct(**{**vars(model), axis: 2})
        with pytest.raises(ValueError, match="TP1, CP1 and PP1"):
            validate_model_schedule(unchecked, cfg)
