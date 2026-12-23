import pytest


def train(**opts):
    from titaninfra import TrainConfig

    return TrainConfig(
        local_batch_size=1,
        global_batch_size=1,
        seq_len=256,
        steps=10,
        lr=0.001,
        optimizer_name="AdamW",
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        optimizer_state_dtype="fp32",
        min_lr_ratio=0.1,
        lr_decay_type="cosine",
        warmup_steps=1,
        max_grad_norm=1,
        **opts,
    )


def test_shared():
    from titaninfra import DiagnosticsConfig, TrainConfig
    from titaninfra.rl import DiagnosticsConfig as RLDiagnostics

    assert DiagnosticsConfig is RLDiagnostics
    cfg = train(
        data_backend="grain",
        diagnostics=DiagnosticsConfig(
            block_metrics=True, enable_moe_health_monitor=True, enable_profiling=True, resources={"enabled": True}
        ),
    )
    assert cfg.block_metrics.enabled and cfg.enable_moe_health_monitor and cfg.enable_profiling
    assert cfg.logging.resources is cfg.diagnostics.resources
    assert "resources" not in cfg.model_dump()["logging"]
    assert TrainConfig.model_validate_json(cfg.model_dump_json()) == cfg
    copy = cfg.model_copy(update={"enable_profiling": False})
    assert not copy.diagnostics.enable_profiling and cfg.enable_profiling


def test_aliases():
    cfg = train(enable_sv_entropy_monitor=True, sv_entropy_interval=50, logging={"resources": {"enabled": True}})
    assert cfg.diagnostics.sv_entropy_interval == 50 and cfg.diagnostics.resources.enabled
    assert not cfg.block_metrics.enabled
    with pytest.raises(ValueError):
        train(diagnostics={"enable_profiling": True}, enable_profiling=False)
    with pytest.raises(ValueError):
        train(diagnostics={"resources": {"enabled": True}}, logging={"resources": {"enabled": False}})
    with pytest.raises(ValueError):
        train(diagnostics={"enable_sv_entropy_monitor": True, "sv_entropy_interval": 7}, log_interval=10)


def test_rl_diagnostics():
    from tests.rl.test_public_config import _make_config
    from titaninfra import BlockMetricsConfig, DiagnosticsConfig

    cfg = _make_config()

    def make(**kwargs):
        return type(cfg).model_validate({**vars(cfg), **kwargs})

    on = make(diagnostics=DiagnosticsConfig(resources={"enabled": True}, block_metrics=True, logprob_ulp=True))
    assert on.train.logging.resources.enabled and on.diagnostics.block_metrics is True
    assert make(diagnostics=DiagnosticsConfig(block_metrics=BlockMetricsConfig())).diagnostics.block_metrics is False
    with pytest.raises(ValueError, match="unsupported RL"):
        make(diagnostics=DiagnosticsConfig(enable_profiling=True))
    with pytest.raises(ValueError, match="conflicting"):
        make(train=on.train, diagnostics=DiagnosticsConfig(resources={"enabled": False}))


def test_copy_resources():
    cfg = train(logging={"resources": {"enabled": True}})
    assert cfg.model_copy(update={"logging": {"task": "sft"}}).logging.resources.enabled
    assert not cfg.model_copy(update={"logging": {"resources": {"enabled": False}}}).diagnostics.resources.enabled
    assert cfg.model_copy(update={"diagnostics": {"enable_profiling": True}}).enable_profiling


def test_rl_copy():
    from tests.rl.test_public_config import _make_config
    from titaninfra import BlockMetricsConfig, DiagnosticsConfig

    base = _make_config()
    cfg = base.model_copy(
        update={"diagnostics": DiagnosticsConfig(block_metrics=BlockMetricsConfig(), resources={"enabled": True})}
    )
    assert cfg.diagnostics.block_metrics is False
    assert cfg.train.logging.resources.enabled
    assert not base.train.logging.resources.enabled
    with pytest.raises(ValueError, match="unsupported RL"):
        base.model_copy(update={"diagnostics": DiagnosticsConfig(enable_moe_health_monitor=True)})


def test_rl_resource_copy():
    from tests.rl.test_public_config import _make_config, _train
    from titaninfra import DiagnosticsConfig

    cfg = _make_config(train=_train(logging={"resources": {"enabled": True}}))
    copy = cfg.model_copy(update={"diagnostics": DiagnosticsConfig(logprob_ulp=True)})
    assert copy.train.logging.resources.enabled and copy.diagnostics.resources.enabled
    assert type(copy).model_validate_json(copy.model_dump_json()).diagnostics == copy.diagnostics


def test_resources_single_source():
    cfg = train(diagnostics={"resources": {"enabled": True}})
    with pytest.raises((ValueError, AttributeError)):
        cfg.logging.resources = {"enabled": False}
    assert cfg.logging.resources is cfg.diagnostics.resources
    with pytest.raises((ValueError, AttributeError)):
        cfg.diagnostics = {}


def test_diagnostics_defaults_and_conflicts():
    from titaninfra import DiagnosticsConfig

    cfg = train()
    assert cfg.logging.resources is cfg.diagnostics.resources
    assert not cfg.enable_moe_health_monitor and not cfg.enable_profiling
    with pytest.raises(ValueError):
        train(diagnostics=DiagnosticsConfig(logprob_ulp=True))
    with pytest.raises(ValueError, match="block_metrics"):
        train(data_backend="torchtitan", diagnostics=DiagnosticsConfig(block_metrics=True))
    with pytest.raises(ValueError):
        train(diagnostics={"moe_health_ep_reduce_interval": -1})
    with pytest.raises(ValueError):
        cfg.model_copy(update={"profile_freq": 0})


@pytest.mark.parametrize("sparse", [False, True])
def test_rl_export_single_owner(sparse):
    import json
    from copy import deepcopy

    from examples.rl.kimi_math import build_config

    cfg = build_config()
    raw = cfg.model_dump(mode="json")
    assert "diagnostics" not in raw["train"]
    raw["train"]["logging"]["resources"] = {"enabled": True}
    raw.pop("diagnostics")
    cfg = type(cfg).model_validate(raw)
    for obj in (cfg, cfg.model_copy(deep=True), deepcopy(cfg)):
        data = obj.model_dump(mode="json", exclude_unset=sparse)
        assert data == json.loads(obj.model_dump_json(exclude_unset=sparse))
        assert "diagnostics" not in obj.model_dump(exclude_unset=sparse)["train"]
        assert "resources" not in data["train"]["logging"]
        assert data["diagnostics"]["resources"]["enabled"]
        assert obj.train.logging.resources is obj.diagnostics.resources
        data["diagnostics"]["resources"] = {"enabled": False}
        restored = type(cfg).model_validate(data)
        assert not restored.train.logging.resources.enabled


def test_train_export_and_legacy():
    from titaninfra import TrainConfig

    cfg = train(logging={"resources": {"enabled": True}}, enable_profiling=True)
    data = cfg.model_dump()
    assert set(data["diagnostics"]) == {"enable_profiling", "resources"}
    data["logging"]["resources"] = {"enabled": True}
    assert TrainConfig.model_validate(data) == cfg
    data["logging"]["resources"] = {"enabled": False}
    with pytest.raises(ValueError, match="resources"):
        TrainConfig.model_validate(data)


@pytest.mark.parametrize("wandb", [True, False])
@pytest.mark.parametrize("trackio", [True, False])
def test_archive_backend_switches(wandb, trackio):
    from titaninfra.monitoring.config import LoggingConfig, TrackioConfig, WandbConfig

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
    from titaninfra.monitoring.config import LoggingConfig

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

    from titaninfra.monitoring.schedule import resolve_schedule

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
    assert config.enable_sv_entropy_monitor and config.sv_entropy_interval == 11
    assert config.enable_moe_health_monitor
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
    from titaninfra.monitoring.schedule import resolve_schedule

    cfg = train(
        log_interval=10,
        ckpt_interval=15,
        enable_first_step_checkpoint=True,
        keep_latest_k=4,
        enable_sv_entropy_monitor=True,
        sv_entropy_interval=7,
        logging={
            "metrics": {"flush_interval_seconds": 2},
            "diagnostics": {
                "interval": 250,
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


@pytest.mark.parametrize("name,expected", [
    ("smoke", (1, 0, 0, 0, 0, 0, 0)),
    ("debug", (1, 5, 10, 20, 5, 1, 0)),
    ("research", (1, 50, 100, 100, 50, 5, 500)),
    ("production", (5, 100, 500, 500, 200, 10, 2000)),
])
def test_schedule_presets_and_roundtrip(name, expected):
    from titaninfra.monitoring.config import LoggingConfig
    from titaninfra.monitoring.schedule import resolve_schedule

    cfg = train(logging=LoggingConfig.preset(name))
    plan = resolve_schedule(cfg)
    probes = plan.diagnostics
    assert cfg.diagnostics.resources is cfg.logging.resources
    assert cfg.logging.resources == probes.resources
    assert (cfg.logging.trackio is not None) == (name != "smoke")
    assert (
        plan.metrics.interval,
        probes.moe_health.interval if probes.moe_health.enabled else 0,
        probes.moe_health.ep_reduce_interval,
        probes.sv_entropy.interval if probes.sv_entropy.enabled else 0,
        probes.weight_norm.interval if probes.weight_norm.enabled else 0,
        probes.resources.interval_seconds if probes.resources.enabled else 0,
        plan.checkpoint.interval if plan.checkpoint.enabled else 0,
    ) == expected
    assert resolve_schedule(type(cfg).model_validate_json(cfg.model_dump_json())) == plan
    assert resolve_schedule(cfg.model_copy(update={"enable_profiling": True})) == plan
    reloaded = type(cfg).model_validate(cfg.model_dump())
    patched = reloaded.model_copy(update={"logging": {
        "metrics": {"interval": 9}, "checkpoint": {"enabled": True, "interval": 101, "save_first": True}
    }})
    assert patched.log_interval == 9 and patched.ckpt_interval == 101
    assert patched.logging.save_weights and patched.enable_first_step_checkpoint
    assert resolve_schedule(patched).diagnostics == probes


def test_schedule_nested_override_and_alias_conflicts():
    from titaninfra.monitoring.config import LoggingConfig
    from titaninfra.monitoring.schedule import resolve_schedule

    patch = {"diagnostics": {"moe_health": {"interval": 10}}}
    original = train(logging=LoggingConfig.preset("research"))
    copied = original.model_copy(update={"logging": patch})
    cfg = train(logging=LoggingConfig.preset("research", **patch))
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
            cfg.model_copy(update=update)
    with pytest.raises(ValueError, match="save_weights"):
        train(logging={"save_weights": True, "checkpoint": {"enabled": False}})
    with pytest.raises(ValueError, match="resources"):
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
    from titaninfra.monitoring.schedule import validate_model_schedule

    model = make_test_model_config(name="deepseek_v3/16B", pp=2)
    with pytest.raises(ValueError, match=rf"{probe}.*PP1"):
        validate_model_schedule(model, train(logging={"diagnostics": {probe: {"enabled": True}}}))
    validate_model_schedule(model, train(logging={"diagnostics": {probe: {"enabled": False}}}))


def test_model_schedule_keeps_legacy_and_metrics_only_pipeline_paths():
    from tests.conftest import make_test_model_config
    from titaninfra.monitoring.schedule import validate_model_schedule

    model = make_test_model_config(name="deepseek_v3/16B", pp=2)
    validate_model_schedule(model, train(enable_moe_health_monitor=True))
    validate_model_schedule(model, train(logging={"checkpoint": {"interval": 5}}, enable_sv_entropy_monitor=True))
    validate_model_schedule(model, train(logging={"metrics": {"interval": 2}}))
    with pytest.raises(ValueError, match="moe_health.*PP1"):
        validate_model_schedule(model, train(logging={"metrics": {"interval": 2}}, enable_moe_health_monitor=True))


@pytest.mark.parametrize("tp,ep", [(1, 8), (2, 1), (2, 4)])
def test_model_schedule_allows_non_pipeline_sharding(tp, ep):
    from tests.conftest import make_test_model_config
    from titaninfra.monitoring.schedule import validate_model_schedule

    model = make_test_model_config(name="deepseek_v3/16B", tp=tp, ep=ep)
    probes = {key: {"enabled": True} for key in ("moe_health", "sv_entropy", "weight_norm")}
    validate_model_schedule(model, train(logging={"diagnostics": probes}))


def test_model_schedule_inkling_global_request_is_rank_local(caplog):
    from tests.conftest import make_test_model_config
    from titaninfra.monitoring.schedule import validate_model_schedule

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
        with pytest.raises(ValueError, match="TP1, CP1 and PP1"):
            validate_model_schedule(model.model_copy(update={axis: 2}), cfg)
