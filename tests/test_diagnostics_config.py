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
