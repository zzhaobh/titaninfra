"""Check the effective RL logging policy at the points where work starts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.rl import test_runtime as runtime
from tests.rl import test_trainer_service as trainer
from titaninfra.config import (
    AsyncConfig,
    LoggingConfig,
    MetricsConfig,
    PipelinedConfig,
    RLDiagnosticsConfig,
    RolloutParityConfig,
)
from titaninfra.config.schedule import resolve_schedule
from titaninfra.rl.diagnostics.loss_observer import LogprobULPObserver
from titaninfra.rl.weights.ulp import UlpPublishMonitor


def _recipe(tmp_path, *, enabled=True, **options):
    logging = LoggingConfig(
        enabled=enabled,
        metrics=MetricsConfig(enabled=False),
        rl=RLDiagnosticsConfig(**options),
    )
    return trainer._config(train=trainer._train(ckpt_subdir=str(tmp_path / "rl-ckpt"), logging=logging))


@pytest.mark.parametrize(("ulp", "mode"), [(False, "off"), (True, "off"), (False, "native"), (True, "native")])
def test_observer_only_for_an_active_probe(monkeypatch, tmp_path, ulp, mode):
    cfg = _recipe(tmp_path, logprob_ulp=ulp, parity=RolloutParityConfig(mode=mode))
    inner = trainer._FakeULPInnerLoss()
    fakes = trainer._initialize(trainer._make_service(monkeypatch, tmp_path, config=cfg, engine_loss_fn=inner))
    if ulp or mode != "off":
        assert isinstance(fakes.engine.loss_fn, LogprobULPObserver)
        assert fakes.service._logprob_observer is fakes.engine.loss_fn
    else:
        assert fakes.engine.loss_fn is inner
        assert fakes.service._logprob_observer is None


def test_master_off_still_trains_and_publishes(monkeypatch, tmp_path):
    cfg = _recipe(
        tmp_path,
        enabled=False,
        logprob_ulp=True,
        parity=RolloutParityConfig(mode="native"),
        block_metrics=True,
        packed_extent_shadow=True,
        weight_ulp_sample_size=37,
    )
    inner = trainer._FakeULPInnerLoss()
    fakes = trainer._initialize(
        trainer._make_service(
            monkeypatch,
            tmp_path,
            config=cfg,
            engine_loss_fn=inner,
            microbatch_payloads=trainer._ulp_payloads(),
        )
    )
    assert fakes.engine.loss_fn is inner
    assert fakes.service._plan.checkpoint.enabled
    assert cfg.train.logging.rl.logprob_ulp
    refuse = Mock(side_effect=AssertionError("disabled probe ran"))
    monkeypatch.setattr("titaninfra.rl.diagnostics.blocks.policy_counts", refuse)
    monkeypatch.setattr(trainer._FakeWeightSource, "consume_last_ulp_metrics", refuse, raising=False)
    result = trainer._run(fakes.service.train_with_metrics(trainer._admitted_groups(fakes), expected_version=0))
    assert result.policy_version == 1 and fakes.engine.loss_fn_calls == 2
    assert "diagnostics/logprob_ulp" not in result.metrics and "block_dp_rank" not in result.metrics
    assert getattr(fakes.service, "_packed_extent_shadow_future", None) is None
    publication = trainer._run(fakes.service.publish_weights(1))
    assert publication.policy_version == 1 and fakes.transfer.send_calls == 1
    assert publication.ulp_metrics is None
    kwargs = fakes.transfer.source.kwargs
    assert kwargs["ulp_sample_size"] == 37 and kwargs["collect_ulp_metrics"] is False
    refuse.assert_not_called()


@pytest.mark.parametrize(
    ("enabled", "raw", "parquet", "wanted"),
    [
        (True, False, False, False),
        (True, True, False, True),
        (True, False, True, True),
        (False, True, True, False),
    ],
)
def test_runtime_requests_raw_groups_only_for_active_writers(monkeypatch, enabled, raw, parquet, wanted):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config = runtime._make_config()
    logging = LoggingConfig(
        enabled=enabled,
        metrics=MetricsConfig(enabled=False),
        rl=RLDiagnosticsConfig(record_rollouts=raw, rollout_parquet=parquet),
    )
    config = config.model_copy(update={"train": config.train.model_copy(update={"logging": logging})})
    result = runtime._committed_result(1)
    seams, captured = runtime._seams_with_recording_controller(config, controller_result=result)
    instance = runtime._make_runtime(config, seams)
    try:
        assert instance.run_step(("a", "b")) is result
        assert captured["controller"].run_step_include_groups == [wanted]
    finally:
        instance.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_lookahead_requests_follow_the_same_raw_export_gate(tmp_path, enabled):
    # Exercise both dispatch methods without starting processes or a background event loop.
    config = _recipe(tmp_path, enabled=enabled, rollout_parquet=True)
    bridge = object.__new__(runtime.MonarchRuntime)
    bridge._closed = False
    bridge._plan = resolve_schedule(config.train, rl=True)
    bridge._controller = Mock()
    bridge._submit = Mock()
    samples = ("a", "b")
    bridge._config = SimpleNamespace(schedule=AsyncConfig())
    bridge.submit_step(samples)
    bridge._controller.submit_step.assert_called_once_with(samples, include_groups=enabled)
    bridge._config = SimpleNamespace(schedule=PipelinedConfig())
    bridge.prepare_step(samples)
    options = {"include_groups": True} if enabled else {}
    bridge._controller.prepare_step.assert_called_once_with(samples, **options)


@pytest.mark.parametrize(("enabled", "requested"), [(False, True), (True, False), (True, True)])
def test_block_annotation_uses_effective_switch(monkeypatch, tmp_path, enabled, requested):
    from titaninfra.rl import training
    from titaninfra.rl.runtime import monarch

    config = _recipe(tmp_path, enabled=enabled, block_metrics=requested)
    expected = enabled and requested
    monkeypatch.setattr(monarch, "_build_renderer", lambda *a, **kw: object())
    monkeypatch.setattr(monarch, "_resolve_trusted_path", lambda *a, **kw: lambda: None)
    monkeypatch.setattr(monarch, "_resolve_rubric_callables", lambda *a, **kw: (lambda: None, None))
    worker = monarch.RolloutServiceFactory(config, "/model").build(generator=object())
    assert worker._block_metrics is expected
    service = trainer.RLTrainerService(config, str(tmp_path))
    documents = Mock(wraps=training.rollout_to_training_documents)
    monkeypatch.setattr(training, "rollout_to_training_documents", documents)
    service._default_group_bridge(trainer._trainable_group("g"), config.algorithm)
    assert documents.call_count == config.algorithm.group_size
    assert all(call.kwargs["collect_block_ids"] is expected for call in documents.call_args_list)


def test_disabled_weight_statistics_keep_the_sampled_finite_gate(monkeypatch):
    monitor = UlpPublishMonitor(4, collect_metrics=False)
    fail = Mock(side_effect=AssertionError("collected ULP statistics"))
    monkeypatch.setattr("titaninfra.rl.weights.ulp.compute_current_lag_ulp", fail)
    monkeypatch.setattr("titaninfra.rl.weights.ulp.compute_ulp_metrics", fail)
    for value in (1.0, 2.0):
        master = torch.full((4,), value)
        monitor.begin_pass()
        monitor.observe("k", (4,), master, master.bfloat16())
        assert monitor.finish_pass() is None
        assert monitor.consume() is None and monitor._prev is None
    fail.assert_not_called()
    for which in ("master", "served"):
        master = torch.ones(4)
        served = master.bfloat16()
        (master if which == "master" else served)[0] = torch.inf
        monitor.begin_pass()
        with pytest.raises(ValueError, match=f"non-finite.*{which}"):
            monitor.observe("k", (4,), master, served)
        monitor.abort_pass()
        assert monitor.consume() is None
