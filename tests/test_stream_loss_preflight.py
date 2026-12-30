"""Offline admission for ordinary stream CE, independent of the input bundles."""

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config, _train
from titaninfra.config import ClusterConfig, preflight
from titaninfra.config.schedule import resolve_schedule


def _pipeline(logging):
    # Exercise a supported Grain pipeline so the only disputed feature is CE reporting.
    model = make_test_model_config(
        name="qwen3/8B", attn_mask_type="block_causal", tp=2, pp=2, num_pp_microbatches=4,
        pipeline_parallel_schedule="GPipe", enable_sequence_parallel=False,
    )
    train = make_test_train_config(global_batch_size=128, logging=logging)
    assert train.uses_grain
    return preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=8))


def test_active_stream_loss_rejects_unverified_pipeline_before_allocating_workers():
    report = _pipeline({"metrics": {"stream_loss": True}})
    with pytest.raises(ValueError, match=r"train\.logging\.metrics\.stream_loss.*requires pp=tp=1"):
        report.require_valid()


@pytest.mark.parametrize(
    "logging",
    [
        {"metrics": {"interval": 3}},
        {"metrics": {"stream_loss": False}},
        {"enabled": False, "metrics": {"stream_loss": True}},
        {"metrics": {"enabled": False, "stream_loss": True}},
    ],
)
def test_disabled_or_automatic_reporting_does_not_invalidate_a_pipeline(logging):
    _pipeline(logging).require_valid()


def test_rollout_training_rejects_an_explicit_active_stream_loss():
    with pytest.raises(ValueError, match=r"train\.logging\.metrics\.stream_loss"):
        _make_config(train=_train(logging={"metrics": {"stream_loss": True}}))
    disabled = _make_config(train=_train(logging={"metrics": {"enabled": False, "stream_loss": True}}))
    assert not resolve_schedule(disabled.train, rl=True).metrics.enabled


def test_omitted_stream_loss_preserves_legacy_schedule_and_admission():
    logging = {"metrics": {"interval": 3}}
    train = make_test_train_config(global_batch_size=128, logging=logging)
    metrics = train.model_dump(mode="json")["logging"]["metrics"]
    assert metrics == {"enabled": True, "interval": 3, "flush_interval_seconds": 5.0}
    assert "stream_loss" not in resolve_schedule(train).model_dump(mode="json")["metrics"]
    assert _pipeline(logging).recipe_sha256 == _pipeline({"metrics": dict(metrics, stream_loss=None)}).recipe_sha256
    assert _pipeline(logging).recipe_sha256 != _pipeline({"metrics": dict(metrics, stream_loss=False)}).recipe_sha256
    assert train.logging.metrics.model_fields_set == {"interval"}
