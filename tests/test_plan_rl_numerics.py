"""Per-role precision evidence stays separate from the portable launch plan."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import ClusterConfig, preflight
from titaninfra.planning.resolution import RuntimeReceipt


def test_preflight_resolves_once_without_extending_the_wire_or_requiring_a_worker(monkeypatch):
    from titaninfra.config import _rl_numerics as numerics

    config = _make_config()
    expected = numerics.resolve_numerics(config)
    plan = preflight(rl=config, cluster=ClusterConfig(gpus_per_node=3))
    assert plan.rl_numerics == expected
    assert "rl_numerics" not in json.loads(plan.to_json())
    monkeypatch.setattr(numerics, "resolve_numerics", lambda *_: pytest.fail("already resolved"))
    item = plan.explain(rl=config).rl_numerics
    assert item.settings is plan.rl_numerics
    assert item.trainer_compute_dtype.requested == config.model.dtype
    assert item.trainer_compute_dtype.resolved == "bfloat16"
    assert item.trainer_master_dtype.resolved == item.trainer_reduce_dtype.resolved == "float32"
    assert item.trainer_compute_dtype.status == item.generator_dtype.status == "pending"
    assert item.generator_dtype.observed is None and item.generator_dtype.resolved is None
    assert item.generator_logprobs_mode.observed is None


def _trainer(config):
    from titaninfra.config._execution import resolve_execution
    from titaninfra.monitoring.experiment import performance_hparams, record_model_execution

    bound = SimpleNamespace(
        training=resolve_execution(config.train, config.model, rl=config),
        precision=SimpleNamespace(dtype="float32", param_dtype="bfloat16", reduce_dtype="float32"),
        parallelism=config.model,
    )
    record = performance_hparams(config.model, config.train, rl=config, trainer_config=bound)
    record_model_execution(record, config.model, None)
    return record


def test_selected_rank_and_generator_replica_have_independent_precision_evidence():
    config = _make_config()
    plan = preflight(rl=config, cluster=ClusterConfig(gpus_per_node=3))
    generator = {"dtype": "bfloat16", "logprobs_mode": "processed_logprobs"}
    actual = RuntimeReceipt(
        rank=1,
        recipe_sha256=plan.recipe_sha256,
        trainer_performance=_trainer(config),
        generator_replica=0,
        generator_numerics=generator,
    )
    item = plan.explain(rl=config, observed=actual).rl_numerics
    assert item.trainer_master_dtype.status == item.trainer_compute_dtype.status == "verified"
    assert item.trainer_reduce_dtype.status == "verified"
    assert item.generator_replica == 0
    assert item.generator_dtype.observed == "bfloat16"
    assert item.generator_dtype.status == "pending"  # an automatic choice has no static prediction
    assert item.generator_logprobs_mode.status == "verified"
    for change in (
        {"generator_replica": 1},
        {"generator_replica": True},
        {"generator_replica": None},
        {"generator_numerics": None},
        {"generator_numerics": {}},
        {"recipe_sha256": None},
        {"generator_numerics": dict(generator, dtype=True)},
        {"generator_numerics": dict(generator, logprobs_mode="raw_logprobs")},
        {"trainer_performance": dict(actual.trainer_performance, execution_source="recipe")},
        {"trainer_performance": dict(actual.trainer_performance, resolved={"compute_dtype": "float32"})},
    ):
        with pytest.raises(ValueError):
            plan.explain(rl=config, observed=replace(actual, **change))


def test_training_plans_have_no_generator_dependency(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "titaninfra.rl.numerics", None)
    recipe = dict(model=make_test_model_config(name="qwen3/8B"), train=make_test_train_config(seq_len=8))
    plan = preflight(**recipe, cluster=ClusterConfig(gpus_per_node=2))
    assert plan.rl_numerics is None and plan.explain(**recipe).rl_numerics is None
    with pytest.raises(ValueError, match="RL"):
        plan.explain(**recipe, observed=RuntimeReceipt(rank=0, generator_replica=0))
