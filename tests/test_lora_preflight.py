"""LoRA planning must resolve the actual spec without mutating the recipe."""

import json

import pytest

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import ClusterConfig, LoRAConfig, preflight
from titaninfra.planning.shapes import inspect_shapes


def _recipe(**lora):
    model = make_test_model_config(name="qwen3/debugmodel", lora=LoRAConfig(rank=8, **lora))
    train = make_test_train_config(
        data_loading="full_preload", global_batch_size=2, steps=3, scheduler={"warmup_steps": 0}
    )
    return model, train


def test_geometry_only_does_not_infer_parameter_ownership():
    model, train = _recipe()
    report = inspect_shapes(model, train=train, dp_shard=1, layouts=False)
    assert report.lora is None and report.global_parameters is None
    assert any("model.lora" in reason for reason in report.pending)


def test_meta_targets_and_costs_have_distinct_evidence():
    pytest.importorskip("torchtitan")
    model, train = _recipe(target_modules=["wqkv"])
    before = model.model_dump_json(), train.model_dump_json()
    report = inspect_shapes(model, train=train, dp_shard=1)
    assert report.lora is not None
    paths = report.lora["resolved_paths"]
    assert paths and all(path.endswith(".wqkv") for path in paths)
    assert report.global_parameters == report.lora["total_parameters"]
    assert 0 < report.lora["trainable_parameters"] < report.global_parameters
    assert report.lora["trainable_fraction"] == pytest.approx(
        report.lora["trainable_parameters"] / report.global_parameters
    )
    assert report.pending and not report.local_parameters
    assert json.loads(json.dumps(report.lora))["resolved_paths"] == list(paths)
    assert (model.model_dump_json(), train.model_dump_json()) == before


def test_partial_explicit_target_is_a_failed_check():
    pytest.importorskip("torchtitan")
    model, train = _recipe(target_modules=["wqkv", "missing.projection"])
    plan = preflight(model=model, train=train, cluster=ClusterConfig(gpus_per_node=1), analyze_shapes=True)
    candidate = plan.candidates[0]
    assert not candidate.valid
    assert any(
        check.status == "fail" and "model.lora" in check.fields and "missing.projection" in check.reason
        for check in candidate.checks
    )
