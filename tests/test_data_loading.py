"""The ordinary input selection is explicit user intent, not a property of the optimizer."""

import json
from typing import get_args

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import ClusterConfig, RLConfig, TrainConfig, preflight


def _shared():
    return make_test_train_config(steps=2, global_batch_size=4, seq_len=2048, ckpt_interval=1)


@pytest.mark.parametrize("invalid", [{"data_loading": "grain"}, {"seq_len": -1}])
def test_invalid_inputs_do_not_report_a_spurious_worker_error(invalid):
    with pytest.raises(ValidationError) as error:
        make_test_train_config(**invalid)
    assert [issue["loc"] for issue in error.value.errors()] == [(next(iter(invalid)),)]


def test_ordinary_loading_distinguishes_default_from_explicit_streaming():
    field = TrainConfig.model_fields["data_loading"]
    assert get_args(field.annotation) == ("streaming", "full_preload")
    assert field.default == "streaming"
    train = _shared()
    assert train.uses_grain and not train.receives_rollouts
    assert "data_loading" not in train.model_fields_set
    assert "data_loading" not in TrainConfig.model_validate_json(train.model_dump_json()).model_fields_set
    assert train.num_workers == 1
    train.data_loading = "full_preload"
    assert not train.uses_grain and not train.receives_rollouts
    assert train.num_workers == 0
    assert "num_workers" not in train.model_fields_set
    assert TrainConfig.model_validate_json(train.model_dump_json()) == train
    other = train.model_copy(update={"data_loading": "streaming"})
    assert other.uses_grain and other.num_workers == 1
    assert "data_loading" in TrainConfig.model_validate_json(other.model_dump_json()).model_fields_set
    other.num_workers = 2
    with pytest.raises(ValidationError, match="num_workers"):
        other.data_loading = "full_preload"
    assert other.uses_grain and other.num_workers == 2


@pytest.mark.parametrize("legacy", ["grain", "in_memory", "torchtitan", None, "rollout"])
def test_no_legacy_names_or_values_in_fresh_recipes(legacy):
    train = _shared()
    original = train.model_dump_json()
    for bad in (
        {"data_backend": legacy},
        {"data_loading": legacy},
        {"data_backend": legacy, "data_loading": "streaming"},
    ):
        with pytest.raises(ValidationError, match="data_"):
            TrainConfig.model_validate(json.loads(original) | bad)
        with pytest.raises(ValidationError, match="data_"):
            train.model_copy(update=bad)
    assert train.model_dump_json() == original


@pytest.mark.parametrize("mode", ["streaming", "full_preload"])
def test_rollout_rejects_explicit_ordinary_loading_including_nested_edits(mode):
    shared = _shared()
    explicit = shared.model_copy(update={"data_loading": mode})
    recipe = _make_config(train=shared)
    original = recipe.model_dump_json()
    for value in (explicit, explicit.model_dump(), {"data_loading": mode}):
        with pytest.raises(ValidationError, match="Omit train.data_loading"):
            recipe.model_copy(update={"train": value})
    with pytest.raises(ValidationError, match="Omit train.data_loading"):
        recipe.train.data_loading = mode
    with pytest.raises(ValidationError, match="num_workers"):
        recipe.train.num_workers = 1
    with pytest.raises(ValidationError, match="data_backend"):
        recipe.model_copy(update={"train": {"data_backend": "in_memory"}})
    assert recipe.model_dump_json() == original


def test_rollout_workers_and_export_survive_repeated_binding_and_copy():
    shared = _shared()
    original = shared.model_dump_json()
    for source in (shared, shared.model_dump(), shared.model_dump(exclude_unset=True)):
        recipe = _make_config(train=source)
        recipe = recipe.model_copy(update={"train": {"optimizer": {"lr": 2e-5}}}, deep=True)
        recipe = RLConfig.model_validate_json(recipe.model_dump_json())
        assert recipe.train.optimizer.lr == 2e-5
        assert recipe.train.receives_rollouts and not recipe.train.uses_grain
        assert recipe.train.num_workers == 0
        assert {"data_loading", "num_workers"}.isdisjoint(recipe.train.model_fields_set)
        for record in (
            recipe.train.model_dump(),
            recipe.model_dump()["train"],
            json.loads(recipe.model_dump_json())["train"],
        ):
            assert {"data_loading", "data_backend"}.isdisjoint(record)
        with pytest.raises(ValueError, match="full rl="):
            preflight(model=recipe.model, train=recipe.train, cluster=ClusterConfig(gpus_per_node=2))
    assert shared.num_workers == 1 and shared.model_dump_json() == original
    assert shared.uses_grain and "data_loading" not in shared.model_fields_set


@pytest.mark.parametrize("option", [{"num_workers": 3}, {"prefetch_depth": -7}, {"worker_cpu_cores": 2}])
def test_rollout_archive_without_loader_cannot_mask_active_worker_settings(option):
    for marker in ({}, {"persistent_workers": False}):
        archived = _make_config().model_dump(mode="json")
        archived["train"].update(option | marker)
        with pytest.raises(ValidationError, match=next(iter(option))):
            RLConfig.from_manifest(archived)


@pytest.mark.parametrize(
    ("old", "mode"), [("grain", "streaming"), ("in_memory", "full_preload"), ("torchtitan", "full_preload")]
)
def test_archive_migration_uses_stage_and_leaves_source_untouched(old, mode):
    saved = _shared().model_dump(mode="json") | {"data_backend": old}
    original = json.dumps(saved)
    ordinary = TrainConfig.from_manifest(saved)
    assert ordinary.data_loading == mode and ordinary.num_workers == (1 if old == "grain" else 0)
    assert json.dumps(saved) == original
    with pytest.raises(ValueError, match="both"):
        TrainConfig.from_manifest(saved | {"data_loading": mode})
    archived = _make_config().model_dump(mode="json")
    archived["train"]["data_backend"] = old
    original = json.dumps(archived)
    with pytest.raises(ValidationError, match="data_backend"):
        RLConfig.model_validate_json(original)
    if old == "grain":
        with pytest.raises(ValueError, match="incompatible"):
            RLConfig.from_manifest(archived)
    else:
        restored = RLConfig.from_manifest(archived)
        assert restored.train.receives_rollouts and restored.train.num_workers == 0
        assert restored.model_dump(mode="json") == _make_config().model_dump(mode="json")
    assert json.dumps(archived) == original
    archived["train"]["data_loading"] = mode
    with pytest.raises(ValueError, match="both"):
        RLConfig.from_manifest(archived)
