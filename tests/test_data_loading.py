"""The ordinary input selection is explicit user intent, not a property of the optimizer."""

import json
from typing import get_args

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_train_config
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import ClusterConfig, RLConfig, TrainConfig, preflight

_WORKER_FIELDS = {"num_workers", "worker_cpu_cores", "multimodal_worker_cpu_ratio", "grain_worker_limit"}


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
    train.data_loading = "full_preload"
    assert not train.uses_grain and not train.receives_rollouts
    assert _WORKER_FIELDS.isdisjoint(train.model_dump())
    assert TrainConfig.model_validate_json(train.model_dump_json()) == train
    other = train.model_copy(update={"data_loading": "streaming"})
    assert other.uses_grain
    assert "data_loading" in TrainConfig.model_validate_json(other.model_dump_json()).model_fields_set
    other.prefetch_depth = 2
    with pytest.raises(ValidationError, match="prefetch_depth"):
        other.data_loading = "full_preload"
    assert other.uses_grain and other.prefetch_depth == 2


@pytest.mark.parametrize("loading", [{}, {"data_loading": "streaming"}, {"data_backend": "grain"}])
@pytest.mark.parametrize("limit", [0, 1, 64])
def test_grain_archive_discards_worker_limits_but_keeps_prefetch_depth(loading, limit):
    payload = _shared().model_dump(mode="json") | loading | {
        "num_workers": limit, "worker_cpu_cores": 2, "multimodal_worker_cpu_ratio": 0.25, "prefetch_depth": 3,
    }
    original = json.dumps(payload)
    train = TrainConfig.from_manifest(payload)
    assert json.dumps(payload) == original
    assert train.uses_grain and _WORKER_FIELDS.isdisjoint(train.model_fields_set)
    train = train.model_copy(update={"optimizer": {"lr": 3e-5}}, deep=True)
    for options in ({}, {"exclude_unset": True}, {"exclude_defaults": True}):
        exported = json.loads(train.model_dump_json(**options))
        assert _WORKER_FIELDS.isdisjoint(exported)
        assert exported["prefetch_depth"] == 3
        assert TrainConfig.model_validate(exported).prefetch_depth == 3
        assert TrainConfig.from_manifest(exported).prefetch_depth == 3


def test_worker_schema_leaves_automatic_allocation_to_binding():
    assert _WORKER_FIELDS.isdisjoint(TrainConfig.model_fields)
    train = _shared()
    assert all(not hasattr(train, name) for name in _WORKER_FIELDS)
    for mode in ("validation", "serialization"):
        properties = TrainConfig.model_json_schema(mode=mode)["properties"]
        assert _WORKER_FIELDS.isdisjoint(properties)
        field = properties["prefetch_depth"]
        assert (field["default"], field["minimum"], field["maximum"]) == (2, 1, 64)


@pytest.mark.parametrize(
    ("name", "value"),
    [("num_workers", 0), ("worker_cpu_cores", None), ("multimodal_worker_cpu_ratio", 1.0), ("grain_worker_limit", 1)],
)
def test_stale_worker_options_require_removal_even_at_old_defaults(name, value):
    train = _shared()
    change = {name: value}
    message = rf"Remove train\.{name}.*automatically"
    with pytest.raises(ValidationError, match=message):
        make_test_train_config(**change)
    with pytest.raises(ValidationError, match=message):
        TrainConfig.model_validate_json(json.dumps(train.model_dump(mode="json") | change))
    with pytest.raises(ValidationError, match=message):
        train.model_copy(update=change)
    with pytest.raises(ValidationError, match=message):
        _make_config().model_copy(update={"train": change})
    if name == "grain_worker_limit":
        # The old Python property was never a serialized field.
        with pytest.raises(ValidationError, match=message):
            TrainConfig.from_manifest(train.model_dump() | change)


@pytest.mark.parametrize("explicit", [False, True])
def test_grain_prepare_keeps_prefetch_depth_during_asset_and_budget_binding(tmp_path, monkeypatch, explicit):
    from titaninfra.data import grain_cli, grain_prepare

    train = make_test_train_config()
    if explicit:
        train = train.model_copy(update={"prefetch_depth": 1})
    source = tmp_path / "messages.jsonl"
    source.touch()
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({
        "hf_ckpt_path": str(tmp_path),
        "train": train.model_dump(mode="json", exclude_defaults=True),
        "streams": [dict(local=str(source), data_type="messages", tokenizer_name="qwen3", repeat=2)],
    }))
    # Intercept the CLI at the boundary where it would load tokenizer assets.
    monkeypatch.setattr(grain_prepare, "prepare_stream", lambda stream, train, **kwargs: train)
    args = grain_cli._parser().parse_args(["prepare", str(source), "--recipe", str(recipe)])
    bound = grain_cli._prepare(args)
    assert bound.tokenizer_path == str(tmp_path) and bound.grain_budget_policy == "cumulative"
    assert bound.prefetch_depth == (1 if explicit else 2)
    assert ("prefetch_depth" in bound.model_fields_set) == explicit
    assert _WORKER_FIELDS.isdisjoint(bound.model_dump())
    stale = json.loads(recipe.read_text())
    stale["train"]["num_workers"] = 0
    recipe.write_text(json.dumps(stale))
    with pytest.raises(ValidationError, match=r"Remove train\.num_workers"):
        grain_cli._prepare(args)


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
        assert (_WORKER_FIELDS | {"data_loading"}).isdisjoint(recipe.train.model_fields_set)
        for record in (
            recipe.train.model_dump(),
            recipe.model_dump()["train"],
            json.loads(recipe.model_dump_json())["train"],
        ):
            assert (_WORKER_FIELDS | {"data_loading", "data_backend"}).isdisjoint(record)
        with pytest.raises(ValueError, match="full rl="):
            preflight(model=recipe.model, train=recipe.train, cluster=ClusterConfig(gpus_per_node=2))
    assert shared.model_dump_json() == original
    assert shared.uses_grain and "data_loading" not in shared.model_fields_set


@pytest.mark.parametrize(
    "option", [{"num_workers": 3}, {"prefetch_depth": -7}, {"worker_cpu_cores": 2}, {"multimodal_worker_cpu_ratio": 2.0}]
)
def test_rollout_archive_without_loader_cannot_mask_active_worker_settings(option):
    for marker in ({}, {"persistent_workers": False}):
        archived = _make_config().model_dump(mode="json")
        archived["train"].update(option | marker)
        with pytest.raises(ValidationError, match=next(iter(option))):
            RLConfig.from_manifest(archived)


def test_rollout_archive_only_recognizes_inactive_defaults_in_their_historical_format():
    config = _make_config()
    archived = config.model_dump(mode="json")
    archived["train"].update(num_workers=0, worker_cpu_cores=None)
    assert RLConfig.from_manifest(archived).model_dump(mode="json") == config.model_dump(mode="json")
    archived["train"].update(num_workers=1, prefetch_depth=2, multimodal_worker_cpu_ratio=1.0)
    with pytest.raises(ValidationError, match="num_workers"):
        RLConfig.from_manifest(archived)
    archived["train"]["persistent_workers"] = False
    original = json.dumps(archived)
    assert RLConfig.from_manifest(archived).model_dump(mode="json") == config.model_dump(mode="json")
    assert json.dumps(archived) == original


@pytest.mark.parametrize(
    ("old", "mode"), [("grain", "streaming"), ("in_memory", "full_preload"), ("torchtitan", "full_preload")]
)
def test_archive_migration_uses_stage_and_leaves_source_untouched(old, mode):
    saved = _shared().model_dump(mode="json") | {"data_backend": old}
    original = json.dumps(saved)
    ordinary = TrainConfig.from_manifest(saved)
    assert ordinary.data_loading == mode and _WORKER_FIELDS.isdisjoint(ordinary.model_dump())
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
        assert restored.train.receives_rollouts and _WORKER_FIELDS.isdisjoint(restored.train.model_dump())
        assert restored.model_dump(mode="json") == _make_config().model_dump(mode="json")
    assert json.dumps(archived) == original
    archived["train"]["data_loading"] = mode
    with pytest.raises(ValueError, match="both"):
        RLConfig.from_manifest(archived)
