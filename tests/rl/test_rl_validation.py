"""Validate RL edits before constructing a runtime or claiming training devices."""

import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from tests.conftest import make_test_train_config
from tests.rl.public_config_fixtures import _algorithm, _generator, _make_config, _message_environment, _resources
from titaninfra.config import (
    ExpertReplayConfig,
    FunctionRubricConfig,
    IFEnvironmentConfig,
    RLConfig,
    RLGymEnvironmentConfig,
    ScheduleMode,
    VLLMConfig,
)
from titaninfra.rl import RLTrainer


def _pool(credits):
    return _resources(global_rollout_pool=True, generator_gpus=8, max_concurrent_rollouts=credits)


_EVAL_ERROR = "train.val_streams.*train.eval_freq.*train.eval_steps.*RLConfig.evaluation"
_ORDER_ERROR = "train.shuffle.*train.shuffle_seed.*environment dataset"


@pytest.mark.parametrize("change, error", [
    ({"eval_freq": 2}, _EVAL_ERROR),
    ({"eval_steps": 1}, _EVAL_ERROR),
    ({"val_streams": [{"local": "/tmp/val"}], "eval_steps": 1}, _EVAL_ERROR),
    ({"shuffle": True}, _ORDER_ERROR),
    ({"shuffle_seed": 42}, _ORDER_ERROR),
])
def test_rl_rejects_ordinary_loader_settings(change, error):
    config = _make_config()
    plain = config.train.model_copy(update=change)
    original = config.model_dump(mode="json")
    assert RLConfig.model_validate(original) == config
    with pytest.raises(ValidationError, match=error):
        config.model_copy(update={"train": change})
    with pytest.raises(ValidationError, match=error):
        config.model_copy(update={"train": plain})
    assert config.model_dump(mode="json") == original
    with pytest.raises(ValidationError, match=error):
        RLConfig.model_validate({**original, "train": plain.model_dump(mode="json")})


def test_rl_train_replacement_requires_a_validated_copy():
    config = _make_config()
    original = config.train
    with pytest.raises(ValidationError) as exc:
        config.train = original.model_copy(deep=True)
    assert [(item["loc"], item["type"]) for item in exc.value.errors()] == [(("train",), "frozen_instance")]
    assert config.train is original


def test_rl_binds_only_omitted_loading_modes_without_mutating_the_shared_train():
    train = make_test_train_config(steps=2, global_batch_size=4, seq_len=2048, ckpt_interval=1)
    source = train.model_dump(exclude_unset=True)
    assert "data_loading" not in source
    for inputs in (train, source):
        config = _make_config(train=inputs)
        assert config.train.receives_rollouts and not config.train.uses_grain
        assert "data_loading" not in config.model_dump()["train"]
        assert RLConfig.model_validate_json(config.model_dump_json()) == config
    assert train.uses_grain and train.data_loading == "streaming"
    assert train.model_dump(exclude_unset=True) == source
    assert "data_loading" not in train.model_fields_set


@pytest.mark.parametrize("mode", ["streaming", "full_preload"])
def test_rl_rejects_explicit_ordinary_loading_for_typed_and_dictionary_recipes(mode):
    train = make_test_train_config(steps=2, global_batch_size=4, seq_len=2048, ckpt_interval=1, data_loading=mode)
    message = r"RL receives rollout batches directly.*Omit train\.data_loading"
    for explicit in (train, train.model_dump(exclude_unset=True)):
        with pytest.raises(ValidationError, match=message):
            _make_config(train=explicit)
    with pytest.raises(ValidationError, match=message):
        _make_config().model_copy(update={"train": {"data_loading": mode}})


@pytest.mark.parametrize("backend", ["torchtitan", "in_memory"])
def test_rl_historical_inline_input_does_not_become_an_ordinary_loader(backend):
    saved = _make_config().model_dump(mode="json")
    saved["train"]["data_backend"] = backend
    raw = json.dumps(saved)
    with pytest.raises(ValidationError, match="data_backend"):
        RLConfig.model_validate_json(raw)
    restored = RLConfig.from_manifest(saved)
    assert restored.train.receives_rollouts and not restored.train.uses_grain
    assert not {"data_loading", "data_backend"}.intersection(restored.model_dump()["train"])
    assert json.dumps(saved) == raw


@pytest.mark.parametrize(("credits", "slots", "too_few"), [(32, 4, 2), (32, 4, 3), (33, 5, 4)])
def test_w199_global_pool_uses_ceiling_across_construction_copy_and_reload(credits, slots, too_few):
    resources = _pool(credits)
    config = _make_config(resources=resources, generator=_generator(max_num_seqs=slots))
    saved = config.model_dump_json()
    assert RLConfig.model_validate_json(saved) == config
    message = rf"generator.max_num_seqs={too_few}.*at least {slots}.*max_concurrent_rollouts={credits}.*generator_gpus=8"
    with pytest.raises(ValidationError, match=message):
        _make_config(resources=resources, generator=_generator(max_num_seqs=too_few))
    with pytest.raises(ValidationError, match=message):
        config.model_copy(update={"generator": {"max_num_seqs": too_few}}, deep=True)
    payload = json.loads(saved)
    payload["generator"]["max_num_seqs"] = too_few
    with pytest.raises(ValidationError, match=message):
        RLConfig.model_validate_json(json.dumps(payload))
    assert config.model_dump_json() == saved


def test_capacity_revalidates_the_resource_side_before_worker_startup():
    config = _make_config(resources=_pool(32), generator=_generator(max_num_seqs=4))
    factory = Mock(side_effect=AssertionError("unexpected runtime startup"))
    for resources in (_pool(33), {"max_concurrent_rollouts": 33}, {"generator_gpus": 7}):
        with pytest.raises(ValidationError, match="generator.max_num_seqs"):
            RLTrainer(config.model_copy(update={"resources": resources}), runtime_factory=factory).run()
    factory.assert_not_called()
    assert config.resources.max_concurrent_rollouts == 32
    assert config.resources.generator_gpus == 8


def test_token_capacity_follows_explicit_or_derived_slots():
    generator = _generator(max_num_batched_tokens=4)
    config = _make_config(resources=_pool(32), generator=generator)
    assert "max_num_seqs" not in config.generator.model_fields_set
    with pytest.raises(ValidationError, match="max_num_batched_tokens.*max_num_seqs=5"):
        config.model_copy(update={"resources": _pool(33)})
    with pytest.raises(ValidationError, match="max_num_batched_tokens.*max_num_seqs=5"):
        generator.model_copy(update={"max_num_seqs": 5})
    updated = config.model_copy(update={"resources": _pool(33), "generator": {"max_num_batched_tokens": 5}})
    assert updated.generator.max_num_seqs is None
    assert "max_num_seqs" not in updated.generator.model_fields_set


def test_r3_rejects_either_conflicting_override_and_preserves_unresolved_defaults():
    replay = ExpertReplayConfig()
    assert replay.model_dump() == {}
    assert replay.model_copy(update={"record_artifacts": True}).model_dump() == {"record_artifacts": True}
    config = _make_config(algorithm=_algorithm(expert_replay=replay))
    assert config.algorithm.expert_replay.enabled and config.generator.enable_prefix_caching
    with pytest.raises(ValidationError, match="expert_replay.enabled.*enable_prefix_caching"):
        config.model_copy(update={"generator": {"enable_prefix_caching": False}})
    disabled = config.model_copy(update={
        "algorithm": {"expert_replay": {"enabled": False}},
        "generator": {"enable_prefix_caching": False},
    })
    with pytest.raises(ValidationError, match="expert_replay.enabled.*enable_prefix_caching"):
        disabled.model_copy(update={"algorithm": {"expert_replay": {"enabled": True}}})
    assert RLConfig.model_validate_json(disabled.model_dump_json()) == disabled
    assert not disabled.algorithm.expert_replay.enabled and not disabled.generator.enable_prefix_caching


def test_r3_isolation_rechecks_both_generator_fields_and_parent_turns(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_config

    config = build_config(tmp_path, saturated=True)
    assert config.generator.inkling2_r3_cache_isolation
    assert RLConfig.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(ValidationError, match="inkling2_r3_cache_isolation.*cache_salt"):
        config.model_copy(update={"generator": {"cache_salt": "shared"}})
    shared = config.generator.model_copy(update={"inkling2_r3_cache_isolation": False, "cache_salt": "shared"})
    with pytest.raises(ValidationError, match="inkling2_r3_cache_isolation.*cache_salt"):
        shared.model_copy(update={"inkling2_r3_cache_isolation": True})
    with pytest.raises(ValidationError, match="inkling2_r3_cache_isolation"):
        config.model_copy(update={"environment": {"max_turns": 2}})
    assert config.generator.cache_salt is None and config.environment.max_turns == 1


def test_partial_sampling_edits_resolve_mirrors_and_reject_explicit_disagreement():
    config = _make_config()
    update = {"rollout": {"temperature": 0.7}, "generator": {"max_num_seqs": 8}}
    changed = config.model_copy(update=update, deep=True)
    assert changed.generator.temperature == changed.rollout.temperature == 0.7
    assert changed.generator.max_num_seqs == 8
    assert changed.model_fields_set == config.model_fields_set
    assert changed.train is not config.train
    with pytest.raises(ValidationError, match="temperature"):
        config.model_copy(update={**update, "generator": {"temperature": 0.8}})
    assert config.generator.temperature == 1 and config.generator.max_num_seqs is None


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"resources": {"rollout_workers": 0}}, "rollout_workers"),
        ({"weights": {"nccl_base_port": 18090}}, "port ranges overlap"),
        ({"schedule": {"mode": ScheduleMode.STATIC_DISJOINT}}, "mode"),
        ({"stability": {"mode": "freeze_policy"}}, "strict_native"),
        ({"rollout_test": {"sample_count": 3, "max_accuracy": 0.9}}, "rollout_test.sample_count"),
        ({"resources_typo": {}}, "resources_typo"),
    ],
)
def test_unrelated_sections_cannot_bypass_recipe_checks(update, message):
    config = _make_config()
    before = config.model_dump_json()
    with pytest.raises(ValidationError, match=message):
        config.model_copy(update=update)
    assert config.model_dump_json() == before


@pytest.mark.parametrize(("field", "value"), [
    ("top_k", True), ("policy_version", 1.0), ("max_num_seqs", False),
    ("request_timeout_seconds", float("inf")), ("top_p", float("nan")),
])
def test_invalid_nested_values_keep_their_locations(field, value):
    config = _make_config()
    with pytest.raises(ValidationError) as caught:
        config.model_copy(update={"generator": {field: value}})
    assert caught.value.errors()[0]["loc"] == ("generator", field)


def test_replay_requires_a_possible_router_and_a_live_artifact_source():
    spec = ExpertReplayConfig(top_k=4, num_experts=4)
    with pytest.raises(ValidationError, match="top_k.*num_experts"):
        spec.model_copy(update={"top_k": 5})
    with pytest.raises(ValidationError, match="top_k.*num_experts"):
        spec.model_copy(update={"num_experts": 3})
    with pytest.raises(ValidationError, match="record_artifacts"):
        ExpertReplayConfig(enabled=False, record_artifacts=True)


def test_replica_port_range_checks_both_endpoints():
    with pytest.raises(ValidationError, match="port"):
        VLLMConfig(base_url="http://localhost:0")
    config = _make_config(generator=_generator(base_url="http://localhost:65535"))
    with pytest.raises(ValidationError, match="generator.base_url.*resources.generator_gpus"):
        config.model_copy(update={"resources": {"generator_gpus": 2}})


def test_gym_updates_refresh_only_derived_inputs():
    env = IFEnvironmentConfig(max_context_tokens=2048)
    updated = env.model_copy(update={"gym": {"source": "builtin_multi"}})
    assert updated.max_turns == 3 and updated.dataset_kwargs == updated.gym.model_dump(mode="json")
    assert env.max_turns == 1
    with pytest.raises(ValidationError, match="max_turns"):
        env.model_copy(update={"gym": {"source": "builtin_multi"}, "max_turns": 1})
    gym = RLGymEnvironmentConfig(max_context_tokens=2048)
    changed = gym.model_copy(update={"gym": {"seed": 123}})
    assert changed.dataset_kwargs["seed"] == 123
    with pytest.raises(ValidationError, match="dataset_kwargs"):
        gym.model_copy(update={"gym": {"seed": 123}, "dataset_kwargs": gym.dataset_kwargs})


def test_no_ignored_or_malformed_session_options():
    with pytest.raises(ValidationError, match="rubric.fn"):
        FunctionRubricConfig(fn="missing_module")
    with pytest.raises(ValidationError, match="turn_ledger"):
        _message_environment(turn_ledger=" ")
    with pytest.raises(ValidationError, match="require_session_score"):
        _message_environment(require_session_score=1)
