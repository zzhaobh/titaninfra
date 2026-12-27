"""Public behavior across overlapping RL recipe checks and nested edits."""

import pytest
from pydantic import ValidationError

from examples.rl.inkling2_mini_grpo import build_config
from tests.rl.public_config_fixtures import _algorithm, _generator, _make_config, _rollout
from titaninfra.config import AsyncConfig, ColocatedGPUConfig, ExpertReplayConfig, RLConfig, TrainConfig


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("automatic", [None, -1])
def test_rl_batch_tracks_algorithm_across_edits_without_mutating_input(typed, automatic):
    data = _make_config().model_dump()
    train = data["train"]
    train.pop("global_batch_size")
    if automatic is not None:
        train["global_batch_size"] = automatic
    if typed:
        data["train"] = TrainConfig.model_validate(train)
    recipe = RLConfig.model_validate(data)
    assert recipe.train.global_batch_size == 4
    assert "global_batch_size" not in recipe.train.model_fields_set
    if typed:
        assert data["train"].global_batch_size == -1
    else:
        assert train.get("global_batch_size") == automatic
    edited = recipe.model_copy(update={"algorithm": {"group_size": 4}, "train": {"local_batch_size": 3}})
    assert edited.train.global_batch_size == 8
    assert recipe.train.global_batch_size == 4
    assert RLConfig.model_validate_json(edited.model_dump_json()) == edited
    edited.train.local_batch_size = 2
    assert edited.train.global_batch_size == 8
    assert "global_batch_size" not in edited.train.model_dump(exclude_unset=True)


def test_explicit_rl_batch_is_a_checked_constraint_and_can_be_reset():
    legacy = _make_config()
    assert legacy.train.global_batch_size == 4
    with pytest.raises(ValidationError, match=r"train.global_batch_size must equal .*8.*got 4.*omit"):
        legacy.model_copy(update={"algorithm": {"group_size": 4}})
    assert legacy.train.global_batch_size == 4
    reset = legacy.model_copy(update={"train": {"global_batch_size": -1}, "algorithm": {"group_size": 4}})
    assert reset.train.global_batch_size == 8
    assert reset.model_copy(update={"algorithm": {"group_size": 2}}).train.global_batch_size == 4


def test_rollout_preset_keeps_auto_batch_editable_unless_explicitly_resized():
    from titaninfra.rl.rollout_presets import apply_rollout_variant, get_rollout_variant

    recipe = _make_config(algorithm=_algorithm(expert_replay=ExpertReplayConfig(enabled=False)))
    recipe = recipe.model_copy(update={"train": {"global_batch_size": -1}, "algorithm": {"num_prompts_per_step": 4}})
    variant = get_rollout_variant("baseline")
    tuned = apply_rollout_variant(recipe, variant)
    assert tuned.train.global_batch_size == 8
    assert tuned.model_copy(update={"algorithm": {"group_size": 4}}).train.global_batch_size == 16
    resized = apply_rollout_variant(recipe, variant, align_prompt_batch=True)
    assert resized.train.global_batch_size == 4


def _first_error(data, prefix):
    with pytest.raises(ValidationError) as caught:
        RLConfig.model_validate(data)
    (error,) = caught.value.errors()
    assert error["loc"] == ()
    assert error["type"] == "value_error"
    assert str(error["ctx"]["error"]).startswith(prefix)


def test_placement_precedes_candidate_sampling_and_training_inputs():
    recipe = _make_config()
    data = recipe.model_dump()
    data["resources"] = ColocatedGPUConfig(gpus=2)
    data["schedule"] = AsyncConfig()
    data["algorithm"]["max_candidate_groups"] = 3
    data["train"]["shuffle"] = True

    _first_error(data, "AsyncConfig requires resources=DisjointGPUConfig")
    data["resources"] = recipe.resources
    _first_error(data, "algorithm.max_candidate_groups requires SyncConfig")
    del data["algorithm"]["max_candidate_groups"]
    _first_error(data, "RL does not use train.shuffle")


def test_first_error_from_rollout_budget_through_initial_publication():
    # Repair one field at a time. Every remaining conflict must still be checked.
    recipe = _make_config()
    data = recipe.model_dump()
    data["rollout"].update(max_prompt_tokens=2048, top_p=0.9)
    data["rollout_test"] = {"sample_count": 1}
    data["train"]["global_batch_size"] = 3
    data["generator"].update(
        base_url="http://127.0.0.1:29500",
        enable_prefix_caching=False,
        temperature=0.5,
        policy_version=1,
    )
    data["stability"]["mode"] = "freeze_policy"
    data["algorithm"]["kl_coef"] = 0.1
    data["environment"]["max_turns"] = 2

    _first_error(data, "rollout.max_prompt_tokens + rollout.max_response_tokens must fit train.seq_len")
    data["rollout"]["max_prompt_tokens"] = recipe.rollout.max_prompt_tokens
    _first_error(data, "rollout_test.sample_count must be divisible")
    data["rollout_test"] = None
    _first_error(data, "train.global_batch_size must equal")
    data["train"]["global_batch_size"] = recipe.train.global_batch_size
    _first_error(data, "generator HTTP and NCCL replica port ranges overlap")
    data["generator"]["base_url"] = recipe.generator.base_url
    _first_error(data, "RLTrainer currently supports stability.mode='strict_native' only")
    data["stability"]["mode"] = recipe.stability.mode
    _first_error(data, "P2 production GRPOLoss has no KL term")
    data["algorithm"]["kl_coef"] = 0.0
    _first_error(data, "RL requires an unmasked sampling point")
    data["rollout"]["top_p"] = 1.0
    _first_error(data, "algorithm.expert_replay.enabled requires generator.enable_prefix_caching=True")
    data["generator"]["enable_prefix_caching"] = True
    _first_error(data, "generator and rollout sampling/token budgets must agree: temperature")
    data["generator"]["temperature"] = recipe.rollout.temperature
    _first_error(data, "initial run must start at policy_version=0")
    data["generator"]["policy_version"] = 0
    _first_error(data, "P2 single-turn environment requires environment.max_turns=1")
    data["environment"]["max_turns"] = 1
    assert RLConfig.model_validate(data).model_dump() == recipe.model_dump()


def test_default_resolution_preserves_the_callers_explicit_inputs():
    algorithm = _algorithm(expert_replay=ExpertReplayConfig(record_artifacts=True))
    generator = _generator()
    fields = generator.model_fields_set.copy()
    recipe = _make_config(algorithm=algorithm, generator=generator, rollout=_rollout(temperature=0.8))

    assert recipe.algorithm.expert_replay.enabled and recipe.algorithm.expert_replay.record_artifacts
    assert recipe.generator.enable_prefix_caching and recipe.generator.temperature == 0.8
    assert generator.model_fields_set == fields
    assert fields.isdisjoint({"temperature", "enable_prefix_caching"})
    assert algorithm.expert_replay.model_fields_set == {"record_artifacts"}
    assert not algorithm.expert_replay.enabled and not generator.enable_prefix_caching

    # A supplied default is still an explicit choice, even after resolving R3.
    with pytest.raises(ValidationError, match="sampling/token budgets"):
        _make_config(generator=_generator(temperature=generator.temperature), rollout=_rollout(temperature=0.8))
    with pytest.raises(ValidationError, match="enable_prefix_caching"):
        _make_config(generator=_generator(enable_prefix_caching=generator.enable_prefix_caching))


def test_nested_sampling_edits_refresh_mirrors_and_preserve_failure_location():
    recipe = _make_config()
    original = recipe.model_dump()
    fields = recipe.generator.model_fields_set.copy()
    edited = recipe.model_copy(update={"rollout": {"temperature": 0.7, "max_response_tokens": 128}})
    assert edited.generator.temperature == 0.7 and edited.generator.max_tokens == 128
    assert edited.generator.enable_prefix_caching

    with pytest.raises(ValidationError, match="sampling/token budgets") as conflict:
        recipe.model_copy(update={"rollout": {"temperature": 0.7}, "generator": {"temperature": 0.5}})
    assert conflict.value.errors()[0]["loc"] == ()
    with pytest.raises(ValidationError) as invalid:
        recipe.model_copy(update={"rollout": {"max_response_tokens": 0}})
    assert invalid.value.errors()[0]["loc"] == ("rollout", "max_response_tokens")
    with pytest.raises(ValidationError) as frozen:
        recipe.rollout = _rollout(temperature=0.7)
    assert frozen.value.errors()[0]["type"] == "frozen_instance"
    train_fields = recipe.train.model_fields_set.copy()
    with pytest.raises(ValidationError):
        recipe.train.global_batch_size = 0
    assert recipe.train.model_fields_set == train_fields
    assert recipe.model_dump() == original and recipe.generator.model_fields_set == fields

    # A locally legal nested edit still needs the recipe-level batch check.
    recipe.train.global_batch_size = 3
    with pytest.raises(ValidationError, match="train.global_batch_size must equal") as invalid_recipe:
        RLConfig.model_validate(recipe)
    assert invalid_recipe.value.errors()[0]["loc"] == ()


def test_mini_effort_and_replay_survive_round_trip_and_rejected_edit(tmp_path):
    recipe = build_config(tmp_path, gpus=4, reasoning_effort="medium")
    archived = recipe.model_dump(mode="json")
    assert archived["rollout"]["effort"] == "medium" and "reasoning_effort" not in archived["renderer"]
    restored = RLConfig.model_validate(archived)
    assert restored.renderer.reasoning_effort == 0.7
    assert restored.algorithm.expert_replay.num_route_layers == 48
    assert restored.generator.enable_prefix_caching and restored.generator.inkling2_r3_cache_isolation

    updated = restored.model_copy(update={"rollout": {"effort": "low"}})
    assert updated.renderer.reasoning_effort == 0.2
    with pytest.raises(ValidationError, match="renderer.reasoning_effort must agree with rollout.effort"):
        restored.model_copy(update={"rollout": {"effort": "low"}, "renderer": {"reasoning_effort": 0.9}})
    assert restored.model_dump(mode="json") == archived
