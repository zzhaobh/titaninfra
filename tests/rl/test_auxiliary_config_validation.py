"""Configuration checks that need no dataset, serving process or device."""

import json
import math

import pytest
from pydantic import ValidationError

from titaninfra.config import (
    CompactionConfig,
    CurriculumConfig,
    DecimalArithmeticConfig,
    EvaluationConfig,
    FunctionEnvConfig,
    IFEnvironmentConfig,
    IFGymConfig,
    LegCountingConfig,
    MessageRolloutConfig,
    PartialRolloutConfig,
    PolicyCompactionConfig,
    RepetitionDetectionConfig,
    RLGymConfig,
    RLGymEnvironmentConfig,
    SearchTaskConfig,
    ToolTaskPair,
    WordSortingConfig,
)
from titaninfra.config._benchmarks import (
    BenchmarkConfig,
    DecodeThroughputConfig,
    ExperimentControls,
    ImageR3PrecisionConfig,
    PrecisionThresholds,
    StatisticalThresholds,
    TraceConfig,
    VisionR3Capacity,
)

PAIR = dict(dataset="tasks:load", factory="tasks:create", rubric="tasks:score", dataset_seed=0, tool="search")
REPEATS = dict(min_pattern_size=0, max_pattern_size=1, min_count=2, reward=-1.0)


@pytest.mark.parametrize(
    ("model", "options", "bad", "diagnostic"),
    [
        (SearchTaskConfig, {}, {"question": "  "}, "question"),
        (SearchTaskConfig, {}, {"context": "\t"}, "context"),
        (SearchTaskConfig, {}, {"query": " "}, "query"),
        (DecimalArithmeticConfig, {"precision": 5}, {"precision": 4}, "max_num_decimal_places"),
        (LegCountingConfig, {"max_animals": 37}, {"max_animals": 38}, "available animals"),
        (CurriculumConfig, {"levels": (1, 2, 2, 3)}, {"levels": (1, True)}, "levels"),
        (CurriculumConfig, {}, {"levels": [2.0]}, "levels"),
        (CurriculumConfig, {}, {"levels": [4]}, "levels"),
        (CurriculumConfig, {}, {"process_weight": math.nan}, "process_weight"),
        (IFGymConfig, {"size": 1}, {"size": 0}, "size"),
        (RLGymConfig, {"search": None}, {"arithmetic": None}, "at least one enabled task"),
        (PartialRolloutConfig, {}, {"mixed_version_policy": "ignore"}, "mixed_version_policy"),
        (FunctionEnvConfig, {}, {"max_turns": True}, "max_turns"),
        (FunctionEnvConfig, {}, {"rollout_fn": "tasks:"}, "rollout_fn"),
        (MessageRolloutConfig, {}, {"timeout_seconds": True}, "timeout_seconds"),
        (MessageRolloutConfig, {}, {"require_session_score": "false"}, "require_session_score"),
        (MessageRolloutConfig, {}, {"turn_ledger": "  "}, "turn_ledger"),
        (ToolTaskPair, PAIR, {"factory": "not a path"}, "factory"),
        (ToolTaskPair, PAIR, {"dataset_seed": False}, "dataset_seed"),
        (RepetitionDetectionConfig, REPEATS, {"reward": -math.inf}, "reward"),
        (RepetitionDetectionConfig, REPEATS, {"min_pattern_size": 2}, "max_pattern_size"),
        (RepetitionDetectionConfig, REPEATS, {"min_count": 1}, "min_count"),
        (TraceConfig, {"tokens": 8191}, {"tokens": 8192}, "tokens"),
        (ExperimentControls, {"checkpoint_interval": 8}, {"checkpoint_interval": 6}, "checkpoint_interval"),
        (VisionR3Capacity, {"max_num_seqs": 16}, {"groups_per_replica": 4}, "max_num_seqs"),
        (DecodeThroughputConfig, {}, {"sustained_seconds": math.inf}, "sustained_seconds"),
        (BenchmarkConfig, {"per_card": 8}, {"max_num_batched_tokens": 7}, "per_card"),
    ],
)
def test_constructor_reload_and_copy_agree(model, options, bad, diagnostic):
    original = model(**options)
    serialized = original.model_dump_json()
    restored = model.model_validate_json(serialized)
    assert restored == original
    with pytest.raises(ValidationError, match=diagnostic):
        model(**(options | bad))
    with pytest.raises(ValidationError, match=diagnostic):
        model.model_validate(options | bad)
    with pytest.raises(ValidationError, match=diagnostic):
        restored.model_copy(update=bad)
    with pytest.raises(ValidationError, match="unknown_option"):
        restored.model_copy(update={"unknown_option": 1})
    assert restored.model_dump_json() == serialized


@pytest.mark.parametrize("model", [FunctionEnvConfig, EvaluationConfig])
@pytest.mark.parametrize(
    "invalid",
    [{"items": [{1: "converted"}]}, {"items": [{"score": math.nan}]}, {"rate": math.inf}],
)
def test_dataset_arguments_must_survive_json_without_coercion(model, invalid):
    config = model(dataset="tasks:Stream", dataset_kwargs={"items": [{"score": 0.0}]})
    assert model.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(ValidationError) as error:
        config.model_copy(update={"dataset_kwargs": invalid})
    assert error.value.errors()[0]["loc"] == ("dataset_kwargs",)


@pytest.mark.parametrize("model", [IFEnvironmentConfig, RLGymEnvironmentConfig])
def test_gym_dataset_mirror_accepts_only_the_typed_serialization(model):
    original = model(max_context_tokens=1024)
    options = original.model_dump(mode="json")
    assert model(**options) == original
    assert model.model_validate_json(original.model_dump_json()) == original
    assert original.model_copy(update={"dataset_kwargs": options["dataset_kwargs"]}) == original
    for invalid in (None, {"seed": False}, {"seed": 0.0}):
        value = None if invalid is None else options["dataset_kwargs"] | invalid
        patch = {"dataset_kwargs": value}
        with pytest.raises(ValidationError, match="dataset_kwargs"):
            model(**(options | patch))
        with pytest.raises(ValidationError, match="dataset_kwargs"):
            model.model_validate_json(json.dumps(options | patch))
        with pytest.raises(ValidationError, match="dataset_kwargs"):
            original.model_copy(update=patch)
    updated = original.model_copy(update={"gym": {"seed": 5}})
    assert updated.dataset_kwargs == updated.gym.model_dump(mode="json")
    assert updated.gym.seed == 5 and original.gym.seed == 0


@pytest.mark.parametrize("invalid", [True, 1.0, None])
def test_if_turn_mirror_validates_explicit_values_before_deriving(invalid):
    original = IFEnvironmentConfig(max_context_tokens=1024, max_turns=1)
    patch = {"max_turns": invalid}
    with pytest.raises(ValidationError, match="max_turns"):
        IFEnvironmentConfig(max_context_tokens=1024, **patch)
    with pytest.raises(ValidationError, match="max_turns"):
        IFEnvironmentConfig.model_validate_json(json.dumps(original.model_dump(mode="json") | patch))
    with pytest.raises(ValidationError, match="max_turns"):
        original.model_copy(update=patch)
    multi = original.model_copy(update={"gym": {"source": "builtin_multi"}})
    assert multi.max_turns == 3 and original.max_turns == 1
    assert IFEnvironmentConfig.model_validate_json(multi.model_dump_json()) == multi


def test_word_sorting_requires_distinct_eligible_words_after_trimming():
    config = WordSortingConfig(
        min_words=1, max_words=2, min_word_length=3, max_word_length=4, vocabulary=("sun", "sun", "moon", "a")
    )
    for update in ({"max_words": 3}, {"min_word_length": 4}, {"max_word_length": 3}):
        with pytest.raises(ValidationError, match=r"vocabulary.*max_words"):
            config.model_copy(update=update)
    assert config.max_words == 2


def test_nested_override_keeps_disjointness_and_error_location():
    config = RLGymConfig()
    question = config.search.tasks[0].question
    with pytest.raises(ValidationError, match="few_shot") as error:
        config.model_copy(update={"search": {"few_shot": {"question": f"  {question.upper()} "}}})
    assert error.value.errors()[0]["loc"] == ("search",)
    assert config == RLGymConfig()


def test_compaction_budget_is_rechecked_when_either_limit_changes():
    config = MessageRolloutConfig(max_turns=3, max_context_tokens=5, compaction=CompactionConfig(trigger_tokens=5))
    for update, key in [
        ({"max_turns": 2}, "max_compactions"),
        ({"max_context_tokens": 4}, "trigger_tokens"),
        ({"compaction": {"trigger_tokens": 6}}, "max_context_tokens"),
        ({"message_mask": {}}, "message_mask"),
    ]:
        with pytest.raises(ValidationError, match=key):
            config.model_copy(update=update)
    with pytest.raises(ValidationError, match="frozen"):
        config.max_turns = 2
    assert config.max_turns == 3 and config.compaction.trigger_tokens == 5


def test_disabled_policy_allows_serialized_defaults_but_rejects_inactive_settings():
    default = PolicyCompactionConfig()
    restored = PolicyCompactionConfig.model_validate_json(default.model_dump_json())
    assert restored == default
    for key, value in [("on_invalid_summary", "fail"), ("max_summary_tokens", 16), ("train_summary_tokens", True)]:
        with pytest.raises(ValidationError, match=key):
            restored.model_copy(update={key: value})
        active = default.model_copy(update={"enabled": True, key: value})
        assert getattr(active, key) == value
        with pytest.raises(ValidationError, match=key):
            active.model_copy(update={"enabled": False})


def test_decode_defaults_follow_mode_only_if_prompts_were_omitted():
    sampled = BenchmarkConfig(per_card=8)
    assert sampled.prompts == 64 and "prompts" not in sampled.model_fields_set
    changes = {"per_card": 1, "greedy_target": True}
    assert sampled.model_copy(update=changes).prompts == 16
    with pytest.raises(ValidationError, match="prompts"):
        BenchmarkConfig(per_card=8, prompts=64).model_copy(update=changes)
    assert sampled.prompts == 64


def test_precision_override_checks_both_grades():
    profile = ImageR3PrecisionConfig()
    changed = profile.model_copy(update={"green": {"mae": profile.yellow.mae}})
    assert changed.green.mae == changed.yellow.mae
    with pytest.raises(ValidationError, match=r"green.mae.*yellow.mae"):
        changed.model_copy(update={"yellow": {"mae": 0.0}})
    assert changed.yellow == profile.yellow


def test_precision_profile_can_switch_both_union_branches_on_copy():
    original = ImageR3PrecisionConfig()
    statistical = {
        "green": {"mae": 0.01, "k3_kl": 0.01, "ess_fraction": 0.99, "outside_clip_fraction": 0.001},
        "yellow": {"mae": 0.03, "k3_kl": 0.05, "ess_fraction": 0.95, "outside_clip_fraction": 0.01},
    }
    updated = original.model_copy(update=statistical)
    assert updated == ImageR3PrecisionConfig.model_validate(statistical)
    assert isinstance(updated.green, StatisticalThresholds)
    assert isinstance(updated.yellow, StatisticalThresholds)
    assert updated.model_copy(update=original.model_dump()) == original
    with pytest.raises(ValidationError, match=r"green.ess_fraction.*yellow.ess_fraction"):
        updated.model_copy(update={"green": {"ess_fraction": 0.94}})
    assert updated.green.ess_fraction == 0.99
    assert isinstance(original.green, PrecisionThresholds)

    for profile, replacement in [(original, statistical["green"]), (updated, original.green.model_dump())]:
        with pytest.raises(ValidationError, match=r"same precision profile.*green=.*yellow="):
            profile.model_copy(update={"green": replacement})
