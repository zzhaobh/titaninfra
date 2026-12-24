"""Sampling must survive config round trips and reach scoring and generation."""

import pytest
from pydantic import ValidationError

from examples.rl.inkling2_mini_grpo import build_config, build_mtp_config, parse_effort
from tests.rl.public_config_fixtures import _make_config
from titaninfra.config import Inkling2MTPConfig, RLConfig, RolloutConfig


def test_refill_uses_the_same_unfiltered_stream_and_keeps_training_capacity():
    control = build_config(saturated=True)
    candidate = build_config(saturated=True, max_candidate_groups=48)
    assert candidate.environment.dataset.endswith(":openmath_pool")
    assert candidate.algorithm.num_prompts_per_step == 32
    assert candidate.train.global_batch_size == 128
    saved = candidate.model_dump()
    assert saved["algorithm"].pop("max_candidate_groups") == 48
    assert saved == control.model_dump()
    with pytest.raises(ValueError, match="unfiltered"):
        build_config(max_candidate_groups=6)
    with pytest.raises(ValidationError, match="max_candidate_groups"):
        build_config(saturated=True, max_candidate_groups=65)


@pytest.mark.parametrize(
    "effort,level",
    [
        (0, 0.0),
        (0.3, 0.3),
        (0.99, 0.99),
        ("none", 0.0),
        ("minimal", 0.1),
        ("low", 0.2),
        ("medium", 0.7),
        ("high", 0.9),
        ("xhigh", 0.99),
        ("max", 0.99),
    ],
)
def test_typed_effort_and_sampling_round_trip(effort, level):
    assert parse_effort(str(effort)) == effort
    config = build_config(saturated=True, context_tokens=12288, reasoning_effort=effort, temperature=0.65)
    saved = config.model_dump()
    assert saved["rollout"]["effort"] == effort
    assert "reasoning_effort" not in saved["renderer"]
    for cfg in (config, RLConfig.model_validate_json(config.model_dump_json())):
        assert cfg.renderer.reasoning_effort == level
        assert cfg.train.seq_len == cfg.generator.max_model_len == 12288
        assert cfg.rollout.max_prompt_tokens == 1024
        assert cfg.rollout.max_response_tokens == cfg.generator.max_tokens == 11264
        assert cfg.rollout.temperature == cfg.generator.temperature == 0.65
        assert "effort" not in cfg.rollout.sampling_params()


@pytest.mark.parametrize("draft", [False, True])
def test_fresh_recipe_binds_numeric_zero_in_rollout_and_renderer(tmp_path, draft):
    if draft:
        cfg = build_mtp_config(mtp=Inkling2MTPConfig(raw_model_path=str(tmp_path)))
    else:
        cfg = build_config()
    assert cfg.rollout.effort == cfg.renderer.reasoning_effort == 0.0
    assert cfg.model_dump()["rollout"]["effort"] == 0.0
    assert RLConfig.model_validate_json(cfg.model_dump_json()).renderer.reasoning_effort == 0.0


def test_mtp_keeps_the_same_target_controls(tmp_path):
    cfg = build_mtp_config(
        mtp=Inkling2MTPConfig(raw_model_path=str(tmp_path)),
        context_tokens=12288,
        reasoning_effort="low",
        temperature=0.6,
    )
    assert cfg.renderer.reasoning_effort == 0.2
    assert cfg.generator.max_tokens == 11264
    assert cfg.generator.temperature == 0.6


def test_legacy_defaults_and_rollout_alias():
    data = build_config(context_tokens=8192, max_response_tokens=4096, legacy_reasoning_effort=True).model_dump()
    assert "effort" not in data["rollout"]
    assert data["renderer"]["reasoning_effort"] == 0.1
    assert data["generator"]["max_tokens"] == 4096
    data["rollout"]["reasoning_effort"] = "minimal"
    canonical = RLConfig.model_validate(data).model_dump()
    assert canonical["rollout"]["effort"] == "minimal"
    assert "reasoning_effort" not in canonical["rollout"]
    data["rollout"]["effort"] = "minimal"
    with pytest.raises(ValidationError):
        RLConfig.model_validate(data)


def test_no_silent_effort_fallback_or_override():
    data = _make_config().model_dump()
    data["rollout"]["effort"] = 0.2
    with pytest.raises(ValidationError, match="rollout.effort is unsupported"):
        RLConfig.model_validate(data)
    data = build_config(legacy_reasoning_effort=True).model_dump()
    data["rollout"]["effort"] = "medium"
    with pytest.raises(ValidationError, match="renderer.reasoning_effort"):
        RLConfig.model_validate(data)


@pytest.mark.parametrize(
    "key,values",
    [
        ("effort", [True, False, float("nan"), float("inf"), -0.01, 1, "0.3", "", "off", "Medium", [], {}]),
        ("temperature", [True, False, float("nan"), float("inf"), -1, 0, 0.009999, 2.001, "0.5"]),
        ("max_response_tokens", [0, -1, 1.5, True, "4096"]),
        ("max_prompt_tokens", [0, -1, 1.5, True, "1024"]),
    ],
)
def test_strict_rollout_fields(key, values):
    data = build_config().rollout.model_dump()
    for value in values:
        with pytest.raises(ValidationError, match=key):
            RolloutConfig.model_validate({**data, key: value})


@pytest.mark.parametrize("temperature", [0.01, 2])
def test_vllm_sampling_temperature_endpoints(temperature):
    cfg = build_config(temperature=temperature)
    assert cfg.generator.temperature == cfg.rollout.temperature == temperature


@pytest.mark.parametrize("budget", [True, 0, 1024, 12288.0, "12288"])
def test_total_window_reserves_space_for_generation(budget):
    with pytest.raises(ValueError, match="context_tokens"):
        build_config(context_tokens=budget)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("generator", "temperature", 0.9),
        ("generator", "max_tokens", 4096),
        ("generator", "max_model_len", 8192),
        ("train", "seq_len", 8192),
    ],
)
def test_training_and_serving_cannot_drift(section, field, value):
    data = build_config(context_tokens=12288, temperature=0.6).model_dump()
    data[section][field] = value
    with pytest.raises(ValidationError, match=field):
        RLConfig.model_validate(data)


@pytest.mark.parametrize("initial", [None, "medium", 0.3])
def test_copy_recomputes_the_derived_renderer_and_generator(initial):
    cfg = build_config(reasoning_effort=initial)
    changed = cfg.rollout.model_copy(update={"effort": "low", "temperature": 0.65, "max_response_tokens": 3072})
    copied = cfg.model_copy(update={"rollout": changed})
    assert copied.renderer.reasoning_effort == 0.2
    assert copied.rollout.temperature == copied.generator.temperature == 0.65
    assert copied.rollout.max_response_tokens == copied.generator.max_tokens == 3072
    assert RLConfig.model_validate_json(copied.model_dump_json()) == copied
    assert cfg.generator.temperature == 0.5 and cfg.generator.max_tokens == 16384
    assert cfg.renderer.reasoning_effort != 0.2
    unchanged = cfg.model_copy(update={"rollout": cfg.rollout.model_copy(update={"temperature": 0.8})})
    assert unchanged.renderer.reasoning_effort == cfg.renderer.reasoning_effort


def test_copy_revalidates_nested_edits_and_explicit_conflicts():
    cfg = build_config(reasoning_effort="low")
    for invalid in ({"effort": "bad"}, {"temperature": True}, {"max_response_tokens": 32768}):
        with pytest.raises(ValidationError):
            cfg.model_copy(update={"rollout": cfg.rollout.model_copy(update=invalid)})
    with pytest.raises(ValidationError, match="temperature"):
        cfg.model_copy(update={"generator": cfg.generator.model_copy(update={"temperature": 0.6})})
    with pytest.raises(ValidationError, match="renderer.reasoning_effort"):
        cfg.model_copy(update={"renderer": cfg.renderer.model_copy(update={"reasoning_effort": 0.1})})
    with pytest.raises(ValidationError, match="unsupported"):
        _make_config().model_copy(update={"rollout": cfg.rollout})
