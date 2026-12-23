import pytest

from examples.rl.inkling2_mini_grpo import build_config
from titaninfra.rl.config import PromptFilterConfig
from titaninfra.rl.prompt_filter_state import screening_config


@pytest.mark.parametrize(
    ("settings", "window", "prompt", "response"),
    [
        ({}, 32768, 1024, 16384),
        ({"context_tokens": 32768}, 32768, 1024, 16384),
        ({"context_tokens": 12288}, 12288, 1024, 11264),
        ({"context_tokens": 8192, "max_response_tokens": 4096}, 8192, 1024, 4096),
        ({"max_prompt_tokens": 16384}, 32768, 16384, 16384),
        ({"max_prompt_tokens": 20000}, 32768, 20000, 12768),
        ({"max_response_tokens": 20000}, 32768, 1024, 20000),
    ],
)
def test_mini_length_budget(settings, window, prompt, response):
    config = build_config(**settings)
    assert config.train.seq_len == config.generator.max_model_len == window
    assert config.rollout.max_prompt_tokens == prompt
    assert config.rollout.max_response_tokens == config.generator.max_tokens == response


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"context_tokens": True}, "context_tokens"),
        ({"context_tokens": 1024}, "context_tokens"),
        ({"max_prompt_tokens": False}, "max_prompt_tokens"),
        ({"max_prompt_tokens": 0}, "max_prompt_tokens"),
        ({"max_response_tokens": 0}, "max_response_tokens"),
        ({"max_response_tokens": 31745}, "max_response_tokens"),
        ({"context_tokens": 12288, "max_response_tokens": 11265}, "max_response_tokens"),
    ],
)
def test_mini_rejects_conflicting_length_budgets(settings, error):
    with pytest.raises(ValueError, match=error):
        build_config(**settings)


@pytest.mark.parametrize(
    ("settings", "context", "response"),
    [({}, 32768, 16384), ({"context_tokens": 8192, "max_response_tokens": 4096}, 8192, 4096)],
)
def test_native_screening_inherits_recipe_length_budget(settings, context, response):
    config = build_config(**settings).model_copy(
        update={"prompt_filter": PromptFilterConfig(enabled=True, sample_count=8)}
    )
    screening = screening_config(config)
    assert screening.generator.max_model_len == context
    assert screening.generator.max_tokens == screening.rollout.max_response_tokens == response
    assert screening.rollout.max_prompt_tokens == 1024
