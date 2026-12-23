"""CPU-only validation for the opt-in training-stream prompt filter."""

import pytest
from pydantic import ValidationError

from tests.rl.test_public_config import _algorithm, _generator, _make_config, _resources
from titaninfra.rl import (
    ActorEnvironmentConfig,
    EvaluationConfig,
    PromptFilterConfig,
    PromptFilterResourcesConfig,
    RolloutTestConfig,
)


def test_prompt_filter_is_opt_in_without_changing_default_recipe_dump():
    config = _make_config()
    assert config.prompt_filter is None
    assert "prompt_filter" not in config.model_dump(mode="json")
    assert PromptFilterConfig().enabled is False


@pytest.mark.parametrize("invalid", [True, 0, -1, 1.0, "2", None])
def test_filter_window_size_is_a_strict_positive_integer(invalid):
    with pytest.raises(ValidationError, match="streaming_window_batches"):
        PromptFilterConfig(enabled=True, sample_count=8, streaming=True, streaming_window_batches=invalid)


def test_filter_window_requires_streaming_and_preserves_old_config_identity():
    ordinary = dict(enabled=True, sample_count=8, prompts_per_batch=3)
    with pytest.raises(ValidationError, match="requires streaming"):
        PromptFilterConfig(**ordinary, streaming_window_batches=2)
    with pytest.raises(ValidationError, match="disabled prompt_filter"):
        PromptFilterConfig(streaming_window_batches=2)
    for enabled in (False, True):
        settings = PromptFilterConfig(**ordinary, streaming=enabled, streaming_window_batches=1)
        assert "streaming_window_batches" not in settings.model_dump(mode="json")
    settings = PromptFilterConfig(**ordinary, streaming=True, streaming_window_batches=2)
    assert settings.model_dump(mode="json")["streaming_window_batches"] == 2


def test_enabled_filter_accepts_valid_finite_stream_contract():
    prompt_filter = PromptFilterConfig(enabled=True, sample_count=4, seed=7)
    config = _make_config(prompt_filter=prompt_filter)
    assert config.prompt_filter == prompt_filter

    wider = PromptFilterConfig(
        enabled=True,
        sample_count=8,
        samples_per_prompt=4,
        min_pass_rate=0.1,
        max_pass_rate=0.9,
        min_valid_responses=3,
        max_truncation_rate=0.2,
        seed=17,
    )
    assert _make_config(prompt_filter=wider).prompt_filter == wider

    wide_batch = PromptFilterConfig(
        enabled=True,
        sample_count=8,
        prompts_per_batch=4,
        resources=PromptFilterResourcesConfig(
            max_concurrent_rollouts=48,
            max_concurrent_rollout_groups=4,
        ),
        seed=17,
    )
    # Screening gets its own pool even when the training pool is not global.
    config = _make_config(prompt_filter=wide_batch)
    assert not config.resources.global_rollout_pool
    assert config.prompt_filter.resources.max_concurrent_rollout_groups == 4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enabled": True},
        {"enabled": True, "sample_count": 0},
        {"enabled": True, "sample_count": True},
        {"enabled": True, "sample_count": 4, "prompts_per_batch": 5},
        {"enabled": True, "sample_count": 4, "samples_per_prompt": 1},
        {"enabled": True, "sample_count": 4, "min_pass_rate": 0.8, "max_pass_rate": 0.8},
        {"enabled": True, "sample_count": 4, "min_pass_rate": 0.9, "max_pass_rate": 0.8},
        {"enabled": True, "sample_count": 4, "min_pass_rate": True},
        {"enabled": True, "sample_count": 4, "max_pass_rate": float("nan")},
        {"enabled": True, "sample_count": 4, "min_valid_responses": 1},
        {"enabled": True, "sample_count": 4, "max_truncation_rate": 1.1},
        {"enabled": True, "sample_count": 4, "seed": -1},
        {"enabled": True, "sample_count": 4, "seed": 2**31},
        {"enabled": False, "sample_count": 4},
        {"enabled": False, "seed": 42},
        {"enabled": False, "resources": PromptFilterResourcesConfig(max_num_seqs=8)},
    ],
)
def test_prompt_filter_rejects_invalid_or_disabled_non_default_options(kwargs):
    with pytest.raises(ValidationError):
        PromptFilterConfig(**kwargs)


def test_prompt_filter_checks_effective_response_count_and_round_seed_bound():
    with pytest.raises(ValidationError, match="min_valid_responses"):
        _make_config(
            prompt_filter=PromptFilterConfig(
                enabled=True, sample_count=4, samples_per_prompt=2, min_valid_responses=3, seed=7
            )
        )
    with pytest.raises(ValidationError, match="multiple"):
        _make_config(prompt_filter=PromptFilterConfig(enabled=True, sample_count=4, samples_per_prompt=3, seed=7))
    with pytest.raises(ValidationError, match="signed 32-bit"):
        _make_config(
            prompt_filter=PromptFilterConfig(enabled=True, sample_count=4, samples_per_prompt=4, seed=2**31 - 1)
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"algorithm": _algorithm(num_prompts_per_step=3)},
        {"rollout_test": RolloutTestConfig()},
    ],
)
def test_prompt_filter_rejects_incompatible_or_misaligned_root_config(overrides):
    with pytest.raises(ValidationError):
        _make_config(
            prompt_filter=PromptFilterConfig(enabled=True, sample_count=4, seed=7),
            **overrides,
        )


def test_prompt_filter_candidate_prefix_covers_all_training_prompt_slots():
    with pytest.raises(ValidationError, match="cover all training prompt slots"):
        _make_config(prompt_filter=PromptFilterConfig(enabled=True, sample_count=2, seed=7))


def test_prompt_filter_requires_auditable_request_seeds_and_disjoint_evaluation_seed():
    enabled = PromptFilterConfig(enabled=True, sample_count=4, samples_per_prompt=4, seed=100)
    with pytest.raises(ValidationError, match="generator.seed"):
        _make_config(prompt_filter=enabled, generator=_generator(seed=None))

    evaluation = EvaluationConfig(
        dataset="titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config",
        seed=101,
        sample_count=4,
    )
    with pytest.raises(ValidationError, match="overlaps prompt_filter"):
        _make_config(prompt_filter=enabled, evaluation=evaluation)

    clear_evaluation = EvaluationConfig(
        dataset="titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config",
        seed=102,
        sample_count=4,
    )
    assert _make_config(prompt_filter=enabled, evaluation=clear_evaluation).prompt_filter == enabled


def test_prompt_filter_rejects_actor_message_subclass():
    actor = ActorEnvironmentConfig(
        factory="tests.rl.fake_env:factory",
        workers=1,
        max_turns=1,
        max_context_tokens=1024,
        dataset="titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config",
    )
    with pytest.raises(ValidationError, match="function or message environments only"):
        _make_config(prompt_filter=PromptFilterConfig(enabled=True, sample_count=4, seed=7), environment=actor)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gpu_memory_utilization": 0.0},
        {"gpu_memory_utilization": 1.0},
        {"gpu_memory_utilization": True},
        {"max_num_seqs": True},
        {"max_num_seqs": 0},
        {"max_num_batched_tokens": 15},
        {"max_num_batched_tokens": 4096.0},
        {"max_concurrent_rollouts": 0},
        {"max_concurrent_rollout_groups": False},
    ],
)
def test_prompt_filter_resources_are_strict_and_bounded(kwargs):
    with pytest.raises(ValidationError):
        PromptFilterResourcesConfig(**kwargs)


def test_prompt_filter_resources_bind_to_authorized_gpu_union_and_port_range():
    with pytest.raises(ValidationError, match="authorized screening GPU count"):
        _make_config(
            prompt_filter=PromptFilterConfig(
                enabled=True,
                sample_count=4,
                resources=PromptFilterResourcesConfig(max_concurrent_rollouts=49),
                seed=7,
            )
        )
    with pytest.raises(ValidationError, match="exceed screening batch width"):
        _make_config(
            prompt_filter=PromptFilterConfig(
                enabled=True,
                sample_count=4,
                prompts_per_batch=2,
                resources=PromptFilterResourcesConfig(max_concurrent_rollout_groups=3),
                seed=7,
            )
        )
    with pytest.raises(ValidationError, match="contiguous screening range"):
        _make_config(
            prompt_filter=PromptFilterConfig(enabled=True, sample_count=4, seed=7),
            generator=_generator(base_url="http://127.0.0.1:65534"),
        )


def test_colocated_prompt_filter_capacity_uses_max_of_authorized_gpu_roles():
    config = _make_config(
        resources=_resources(trainer_gpus=2, generator_gpus=2, colocate_generators=True),
        prompt_filter=PromptFilterConfig(
            enabled=True,
            sample_count=4,
            resources=PromptFilterResourcesConfig(max_concurrent_rollouts=32),
            seed=7,
        ),
    )
    assert config.resources.allocated_gpu_count == 2
    assert config.prompt_filter.resources.max_concurrent_rollouts == 32
    assert config.prompt_filter.resources.resolve_max_concurrent_rollouts(config.resources.allocated_gpu_count) == 32
    assert config.prompt_filter.resources.resolve_max_concurrent_rollout_groups(2) == 2
    with pytest.raises(ValidationError, match="authorized screening GPU count"):
        _make_config(
            resources=_resources(trainer_gpus=2, generator_gpus=2, colocate_generators=True),
            prompt_filter=PromptFilterConfig(
                enabled=True,
                sample_count=4,
                resources=PromptFilterResourcesConfig(max_concurrent_rollouts=33),
                seed=7,
            ),
        )


def test_prompt_filter_rejects_short_authorized_device_list_before_startup():
    with pytest.raises(ValidationError, match="at least the authorized screening GPU count"):
        _make_config(
            resources=_resources(device_ids=("0", "1")),
            prompt_filter=PromptFilterConfig(enabled=True, sample_count=4, seed=7),
        )


def test_prompt_filter_uses_first_authorized_devices_when_more_are_configured():
    config = _make_config(
        resources=_resources(device_ids=("0", "1", "2", "3")),
        prompt_filter=PromptFilterConfig(enabled=True, sample_count=4, seed=7),
    )
    assert config.resources.device_ids == ("0", "1", "2", "3")
    from titaninfra.rl.prompt_filter_state import screening_config

    assert screening_config(config).resources.device_ids == ("0", "1", "2")


def test_prompt_filter_resolves_width_from_its_own_pool_with_short_final_batch():
    options = PromptFilterConfig(enabled=True, sample_count=5, prompts_per_batch=3)
    config = _make_config(prompt_filter=options)
    assert (
        options.resolve_prompts_per_batch(
            authorized_gpu_count=config.resources.allocated_gpu_count, group_size=config.algorithm.group_size
        )
        == 3
    )
    assert (
        options.model_copy(update={"prompts_per_batch": None}).resolve_prompts_per_batch(
            authorized_gpu_count=8, group_size=4
        )
        == 5
    )
    large = PromptFilterConfig(enabled=True, sample_count=1001)
    assert large.resolve_prompts_per_batch(authorized_gpu_count=8, group_size=4) == 128
    capped = large.model_copy(update={"resources": PromptFilterResourcesConfig(max_concurrent_rollouts=17)})
    assert capped.resolve_prompts_per_batch(authorized_gpu_count=8, group_size=4) == 20
