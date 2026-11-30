import pydantic
import pytest

from titaninfra.rl.algorithms.grpo import GRPOConfig


def _config(**overrides):
    kwargs = dict(
        group_size=8,
        num_prompts_per_step=16,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
    )
    kwargs.update(overrides)
    return GRPOConfig(**kwargs)


def test_grpo_config_defaults():
    config = GRPOConfig(
        group_size=8,
        num_prompts_per_step=16,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
    )
    assert config.loss_reduction == "sequence_mean"


def test_grpo_config_rejects_extra_fields():
    with pytest.raises(pydantic.ValidationError):
        _config(unknown=True)


def test_grpo_config_is_frozen():
    config = _config()
    with pytest.raises(pydantic.ValidationError):
        config.group_size = 4


def test_grpo_config_requires_group_size_at_least_two():
    with pytest.raises(pydantic.ValidationError):
        _config(group_size=1)


def test_grpo_config_requires_positive_prompts_per_step():
    with pytest.raises(pydantic.ValidationError):
        _config(num_prompts_per_step=0)


def test_grpo_config_requires_positive_clip_epsilon():
    with pytest.raises(pydantic.ValidationError):
        _config(clip_epsilon=0.0)
    with pytest.raises(pydantic.ValidationError):
        _config(clip_epsilon=-0.1)


def test_grpo_config_requires_nonnegative_kl_coef():
    with pytest.raises(pydantic.ValidationError):
        _config(kl_coef=-0.01)


def test_grpo_config_requires_positive_advantage_epsilon():
    with pytest.raises(pydantic.ValidationError):
        _config(advantage_epsilon=0.0)
    with pytest.raises(pydantic.ValidationError):
        _config(advantage_epsilon=-1e-6)


def test_grpo_config_rejects_unknown_loss_reduction():
    with pytest.raises(pydantic.ValidationError):
        _config(loss_reduction="batch_mean")


def test_grpo_config_allows_zero_loss_kl():
    config = _config(kl_coef=0.0)
    assert config.kl_coef == 0.0
