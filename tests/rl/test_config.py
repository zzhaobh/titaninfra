import pydantic
import pytest

from examples.rl.kimi_math import make_kimi_math_config
from titaninfra.rl.algorithms.grpo import GRPOConfig
from titaninfra.rl.config import RLConfig


def test_rl_config_rejects_structured_outputs():
    recipe = make_kimi_math_config(
        dump_folder="./test_outputs/rl_kimi_math", ckpt_subdir="checkpoints"
    )
    assert recipe.generator.structured_outputs is None
    fields = dict(recipe)
    fields["generator"] = dict(recipe.generator, structured_outputs={"choice": ["a", "b"]})
    with pytest.raises(
        pydantic.ValidationError,
        match=r"generator\.structured_outputs is evaluation/client-only until trainer "
        r"grammar-mask replay and support receipts are implemented; it cannot be used for RL training",
    ) as exc:
        RLConfig(**fields)
    assert exc.value.errors()[0]["loc"] == ()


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


def test_sparse_weight_backend():
    from titaninfra.rl.config import VLLMWeightConfig

    assert VLLMWeightConfig().backend == "nccl"
    assert VLLMWeightConfig(backend="sparse_nccl").sparse_cpu_offload is True
    for invalid in ({"transfer_dtype": "float32"}, {"sparse_cpu_offload": 1}):
        with pytest.raises(pydantic.ValidationError):
            VLLMWeightConfig(backend="sparse_nccl", **invalid)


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
