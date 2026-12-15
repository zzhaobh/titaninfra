import pydantic
import pytest

from examples.rl.kimi_math import make_kimi_math_config
from examples.rl.kimi_math16 import make_kimi_math16_config, make_kimi_math16_convergence_config
from examples.rl.kimi_openmath16 import make_kimi_openmath16_config
from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.rl.algorithms.grpo import GRPOConfig
from titaninfra.rl.config import EvaluationConfig, RLConfig


@pytest.mark.parametrize(
    "factory",
    [make_kimi_math16_config, make_kimi_math16_convergence_config, make_kimi_openmath16_config, make_kimi_tool_math_config],
)
def test_kimi_moe_replay_default_and_opt_out(factory, tmp_path):
    kwargs = dict(dump_folder=str(tmp_path), ckpt_subdir="checkpoints")
    config = factory(**kwargs)
    assert config.algorithm.expert_replay.enabled is True
    assert config.generator.enable_prefix_caching is True
    assert factory(**kwargs, expert_replay=False).algorithm.expert_replay.enabled is False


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


@pytest.mark.parametrize("seed", [True, False, -1, 1.0, "1"])
def test_evaluation_seed_is_strict(seed):
    with pytest.raises(pydantic.ValidationError, match="seed"):
        EvaluationConfig(dataset="examples.rl.kimi_math:dataset", seed=seed)


def test_evaluation_seed_is_optional_and_accepts_zero():
    dataset = "examples.rl.kimi_math:dataset"
    assert EvaluationConfig(dataset=dataset).seed is None
    assert EvaluationConfig(dataset=dataset, seed=0).seed == 0


def test_seeded_evaluation_requires_generator_seed():
    fields = dict(make_kimi_math_config(dump_folder="out", ckpt_subdir="checkpoints"))
    fields["generator"] = dict(fields["generator"], seed=None)
    fields["evaluation"] = EvaluationConfig(dataset="examples.rl.kimi_math:dataset", seed=7)
    with pytest.raises(ValueError, match="evaluation.seed requires generator.seed"):
        RLConfig(**fields)
