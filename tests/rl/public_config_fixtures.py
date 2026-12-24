"""Independent RL recipe builders for CPU configuration and validation tests."""

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import (
    CriticConfig,
    DisjointGPUConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    GRPOConfig,
    MessageEnvironmentConfig,
    PPOConfig,
    RLConfig,
    RLGeneratorConfig,
    RolloutConfig,
    StabilityConfig,
    SyncConfig,
    VLLMWeightConfig,
)

# Trusted recipe paths are validated without importing the training runtime.
_DATASET_PATH = "titaninfra.config:ArithmeticDatasetConfig"
_ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
_REWARD_FN_PATH = "examples.rl.math_env:reward"
_MESSAGE_FACTORY_PATH = "examples.rl.message_math_env:make_environment"


def _model():
    return make_test_model_config(name="kimi_k2_7/Kimi-VL-A3B")


def _train(**overrides):
    kwargs = dict(steps=2, global_batch_size=4, seq_len=2048, ckpt_interval=1)
    kwargs.update(overrides)
    return make_test_train_config(**kwargs)


def _algorithm(**overrides):
    kwargs = dict(
        group_size=2,
        num_prompts_per_step=2,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    kwargs.update(overrides)
    return GRPOConfig(**kwargs)


def _environment(**overrides):
    kwargs = dict(
        dataset=_DATASET_PATH,
        rollout_fn=_ROLLOUT_FN_PATH,
        max_turns=1,
        timeout_seconds=30,
    )
    kwargs.update(overrides)
    return FunctionEnvConfig(**kwargs)


def _rollout(**overrides):
    kwargs = dict(
        temperature=1,
        top_p=1,
        top_k=0,
        max_prompt_tokens=1024,
        max_response_tokens=256,
        logprobs_mode="processed_logprobs",
        seed=42,
    )
    kwargs.update(overrides)
    return RolloutConfig(**kwargs)


def _resources(**overrides):
    kwargs = dict(
        trainer_gpus=2,
        generator_gpus=1,
        rollout_workers=1,
        max_concurrent_rollouts=8,
    )
    kwargs.update(overrides)
    return DisjointGPUConfig(**kwargs)


def _generator(**overrides):
    kwargs = dict(
        base_url="http://127.0.0.1:18090",
        stop_token_ids=(163586,),
        policy_version=0,
        expected_weight_version="default",
        seed=42,
    )
    kwargs.update(overrides)
    return RLGeneratorConfig(**kwargs)


def _make_config(**overrides):
    kwargs = dict(
        model=_model(),
        train=_train(),
        algorithm=_algorithm(),
        environment=_environment(),
        rubric=FunctionRubricConfig(fn=_REWARD_FN_PATH),
        rollout=_rollout(),
        resources=_resources(),
        generator=_generator(),
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        schedule=SyncConfig(),
        stability=StabilityConfig(
            mode="strict_native",
            max_abs_logprob_diff=0.1,
            max_k3_kl=0.01,
        ),
    )
    kwargs.update(overrides)
    return RLConfig(**kwargs)


def _message_environment(**overrides):
    kwargs = dict(
        dataset=_DATASET_PATH,
        factory=_MESSAGE_FACTORY_PATH,
        max_context_tokens=1536,
        timeout_seconds=30,
    )
    kwargs.update(overrides)
    return MessageEnvironmentConfig(**kwargs)


def _ppo_algorithm(**overrides):
    kwargs = dict(
        group_size=2,
        num_prompts_per_step=2,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    kwargs.update(overrides)
    return PPOConfig(**kwargs)


def _critic(**overrides):
    kwargs = dict(gae_gamma=0.99, gae_lambda=0.95, value_coef=0.5)
    kwargs.update(overrides)
    return CriticConfig(**kwargs)


def _gae_ppo_algorithm(**overrides):
    kwargs = dict(advantage_estimator="gae", critic=_critic())
    kwargs.update(overrides)
    return _ppo_algorithm(**kwargs)


def _dense(**updates):
    return make_test_model_config(name="qwen3/8B", attn_mask_type="block_causal", **updates)


def _rl(*, trainers=4, **updates):
    return _make_config(model=_dense(), resources=_resources(trainer_gpus=trainers), **updates)
