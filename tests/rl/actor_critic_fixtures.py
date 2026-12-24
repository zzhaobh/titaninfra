"""Shared test configurations for the synchronous actor-critic recipe."""

from __future__ import annotations

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.config import (
    CriticConfig,
    DisjointGPUConfig,
    FunctionEnvConfig,
    FunctionRubricConfig,
    PPOConfig,
    RLConfig,
    RLGeneratorConfig,
    RolloutConfig,
    StabilityConfig,
    SyncConfig,
    VLLMWeightConfig,
)

_GROUP_SIZE = 2
_NUM_PROMPTS = 2
_GAMMA = 0.5
_LAM = 0.5

_DATASET_PATH = "titaninfra.config:ArithmeticDatasetConfig"
_ROLLOUT_FN_PATH = "examples.rl.math_env:rollout"
_REWARD_FN_PATH = "examples.rl.math_env:reward"


def _critic(**overrides) -> CriticConfig:
    kwargs = dict(gae_gamma=_GAMMA, gae_lambda=_LAM, value_coef=0.5)
    kwargs.update(overrides)
    return CriticConfig(**kwargs)


def _gae_algorithm(**overrides) -> PPOConfig:
    kwargs = dict(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=False,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
        advantage_estimator="gae",
        critic=_critic(),
    )
    kwargs.update(overrides)
    return PPOConfig(**kwargs)


def _ppo_algorithm(**overrides) -> PPOConfig:
    kwargs = dict(
        group_size=_GROUP_SIZE,
        num_prompts_per_step=_NUM_PROMPTS,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    kwargs.update(overrides)
    return PPOConfig(**kwargs)


def _model(**overrides):
    kwargs = {"name": "kimi_k2_7/Kimi-VL-A3B"}
    kwargs.update(overrides)
    return make_test_model_config(**kwargs)


def _train(**overrides):
    kwargs = dict(
        steps=2,
        global_batch_size=_GROUP_SIZE * _NUM_PROMPTS,
        seq_len=2048,
        freeze_params=("vision_tower", "projector"),
        ckpt_interval=1,
    )
    kwargs.update(overrides)
    return make_test_train_config(**kwargs)


def _config(**overrides) -> RLConfig:
    kwargs = dict(
        model=_model(),
        train=_train(),
        algorithm=_gae_algorithm(),
        environment=FunctionEnvConfig(
            dataset=_DATASET_PATH,
            rollout_fn=_ROLLOUT_FN_PATH,
            max_turns=1,
            timeout_seconds=30,
        ),
        rubric=FunctionRubricConfig(fn=_REWARD_FN_PATH),
        rollout=RolloutConfig(
            temperature=1,
            top_p=1,
            top_k=0,
            max_prompt_tokens=1024,
            max_response_tokens=256,
            logprobs_mode="processed_logprobs",
            seed=42,
        ),
        resources=DisjointGPUConfig(
            trainer_gpus=2,
            generator_gpus=1,
            rollout_workers=1,
            max_concurrent_rollouts=8,
        ),
        generator=RLGeneratorConfig(
            base_url="http://127.0.0.1:18090",
            stop_token_ids=(163586,),
            policy_version=0,
            expected_weight_version="default",
            seed=42,
        ),
        weights=VLLMWeightConfig(backend="nccl", transfer_dtype="bfloat16"),
        schedule=SyncConfig(),
        stability=StabilityConfig(mode="strict_native", max_abs_logprob_diff=0.1, max_k3_kl=0.01),
    )
    kwargs.update(overrides)
    return RLConfig(**kwargs)
