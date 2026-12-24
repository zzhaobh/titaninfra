"""Actor-critic PPO tool-math recipe (actor-critic R3 Task 3).

Pins ``examples/rl/kimi_ppo_critic.py``: ``make_kimi_ppo_critic_config``
reuses the trusted two-turn tool-math :class:`~titaninfra.config.RLConfig`
field by field and swaps exactly the algorithm arm — a
:class:`~titaninfra.config.PPOConfig` with
``advantage_estimator="gae"`` and an explicit immutable
:class:`~titaninfra.config.CriticConfig`. The model-specific name lives
only in this public example; core RL code stays model-neutral. Construction
is pure (no factory call, no filesystem access, no torch). No Monarch, no
vLLM.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from examples.rl.kimi_ppo_critic import make_kimi_ppo_critic_config
from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.config import CriticConfig, PPOConfig, RLConfig


def _make_config() -> RLConfig:
    return make_kimi_ppo_critic_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )


def _base_config() -> RLConfig:
    return make_kimi_tool_math_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )


def test_critic_recipe_swaps_only_the_algorithm_arm():
    config = _make_config()
    base = _base_config()

    assert isinstance(config, RLConfig)
    assert type(config.algorithm) is PPOConfig
    assert config.model == base.model
    assert config.train == base.train
    assert config.renderer == base.renderer
    assert config.environment == base.environment
    assert config.rubric == base.rubric
    assert config.rollout == base.rollout
    assert config.resources == base.resources
    assert config.generator == base.generator
    assert config.weights == base.weights
    assert config.schedule == base.schedule
    assert config.stability == base.stability
    assert config.rollout_test == base.rollout_test
    assert config.evaluation == base.evaluation
    assert config.train.logging.rl == base.train.logging.rl


def test_critic_recipe_algorithm_shape_mirrors_the_base_and_carries_the_critic():
    config = _make_config()
    base = _base_config()

    algorithm = config.algorithm
    assert algorithm.advantage_estimator == "gae"
    assert algorithm.group_size == base.algorithm.group_size == 8
    assert algorithm.num_prompts_per_step == base.algorithm.num_prompts_per_step == 2
    assert algorithm.clip_epsilon == base.algorithm.clip_epsilon
    assert algorithm.kl_coef == base.algorithm.kl_coef == 0.0
    # normalize/epsilon stay on PPOConfig (CriticConfig carries no knobs).
    assert algorithm.normalize_advantage == base.algorithm.normalize_advantage
    assert algorithm.advantage_epsilon == base.algorithm.advantage_epsilon
    assert algorithm.loss_reduction == base.algorithm.loss_reduction
    assert algorithm.num_loss_chunks == base.algorithm.num_loss_chunks
    assert algorithm.expert_replay == base.algorithm.expert_replay
    assert algorithm.expert_replay.enabled is True
    assert config.generator.enable_prefix_caching is True

    critic = algorithm.critic
    assert isinstance(critic, CriticConfig)
    assert 0.0 <= critic.gae_gamma <= 1.0
    assert 0.0 <= critic.gae_lambda <= 1.0
    assert critic.value_coef > 0
    assert critic.value_loss_reduction == "token_mean"
    assert critic.value_head_init == "zeros"
    # The batch shape invariant is untouched: 8 siblings x 2 prompts = 16.
    assert config.train.global_batch_size == 16


def test_critic_recipe_critic_knobs_are_explicit_arguments():
    config = make_kimi_ppo_critic_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
        gae_gamma=0.9,
        gae_lambda=0.8,
        value_coef=1.5,
        value_clip_eps=0.4,
        value_lr_multiplier=0.1,
    )
    critic = config.algorithm.critic
    assert critic.gae_gamma == 0.9
    assert critic.gae_lambda == 0.8
    assert critic.value_coef == 1.5
    assert critic.value_clip_eps == 0.4
    assert critic.lr_multiplier == 0.1


def test_critic_recipe_rejects_invalid_critic_knobs():
    with pytest.raises(ValidationError):
        make_kimi_ppo_critic_config(
            dump_folder="/nonexistent/runs",
            ckpt_subdir="/nonexistent/ckpt",
            gae_gamma=1.5,
        )
    with pytest.raises(ValidationError):
        make_kimi_ppo_critic_config(
            dump_folder="/nonexistent/runs",
            ckpt_subdir="/nonexistent/ckpt",
            value_coef=0.0,
        )


def test_critic_recipe_resolved_config_carries_the_gae_evidence():
    config = _make_config()

    resolved = config.model_dump()
    assert resolved["algorithm"]["name"] == "ppo"
    assert resolved["algorithm"]["advantage_estimator"] == "gae"
    assert resolved["algorithm"]["critic"]["value_head_init"] == "zeros"


def test_critic_recipe_round_trips_through_rlconfig_without_union_ambiguity():
    config = _make_config()

    restored = RLConfig.model_validate(config.model_dump())

    assert type(restored.algorithm) is PPOConfig
    assert restored.algorithm == config.algorithm
    assert restored == config
