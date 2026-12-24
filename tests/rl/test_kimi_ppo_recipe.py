"""Critic-free PPO tool-math recipe (PPO Task 2).

Pins ``examples/rl/kimi_ppo.py``: ``make_kimi_ppo_config`` reuses the trusted
two-turn tool-math :class:`~titaninfra.config.RLConfig` field by field and
swaps exactly the algorithm arm — a :class:`~titaninfra.config.PPOConfig`
whose numerics and batch shape mirror the GRPO base one to one. The arm is
critic-free: one ``batch_mean`` baseline over the whole pre-DP train batch,
with no value model, GAE, value loss or KL reference policy. No Monarch, no
vLLM, no torch.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from examples.rl.kimi_ppo import make_kimi_ppo_config
from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.config import PPOConfig, RLConfig


def _make_config() -> RLConfig:
    return make_kimi_ppo_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )


def _base_config() -> RLConfig:
    return make_kimi_tool_math_config(
        dump_folder="/nonexistent/runs",
        ckpt_subdir="/nonexistent/ckpt",
    )


def test_ppo_recipe_swaps_only_the_algorithm_arm():
    config = _make_config()
    base = _base_config()

    assert isinstance(config, RLConfig)
    assert type(config.algorithm) is PPOConfig
    # Every other block is the trusted tool-math recipe, field by field.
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


def test_ppo_recipe_algorithm_numerics_and_shape_match_the_base():
    config = _make_config()
    base = _base_config()

    assert config.algorithm.group_size == base.algorithm.group_size == 8
    assert config.algorithm.num_prompts_per_step == base.algorithm.num_prompts_per_step == 2
    assert config.algorithm.clip_epsilon == base.algorithm.clip_epsilon
    assert config.algorithm.kl_coef == base.algorithm.kl_coef
    assert config.algorithm.normalize_advantage == base.algorithm.normalize_advantage
    assert config.algorithm.advantage_epsilon == base.algorithm.advantage_epsilon
    assert config.algorithm.loss_reduction == base.algorithm.loss_reduction
    assert config.algorithm.num_loss_chunks == base.algorithm.num_loss_chunks
    assert config.algorithm.expert_replay == base.algorithm.expert_replay
    # The batch shape invariant is untouched: 8 siblings x 2 prompts = 16.
    assert config.train.global_batch_size == 16


def test_ppo_recipe_is_critic_free_batch_mean():
    config = _make_config()

    assert config.algorithm.name == "ppo"
    assert config.algorithm.advantage_estimator == "batch_mean"
    # No GAE/value-loss knob exists on the arm (extra="forbid" keeps it that
    # way); kl_coef stays pinned to 0 by the root recipe validator. The typed
    # critic field exists on the schema but is None on the default arm —
    # critic-free by value, enforced by the pairing validator.
    dumped = config.algorithm.model_dump()
    for absent in ("gae", "gamma", "lam", "value_coef", "value_model"):
        assert absent not in dumped
    assert dumped["critic"] is None
    assert config.algorithm.kl_coef == 0.0
    with pytest.raises(ValidationError):
        PPOConfig(
            group_size=8,
            num_prompts_per_step=2,
            clip_epsilon=0.2,
            kl_coef=0.0,
            normalize_advantage=True,
            advantage_epsilon=1e-6,
            advantage_estimator="gae",
        )


def test_ppo_recipe_resolved_config_carries_the_ppo_evidence():
    config = _make_config()

    resolved = config.model_dump()
    assert resolved["algorithm"]["name"] == "ppo"
    assert resolved["algorithm"]["advantage_estimator"] == "batch_mean"


def test_ppo_recipe_round_trips_through_rlconfig_without_union_ambiguity():
    config = _make_config()

    restored = RLConfig.model_validate(config.model_dump())

    assert type(restored.algorithm) is PPOConfig
    assert restored.algorithm == config.algorithm
    assert restored == config