"""Tests for the critic-free PPO advantage contract (PPO Task 1).

Pins the ``batch_mean`` estimator: one global population mean/std over the
whole pre-DP train batch, flattened in group input order — not GRPO's
per-group baseline and not RLOO's leave-one-out baseline. There is no value
model, GAE, value loss or KL term. Covers the hand-computed cases from the
task brief plus the agreed edges: global std normalization with the
``advantage_epsilon`` floor, group-local zero variance staying trainable,
global zero variance mapping every group to ``None`` (the existing
empty-step exclusion), ``group_size=1``, loud non-finite/empty/type
rejection, the ``advantages_for_groups`` dispatch (GRPO semantics unchanged)
and the optional validated ``RolloutGroup.advantages`` attachment.
"""

import math
from dataclasses import replace

import pytest
from pydantic import ValidationError

from titaninfra.config import GRPOConfig, PPOConfig
from titaninfra.rl.algorithms import advantages_for_groups
from titaninfra.rl.algorithms.grpo import group_advantages
from titaninfra.rl.algorithms.ppo import batch_advantages
from titaninfra.rl.types import (
    Completion,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RubricOutput,
    Turn,
)


def _ppo_config(**overrides):
    kwargs = dict(
        group_size=2,
        num_prompts_per_step=1,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    kwargs.update(overrides)
    return PPOConfig(**kwargs)


def _gae_ppo_config(**overrides):
    from titaninfra.config import CriticConfig

    kwargs = dict(
        advantage_estimator="gae",
        critic=CriticConfig(gae_gamma=0.99, gae_lambda=0.95, value_coef=0.5),
    )
    kwargs.update(overrides)
    return _ppo_config(**kwargs)


def _grpo_config(**overrides):
    kwargs = dict(
        group_size=2,
        num_prompts_per_step=1,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
        loss_reduction="token_mean",
    )
    kwargs.update(overrides)
    return GRPOConfig(**kwargs)


def _rollout(name, reward):
    completion = Completion(
        token_ids=(11, 12),
        behavior_logprobs=(-0.1, -0.2),
        finish_reason="stop",
        policy_version=0,
        request_id=f"req-{name}",
        message={"role": "assistant", "content": name},
    )
    return Rollout(
        sample_id=f"sample-{name}",
        policy_version=0,
        status=RolloutStatus.COMPLETED,
        turns=(Turn(completion),),
        reward=None if reward is None else RubricOutput(reward=reward),
    )


def _group(group_id, rewards):
    return RolloutGroup(
        group_id=group_id,
        sample_id=f"sample-{group_id}",
        rollouts=tuple(
            _rollout(f"{group_id}-{index}", reward)
            for index, reward in enumerate(rewards)
        ),
    )


def _group_with_forged_reward(group_id, reward_value):
    """A group whose rollout carries a reward RubricOutput would reject.

    ``RubricOutput`` validates finiteness at construction, so the loud
    non-finite path in ``batch_advantages`` is defense in depth; the forged
    record proves the check exists instead of trusting the upstream type.
    """
    forged = object.__new__(RubricOutput)
    object.__setattr__(forged, "reward", reward_value)
    object.__setattr__(forged, "breakdown", None)
    rollout = replace(_rollout(f"{group_id}-0", 1.0), reward=forged)
    return RolloutGroup(
        group_id=group_id, sample_id=f"sample-{group_id}", rollouts=(rollout,)
    )


# ---------------------------------------------------------------------------
# PPOConfig (critic-free algorithm arm)
# ---------------------------------------------------------------------------


def test_ppo_config_pins_name_and_batch_mean_estimator():
    config = _ppo_config()

    assert config.name == "ppo"
    assert config.advantage_estimator == "batch_mean"
    with pytest.raises(ValidationError):
        _ppo_config(name="grpo")
    # "gae" is the actor-critic arm and fails HERE only because no critic is
    # paired (see test_public_config.py); the other estimators do not exist.
    for estimator in ("gae", "group_mean", "rloo", "value"):
        with pytest.raises(ValidationError):
            _ppo_config(advantage_estimator=estimator)


def test_ppo_config_group_size_admits_one_and_stays_strict():
    assert _ppo_config(group_size=1).group_size == 1
    assert _ppo_config(group_size=2).group_size == 2
    for bad in (0, -1, True, False, 1.5, 2.0, "2"):
        with pytest.raises(ValidationError):
            _ppo_config(group_size=bad)


def test_grpo_group_size_floor_is_unchanged():
    # PPO's group_size >= 1 must not leak into the GRPO arm.
    with pytest.raises(ValidationError):
        _grpo_config(group_size=1)


def test_ppo_config_numeric_fields_keep_grpo_strictness():
    for field in ("clip_epsilon", "kl_coef", "advantage_epsilon"):
        with pytest.raises(ValidationError):
            _ppo_config(**{field: True})  # bool is never a number
    with pytest.raises(ValidationError):
        _ppo_config(clip_epsilon=0)  # gt=0
    with pytest.raises(ValidationError):
        _ppo_config(kl_coef=-0.1)  # ge=0
    with pytest.raises(ValidationError):
        _ppo_config(advantage_epsilon=0)  # gt=0
    for bad in (0, True, 1.5, "2"):
        with pytest.raises(ValidationError):
            _ppo_config(num_prompts_per_step=bad)
    for bad in (0, True, 1.5, "8"):
        with pytest.raises(ValidationError):
            _ppo_config(num_loss_chunks=bad)
    # batch_mean names the advantage estimator, not a loss reduction.
    with pytest.raises(ValidationError):
        _ppo_config(loss_reduction="batch_mean")
    with pytest.raises(ValidationError):
        _ppo_config(unknown=True)  # extra="forbid"
    config = _ppo_config()
    with pytest.raises(ValidationError):
        config.group_size = 4  # frozen


def test_ppo_config_defaults_mirror_grpo():
    defaults = PPOConfig(
        group_size=1,
        num_prompts_per_step=1,
        clip_epsilon=0.2,
        kl_coef=0.0,
        normalize_advantage=True,
        advantage_epsilon=1e-6,
    )

    assert defaults.loss_reduction == "sequence_mean"
    assert defaults.num_loss_chunks == 1
    assert defaults.expert_replay.enabled is False


# ---------------------------------------------------------------------------
# batch_advantages (one global baseline over the whole batch)
# ---------------------------------------------------------------------------


def test_ppo_uses_one_batch_baseline_and_preserves_group_order():
    config = _ppo_config(normalize_advantage=False)
    first = _group("g1", [2.0, 1.0])
    second = _group("g2", [0.0, 1.0, 2.0])

    result = batch_advantages((first, second), config)

    # Flattened [2, 1, 0, 1, 2]: one global mean 6/5 = 1.2, centered rewards
    # keep the input group order and the per-group sibling order.
    assert result[0] == pytest.approx((0.8, -0.2))
    assert result[1] == pytest.approx((-1.2, -0.2, 0.8))


def test_ppo_normalization_uses_the_global_population_std():
    config = _ppo_config(advantage_epsilon=1e-9)
    first = _group("g1", [1.0, 2.0])
    second = _group("g2", [3.0])

    g1, g2 = batch_advantages((first, second), config)

    # Flattened [1, 2, 3]: mean 2, population std (ddof=0) sqrt(2/3) ~= 0.8165.
    # A per-group estimator would give g1 = (-1, 1) and exclude the singleton
    # g2 entirely; the batch estimator normalizes both with the global std.
    assert g1 == pytest.approx((-1.2247449, 0.0))
    assert g2 == pytest.approx((1.2247449,))


def test_ppo_normalization_floors_the_global_std_at_advantage_epsilon():
    config = _ppo_config(advantage_epsilon=1e-6)
    group = _group("g1", [1.0, 1.0000002])

    (advantages,) = batch_advantages((group,), config)

    # Global std = 1e-7 < eps: the scale is max(std, eps) = 1e-6, so the
    # centered +/-1e-7 becomes +/-0.1 instead of +/-1.0.
    assert advantages == pytest.approx((-0.1, 0.1))


def test_ppo_group_local_zero_variance_stays_trainable():
    config = _ppo_config(normalize_advantage=False)
    flat = _group("g1", [1.0, 1.0])
    spread = _group("g2", [0.0, 3.0])

    result = batch_advantages((flat, spread), config)

    # g1 has zero local variance, which excludes it under GRPO; the global
    # batch baseline (mean 1.25, exact in binary) still gives it a signal.
    assert result == ((-0.25, -0.25), (-1.25, 1.75))


def test_ppo_global_zero_variance_has_no_learning_signal():
    result = batch_advantages((_group("g1", [0.5, 0.5]),), _ppo_config())

    assert result == (None,)


def test_ppo_global_zero_variance_marks_every_group_none():
    result = batch_advantages(
        (_group("g1", [0.5, 0.5]), _group("g2", [0.5])), _ppo_config()
    )

    assert result == (None, None)


# All-equal NON-binary-exact rewards: fsum rounding leaves a ~1e-17 residual
# std for these shapes, so a std == 0.0 check alone never fires and the
# "zero variance" batch would be admitted with ~1e-11 noise advantages
# instead of taking the empty-step path. The min == max short-circuit must
# classify every one of these as global zero variance.
def test_ppo_all_equal_thirds_of_a_tenth_have_no_learning_signal():
    result = batch_advantages((_group("g1", [0.1, 0.1, 0.1]),), _ppo_config())

    assert result == (None,)


def test_ppo_all_equal_fifths_have_no_learning_signal():
    result = batch_advantages((_group("g1", [0.2, 0.2, 0.2]),), _ppo_config())

    assert result == (None,)


def test_ppo_all_equal_sevenths_have_no_learning_signal():
    result = batch_advantages((_group("g1", [0.7, 0.7, 0.7]),), _ppo_config())

    assert result == (None,)


def test_ppo_all_equal_thirtyfive_hundredths_have_no_learning_signal():
    result = batch_advantages((_group("g1", [0.35, 0.35, 0.35]),), _ppo_config())

    assert result == (None,)


def test_ppo_all_equal_nonbinary_rewards_unnormalized_have_no_signal():
    config = _ppo_config(normalize_advantage=False)
    result = batch_advantages((_group("g1", [0.05, 0.05, 0.05]),), config)

    assert result == (None,)


def test_ppo_all_equal_nonbinary_rewards_across_groups_have_no_signal():
    result = batch_advantages(
        (_group("g1", [0.1, 0.1, 0.1]), _group("g2", [0.1, 0.1, 0.1])),
        _ppo_config(),
    )

    assert result == (None, None)


def test_ppo_group_size_one_batches_singleton_groups():
    config = _ppo_config(group_size=1, normalize_advantage=False)

    result = batch_advantages((_group("g1", [1.0]), _group("g2", [3.0])), config)

    # Singleton groups carry no group-local variance at all; the batch
    # baseline still produces the signal a per-group estimator cannot.
    assert result == ((-1.0,), (1.0,))


def test_ppo_rejects_nonfinite_rewards_loudly():
    config = _ppo_config()
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            batch_advantages((_group_with_forged_reward("g1", bad),), config)


def test_ppo_rejects_an_empty_batch():
    with pytest.raises(ValueError, match="at least one group"):
        batch_advantages((), _ppo_config())


def test_ppo_rejects_a_rollout_without_a_reward():
    # One advantage per rollout is impossible when a sibling has no reward;
    # skipping it silently would misalign the attached tuples.
    group = _group("g1", [1.0, None])
    with pytest.raises(ValueError, match="reward"):
        batch_advantages((group,), _ppo_config())


def test_ppo_rejects_non_group_entries():
    with pytest.raises(ValueError, match="RolloutGroup"):
        batch_advantages(("not-a-group",), _ppo_config())


# ---------------------------------------------------------------------------
# advantages_for_groups (single dispatch point, GRPO semantics unchanged)
# ---------------------------------------------------------------------------


def test_advantages_for_groups_dispatches_grpo_per_group_unchanged():
    config = _grpo_config()
    groups = (_group("g1", [0.0, 1.0]), _group("g2", [2.0, 2.0]))

    result = advantages_for_groups(groups, config)

    expected = tuple(
        group_advantages([rollout.reward.reward for rollout in group.rollouts], config)
        for group in groups
    )
    assert result == expected
    # The zero-variance group stays excluded under GRPO; PPO would not.
    assert result[1] is None
    assert result[0] == pytest.approx((-1.0, 1.0))


def test_advantages_for_groups_grpo_keeps_missing_reward_groups_excluded():
    config = _grpo_config()

    result = advantages_for_groups((_group("g1", [1.0, None]),), config)

    assert result == (None,)


def test_advantages_for_groups_grpo_keeps_nonfinite_exclusion_semantics():
    config = _grpo_config()
    group = _group_with_forged_reward("g1", math.nan)

    assert advantages_for_groups((group,), config) == (None,)


def test_advantages_for_groups_grpo_empty_input_stays_empty():
    assert advantages_for_groups((), _grpo_config()) == ()


def test_advantages_for_groups_dispatches_ppo_to_the_batch_estimator():
    config = _ppo_config(normalize_advantage=False)
    groups = (_group("g1", [2.0, 1.0]), _group("g2", [0.0, 1.0, 2.0]))

    assert advantages_for_groups(groups, config) == batch_advantages(groups, config)


def test_advantages_for_groups_rejects_an_unknown_algorithm():
    class _AlienConfig:
        pass

    with pytest.raises(ValueError, match="algorithm"):
        advantages_for_groups((_group("g1", [1.0, 2.0]),), _AlienConfig())


# ---------------------------------------------------------------------------
# Unwired GAE arm: loud rejection at the batch-advantage entries
# ---------------------------------------------------------------------------


def test_batch_advantages_rejects_the_unwired_gae_estimator():
    # The groups carry real variance, so a silent batch_mean fallback WOULD
    # produce advantages; the raise proves the estimator is never substituted.
    config = _gae_ppo_config()
    groups = (_group("g1", [1.0, 2.0]),)

    with pytest.raises(NotImplementedError, match="gae"):
        batch_advantages(groups, config)
    # The estimator guard fires before any batch-shape/reward validation.
    with pytest.raises(NotImplementedError, match="gae"):
        batch_advantages((), config)


def test_advantages_for_groups_never_falls_back_to_batch_mean_for_gae():
    config = _gae_ppo_config()
    groups = (_group("g1", [1.0, 2.0]),)

    with pytest.raises(NotImplementedError, match="actor-critic"):
        advantages_for_groups(groups, config)
    # The batch_mean arm still dispatches exactly as before.
    assert advantages_for_groups(groups, _ppo_config(normalize_advantage=False)) == ((-0.5, 0.5),)


# ---------------------------------------------------------------------------
# RolloutGroup.advantages (optional validated attachment)
# ---------------------------------------------------------------------------


def test_rollout_group_advantages_default_to_none():
    group = _group("g1", [1.0, 2.0])

    assert group.advantages is None
    # Legacy construction is unchanged: the field is trailing with a default.
    assert RolloutGroup(
        group_id=group.group_id, sample_id=group.sample_id, rollouts=group.rollouts
    ) == group


def test_rollout_group_advantages_attach_per_rollout_in_order():
    group = _group("g1", [1.0, 2.0])

    attached = replace(group, advantages=(-0.5, 0.5))

    assert attached.advantages == (-0.5, 0.5)
    assert attached.rollouts == group.rollouts
    # Plain ints are real numbers and lists coerce to tuples, matching the
    # tuple() normalization of the other sequence fields.
    assert replace(group, advantages=(0, 1)).advantages == (0, 1)
    assert replace(group, advantages=[-0.5, 0.5]).advantages == (-0.5, 0.5)


def test_rollout_group_advantages_require_one_finite_number_per_rollout():
    group = _group("g1", [1.0, 2.0])

    with pytest.raises(ValueError, match="advantages"):
        replace(group, advantages=())
    with pytest.raises(ValueError, match="advantages"):
        replace(group, advantages=(0.5,))  # one short
    with pytest.raises(ValueError, match="advantages"):
        replace(group, advantages=(0.5, 0.5, 0.5))  # one long
    with pytest.raises(ValueError, match="advantages"):
        replace(group, advantages=(0.5, math.nan))
    with pytest.raises(ValueError, match="advantages"):
        replace(group, advantages=(0.5, math.inf))
    with pytest.raises(ValueError, match="advantages"):
        replace(group, advantages=(0.5, -math.inf))
    with pytest.raises(ValueError, match="advantages"):
        replace(group, advantages=(0.5, True))  # bool is not an advantage
    with pytest.raises(ValueError, match="advantages"):
        replace(group, advantages=(0.5, "0.5"))  # nor a string
