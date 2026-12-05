"""Tests for the pure GAE estimator (actor-critic R3 plan, Task 1).

Pins the hand-computed math of ``compute_gae`` over flat one-dimensional
NumPy arrays spanning one continuous (possibly multi-turn) token stream:

- backwards recursion ``delta = r + gamma * next_v - v`` and
  ``gae = delta + gamma * lam * gae_next`` with no reset at turn boundaries;
- terminal episodes bootstrap the final position from zero, truncated
  episodes bootstrap from the final position's own visible value;
- returns are the UNNORMALIZED gae plus values;
- positions outside ``response_mask`` (non-assistant tokens) are zero in all
  three outputs, and advantage-normalization statistics cover masked
  positions only, with the population std floored at ``epsilon``;
- empty streams, empty responses, non-finite inputs, shape/dtype mismatches
  and out-of-domain scalars raise ``ValueError`` before any training.
"""

import math

import numpy as np
import pytest

from titaninfra.rl.algorithms.gae import GAEOutput, compute_gae


def _gae(rewards, values, mask, **overrides):
    kwargs = dict(
        response_mask=np.asarray(mask, dtype=bool),
        terminated=True,
        gamma=0.5,
        lam=0.5,
        normalize=False,
        epsilon=1e-6,
    )
    kwargs.update(overrides)
    return compute_gae(
        np.asarray(rewards, dtype=np.float64),
        np.asarray(values, dtype=np.float64),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Hand-computed recursion: terminal and truncated bootstrapping
# ---------------------------------------------------------------------------


def test_terminal_final_position_bootstraps_from_zero():
    out = _gae([0.0, 0.0, 1.0], [0.125, 0.25, 0.5], [True, True, True])

    # delta2 = 1 - 0.5 = 0.5; delta1 = 0.5*0.5 - 0.25 = 0; delta0 = 0.5*0.25
    # - 0.125 = 0; gae = [0.25*0.125, 0.25*0.5, 0.5] with gamma*lam = 0.25.
    assert out.advantages == pytest.approx((0.03125, 0.125, 0.5))
    # Returns are the unnormalized gae plus values.
    assert out.returns == pytest.approx((0.15625, 0.375, 1.0))
    assert out.old_values == pytest.approx((0.125, 0.25, 0.5))


def test_truncated_final_position_bootstraps_from_its_visible_value():
    out = _gae(
        [0.0, 0.0, 1.0],
        [0.125, 0.25, 0.5],
        [True, True, True],
        terminated=False,
    )

    # delta2 = 1 + 0.5*0.5 - 0.5 = 0.75 (bootstrap from values[-1] itself).
    assert out.advantages == pytest.approx((0.046875, 0.1875, 0.75))
    assert out.returns == pytest.approx((0.171875, 0.4375, 1.25))


def test_multi_turn_stream_bootstraps_across_non_assistant_spans():
    # One continuous stream: two assistant tokens, two user/env tokens, two
    # assistant tokens. The episode reward sits at the final action position.
    out = _gae(
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.5, 0.25, 0.125, 0.0625, 0.25, 0.5],
        [True, True, False, False, True, True],
        lam=1.0,
    )

    # delta = [-0.375, -0.1875, -0.09375, 0.0625, 0.0, 0.5]; the recursion
    # accumulates with gamma*lam = 0.5 straight through the user span (no
    # reset at the turn boundary): gae = [-0.46875, -0.1875, 0.0, 0.1875,
    # 0.25, 0.5]. A per-turn reset would give gae3 = 0.0625 and gae1 =
    # -0.234375 instead.
    assert out.advantages == pytest.approx((-0.46875, -0.1875, 0.0, 0.0, 0.25, 0.5))
    assert out.returns == pytest.approx((0.03125, 0.0625, 0.0, 0.0, 0.5, 1.0))
    # Non-assistant positions carry no value target either.
    assert out.old_values == pytest.approx((0.5, 0.25, 0.0, 0.0, 0.25, 0.5))


def test_gamma_zero_is_pointwise_reward_minus_value():
    out = _gae([0.5, -0.25], [0.25, 0.5], [True, True], gamma=0.0, lam=1.0)

    assert out.advantages == pytest.approx((0.25, -0.75))
    # gae + values telescopes back to the rewards when gamma is zero.
    assert out.returns == pytest.approx((0.5, -0.25))


def test_gamma_one_lambda_one_terminal_returns_are_monte_carlo_sums():
    out = _gae([0.0, 0.0, 1.0], [0.125, 0.25, 0.5], [True, True, True], gamma=1.0, lam=1.0)

    assert out.advantages == pytest.approx((0.875, 0.75, 0.5))
    assert out.returns == pytest.approx((1.0, 1.0, 1.0))


def test_gamma_one_lambda_one_truncated_returns_add_the_bootstrap():
    out = _gae(
        [0.0, 0.0, 1.0],
        [0.125, 0.25, 0.5],
        [True, True, True],
        gamma=1.0,
        lam=1.0,
        terminated=False,
    )

    # Every return gains the final visible value 0.5 on top of the reward sum.
    assert out.advantages == pytest.approx((1.375, 1.25, 1.0))
    assert out.returns == pytest.approx((1.5, 1.5, 1.5))


def test_lambda_zero_keeps_only_the_td_residual():
    out = _gae([0.0, 0.0, 1.0], [0.125, 0.25, 0.5], [True, True, True], lam=0.0)

    assert out.advantages == pytest.approx((0.0, 0.0, 0.5))
    assert out.returns == pytest.approx((0.125, 0.25, 1.0))


def test_single_position_stream_terminal_and_truncated():
    terminal = _gae([1.0], [0.25], [True], gamma=0.5)
    assert terminal.advantages == pytest.approx((0.75,))
    assert terminal.returns == pytest.approx((1.0,))

    truncated = _gae([1.0], [0.25], [True], gamma=0.5, terminated=False)
    # delta = 1 + 0.5*0.25 - 0.25 = 0.875.
    assert truncated.advantages == pytest.approx((0.875,))
    assert truncated.returns == pytest.approx((1.125,))


# ---------------------------------------------------------------------------
# Advantage normalization over masked positions only
# ---------------------------------------------------------------------------


def test_normalization_uses_population_std_over_masked_positions():
    # gamma=0 makes gae = r - v = [-1, 1]: mean 0, population std exactly 1.
    out = _gae([0.0, 1.0], [1.0, 0.0], [True, True], gamma=0.0, normalize=True)

    assert out.advantages == pytest.approx((-1.0, 1.0))
    # Returns and old values are never normalized.
    assert out.returns == pytest.approx((0.0, 1.0))
    assert out.old_values == pytest.approx((1.0, 0.0))


def test_normalization_statistics_exclude_non_assistant_positions():
    # The masked-out leading position (value 8.0) must not pollute the mean
    # or std: masked gae = [-0.5, 1.0], mean 0.25, std 0.75 exactly.
    out = _gae(
        [0.0, 0.25, 1.25],
        [8.0, 0.75, 0.25],
        [False, True, True],
        gamma=0.0,
        normalize=True,
    )

    assert out.advantages == pytest.approx((0.0, -1.0, 1.0))
    assert out.returns == pytest.approx((0.0, 0.25, 1.25))
    assert out.old_values == pytest.approx((0.0, 0.75, 0.25))


def test_normalization_floors_the_std_at_epsilon():
    # Masked gae = [-1e-7, 1e-7]: std 1e-7 < epsilon 1e-6, so the scale is
    # the epsilon and the centered +/-1e-7 becomes +/-0.1.
    out = _gae(
        [0.0, 1e-7],
        [1e-7, 0.0],
        [True, True],
        gamma=0.0,
        normalize=True,
        epsilon=1e-6,
    )

    assert out.advantages == pytest.approx((-0.1, 0.1))


def test_normalization_of_a_single_masked_position_is_zero():
    # Population std of one element is 0: the epsilon floor keeps the scale
    # finite and the centered value is exactly zero.
    out = _gae([1.0], [0.25], [True], gamma=0.5, normalize=True)

    assert out.advantages == pytest.approx((0.0,))
    assert out.returns == pytest.approx((1.0,))


def test_zero_variance_masked_advantages_normalize_to_zero():
    out = _gae([0.5, 0.5], [0.25, 0.25], [True, True], gamma=0.0, normalize=True)

    assert out.advantages == pytest.approx((0.0, 0.0))


# ---------------------------------------------------------------------------
# Output contract: masking, purity, dtypes
# ---------------------------------------------------------------------------


def test_outputs_zero_every_non_assistant_position():
    out = _gae(
        [0.0, 0.0, 1.0],
        [0.125, 0.25, 0.5],
        [True, False, True],
    )

    assert out.advantages[1] == 0.0
    assert out.returns[1] == 0.0
    assert out.old_values[1] == 0.0
    # Assistant positions keep the same values as the fully masked run.
    full = _gae([0.0, 0.0, 1.0], [0.125, 0.25, 0.5], [True, True, True])
    assert out.advantages[0] == pytest.approx(full.advantages[0])
    assert out.advantages[2] == pytest.approx(full.advantages[2])


def test_compute_gae_does_not_mutate_inputs_and_returns_fresh_arrays():
    rewards = np.array([0.0, 0.0, 1.0])
    values = np.array([0.125, 0.25, 0.5])
    mask = np.array([True, True, True])

    out = compute_gae(
        rewards,
        values,
        response_mask=mask,
        terminated=True,
        gamma=0.5,
        lam=0.5,
        normalize=False,
        epsilon=1e-6,
    )

    assert np.array_equal(rewards, [0.0, 0.0, 1.0])
    assert np.array_equal(values, [0.125, 0.25, 0.5])
    assert np.array_equal(mask, [True, True, True])
    for result in (out.advantages, out.returns, out.old_values):
        assert not np.shares_memory(result, rewards)
        assert not np.shares_memory(result, values)


def test_outputs_are_float64_even_for_float32_inputs():
    out = compute_gae(
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([0.5, 0.25], dtype=np.float32),
        response_mask=np.array([True, True]),
        terminated=True,
        gamma=0.5,
        lam=0.5,
        normalize=False,
        epsilon=1e-6,
    )

    assert out.advantages.dtype == np.float64
    assert out.returns.dtype == np.float64
    assert out.old_values.dtype == np.float64


def test_gae_output_is_a_frozen_record():
    out = _gae([0.0, 1.0], [0.5, 0.25], [True, True])

    assert isinstance(out, GAEOutput)
    with pytest.raises(AttributeError):
        out.advantages = np.zeros(2)


def test_numpy_bool_terminated_and_integer_gamma_are_admitted():
    out = _gae([0.0, 1.0], [0.5, 0.25], [True, True], terminated=np.bool_(True), gamma=1)
    reference = _gae([0.0, 1.0], [0.5, 0.25], [True, True], gamma=1.0)

    assert np.array_equal(out.advantages, reference.advantages)


# ---------------------------------------------------------------------------
# Loud shape/domain rejection (before any training)
# ---------------------------------------------------------------------------


def test_empty_stream_is_rejected():
    with pytest.raises(ValueError, match="at least one position"):
        _gae([], [], [])


def test_empty_response_is_rejected():
    # No assistant tokens anywhere: nothing to train, so the sample fails
    # loudly instead of returning silently-zero targets.
    with pytest.raises(ValueError, match="response"):
        _gae([0.0, 1.0], [0.5, 0.25], [False, False])


def test_non_finite_rewards_and_values_are_rejected():
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            _gae([0.0, bad], [0.5, 0.25], [True, True])
        with pytest.raises(ValueError, match="finite"):
            _gae([0.0, 1.0], [0.5, bad], [True, True])


def test_shape_mismatches_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        _gae([0.0, 1.0], [0.5], [True, True])
    with pytest.raises(ValueError, match="shape"):
        _gae([0.0, 1.0], [0.5, 0.25], [True])
    with pytest.raises(ValueError, match="one-dimensional"):
        compute_gae(
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            response_mask=np.ones((2, 2), dtype=bool),
            terminated=True,
            gamma=0.5,
            lam=0.5,
            normalize=False,
            epsilon=1e-6,
        )


def test_non_ndarray_inputs_are_rejected():
    with pytest.raises(ValueError, match="ndarray"):
        compute_gae(
            [0.0, 1.0],
            np.array([0.5, 0.25]),
            response_mask=np.array([True, True]),
            terminated=True,
            gamma=0.5,
            lam=0.5,
            normalize=False,
            epsilon=1e-6,
        )
    with pytest.raises(ValueError, match="ndarray"):
        compute_gae(
            np.array([0.0, 1.0]),
            np.array([0.5, 0.25]),
            response_mask=[True, True],
            terminated=True,
            gamma=0.5,
            lam=0.5,
            normalize=False,
            epsilon=1e-6,
        )


def test_non_bool_response_mask_is_rejected():
    with pytest.raises(ValueError, match="bool"):
        compute_gae(
            np.array([0.0, 1.0]),
            np.array([0.5, 0.25]),
            response_mask=np.array([1, 1]),
            terminated=True,
            gamma=0.5,
            lam=0.5,
            normalize=False,
            epsilon=1e-6,
        )


def test_non_bool_terminated_and_normalize_are_rejected():
    for bad in (1, 0, "true", None):
        with pytest.raises(ValueError, match="terminated"):
            _gae([0.0, 1.0], [0.5, 0.25], [True, True], terminated=bad)
        with pytest.raises(ValueError, match="normalize"):
            _gae([0.0, 1.0], [0.5, 0.25], [True, True], normalize=bad)


def test_gamma_and_lambda_must_be_finite_numbers_in_unit_range():
    for bad in (-0.1, 1.1, math.nan, math.inf, -math.inf, True, "0.5", None):
        with pytest.raises(ValueError, match="gamma"):
            _gae([0.0, 1.0], [0.5, 0.25], [True, True], gamma=bad)
        with pytest.raises(ValueError, match="lam"):
            _gae([0.0, 1.0], [0.5, 0.25], [True, True], lam=bad)
    # Both endpoints stay admissible (covered by the math tests above).
    _gae([0.0, 1.0], [0.5, 0.25], [True, True], gamma=0.0, lam=0.0)
    _gae([0.0, 1.0], [0.5, 0.25], [True, True], gamma=1.0, lam=1.0)


def test_epsilon_must_be_a_finite_positive_number():
    for bad in (0.0, -1e-6, math.nan, math.inf, True, "1e-6", None):
        with pytest.raises(ValueError, match="epsilon"):
            _gae([0.0, 1.0], [0.5, 0.25], [True, True], epsilon=bad)
