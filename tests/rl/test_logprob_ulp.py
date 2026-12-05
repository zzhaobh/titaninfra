"""Tests for ``titaninfra.rl.diagnostics.logprob_ulp`` — ULP-distance between trainer and behavior logprobs.

Executable contract for the precision comparison the RL trainer needs before
trusting recomputed logprobs: per *valid* token (``loss_mask``), how far is the
trainer-side recomputed logprob from the behavior logprob the rollout actually
sampled with, measured in fp32 ULPs at the behavior value.

Pinned here:

* the fp32 ULP grid (``1.0 -> 2^-23``; zero and subnormals -> ``2^-149``;
  non-finite rejected);
* ``logprob_ulp_metrics`` output: count, abs-diff mean/max, ULP
  mean/p50/p95/p99/max, exact fraction, over-1-ULP and over-8-ULP fractions —
  all JSON-safe, inputs never mutated, only masked tokens are touched (no
  full-vocabulary recompute);
* loud validation: shape mismatch, wrong mask dtype, non-fp32 logprobs, and
  non-finite values among the *selected* tokens raise; masked-out non-finite
  values are irrelevant and must not raise;
* an empty mask yields ``None`` fields with reason ``empty_mask`` — no
  division by zero.
"""

from __future__ import annotations

import json

import pytest
import torch

from titaninfra.rl.diagnostics.logprob_ulp import fp32_ulp, logprob_ulp_metrics

# ---------------------------------------------------------------------------
# fp32 ULP grid anchors
# ---------------------------------------------------------------------------


def test_fp32_ulp_of_one_is_two_to_minus_twenty_three():
    assert fp32_ulp(1.0) == 2.0**-23


def test_fp32_ulp_binade_boundaries():
    assert fp32_ulp(2.0) == 2.0**-22
    assert fp32_ulp(0.5) == 2.0**-24
    assert fp32_ulp(1.9999999) == 2.0**-23


def test_fp32_ulp_of_zero_and_subnormals_is_min_subnormal():
    assert fp32_ulp(0.0) == 2.0**-149
    assert fp32_ulp(-0.0) == 2.0**-149
    assert fp32_ulp(2.0**-130) == 2.0**-149
    assert fp32_ulp(127 * 2.0**-149) == 2.0**-149
    assert fp32_ulp(2.0**-126) == 2.0**-149
    assert fp32_ulp(-(2.0**-130)) == 2.0**-149


def test_fp32_ulp_rejects_non_finite_and_non_real():
    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="finite"):
            fp32_ulp(bad)
    with pytest.raises(ValueError):
        fp32_ulp("1.0")


# ---------------------------------------------------------------------------
# logprob_ulp_metrics: anchors, distributions, validation
# ---------------------------------------------------------------------------

_POS = float("inf")


def _one_ulp_above(value: torch.Tensor) -> torch.Tensor:
    return torch.nextafter(value, torch.full_like(value, _POS))


def _require_finite_json(payload: object) -> None:
    json.dumps(payload)


def test_exact_matches_report_full_capture():
    behavior = torch.tensor([-3.0, -1.0, -0.5, -12.0], dtype=torch.float32)
    mask = torch.tensor([True, True, True, True])
    result = logprob_ulp_metrics(behavior.clone(), behavior, mask)

    assert result["count"] == 4
    assert result["exact_fraction"] == 1.0
    assert result["abs_diff"]["mean"] == 0.0
    assert result["abs_diff"]["max"] == 0.0
    for key in ("mean", "p50", "p95", "p99", "max"):
        assert result["ulp"][key] == 0.0
    assert result["over_1_ulp_fraction"] == 0.0
    assert result["over_8_ulp_fraction"] == 0.0
    assert result["reason"] is None
    _require_finite_json(result)


def test_nextafter_one_ulp_is_exactly_one_ulp():
    """Anchor built with torch.nextafter: one step is exactly 1.0 ULP."""
    behavior = torch.tensor([-3.0], dtype=torch.float32)
    trainer = _one_ulp_above(behavior)
    result = logprob_ulp_metrics(trainer, behavior, torch.tensor([True]))

    assert result["count"] == 1
    assert result["exact_fraction"] == 0.0
    assert result["abs_diff"]["mean"] == pytest.approx(2.0**-22)  # ULP of [2, 4) binade
    assert result["ulp"]["mean"] == pytest.approx(1.0)
    assert result["ulp"]["max"] == pytest.approx(1.0)
    # Exactly 1 ULP is not "over 1 ULP".
    assert result["over_1_ulp_fraction"] == 0.0
    assert result["over_8_ulp_fraction"] == 0.0


def test_known_distribution_over_mixed_steps():
    """Hand-computable set: ratios [0,0,0,0,1,1,1,2,9,16] at behavior -3.0
    (ULP 2^-22), so abs-diff values are the ratios times 2^-22."""
    behavior = torch.full((10,), -3.0, dtype=torch.float32)
    steps = [0, 0, 0, 0, 1, 1, 1, 2, 9, 16]
    trainer = behavior.clone()
    for index, step in enumerate(steps):
        for _ in range(step):
            trainer[index] = _one_ulp_above(trainer[index])
    result = logprob_ulp_metrics(trainer, behavior, torch.ones(10, dtype=torch.bool))

    ulp22 = 2.0**-22
    assert result["count"] == 10
    assert result["exact_fraction"] == pytest.approx(0.4)
    assert result["abs_diff"]["mean"] == pytest.approx(3.0 * ulp22)
    assert result["abs_diff"]["max"] == pytest.approx(16.0 * ulp22)
    assert result["ulp"]["mean"] == pytest.approx(3.0)
    assert result["ulp"]["p50"] == pytest.approx(1.0)
    assert result["ulp"]["p95"] == pytest.approx(9.0 + 0.55 * 7.0)
    assert result["ulp"]["p99"] == pytest.approx(9.0 + 0.91 * 7.0)
    assert result["ulp"]["max"] == pytest.approx(16.0)
    assert result["over_1_ulp_fraction"] == pytest.approx(0.3)
    assert result["over_8_ulp_fraction"] == pytest.approx(0.2)
    _require_finite_json(result)


def test_mask_selects_tokens_and_preserves_input_tensors():
    behavior = torch.tensor([-3.0, -3.0, -3.0, -3.0], dtype=torch.float32)
    trainer = _one_ulp_above(behavior)
    behavior_before = behavior.clone()
    trainer_before = trainer.clone()
    mask = torch.tensor([True, False, True, False])

    result = logprob_ulp_metrics(trainer, behavior, mask)

    assert result["count"] == 2
    assert result["exact_fraction"] == 0.0
    assert result["ulp"]["mean"] == pytest.approx(1.0)
    assert torch.equal(behavior, behavior_before), "inputs must not be mutated"
    assert torch.equal(trainer, trainer_before), "inputs must not be mutated"


def test_empty_mask_returns_none_fields_without_division():
    behavior = torch.tensor([-3.0, -1.0], dtype=torch.float32)
    result = logprob_ulp_metrics(behavior.clone(), behavior, torch.zeros(2, dtype=torch.bool))

    assert result["count"] == 0
    assert result["abs_diff"]["mean"] is None
    assert result["abs_diff"]["max"] is None
    assert result["ulp"]["mean"] is None
    assert result["ulp"]["p50"] is None
    assert result["ulp"]["p95"] is None
    assert result["ulp"]["p99"] is None
    assert result["ulp"]["max"] is None
    assert result["exact_fraction"] is None
    assert result["over_1_ulp_fraction"] is None
    assert result["over_8_ulp_fraction"] is None
    assert result["reason"] == "empty_mask"
    _require_finite_json(result)


# ---------------------------------------------------------------------------
# Validation: loud failures
# ---------------------------------------------------------------------------


def test_shape_mismatch_fails_loud():
    behavior = torch.tensor([-3.0, -1.0], dtype=torch.float32)
    with pytest.raises(ValueError, match="shape"):
        logprob_ulp_metrics(behavior.clone().reshape(2, 1), behavior, torch.ones(2, dtype=torch.bool))


def test_mask_dtype_must_be_bool():
    behavior = torch.tensor([-3.0, -1.0], dtype=torch.float32)
    with pytest.raises(ValueError, match="bool"):
        logprob_ulp_metrics(behavior.clone(), behavior, torch.ones(2))
    with pytest.raises(ValueError, match="bool"):
        logprob_ulp_metrics(behavior.clone(), behavior, torch.ones(2, dtype=torch.float32))


def test_logprobs_must_be_fp32():
    behavior = torch.tensor([-3.0, -1.0], dtype=torch.float32)
    with pytest.raises(ValueError, match="float32"):
        logprob_ulp_metrics(behavior.clone(), behavior.to(torch.float64), torch.ones(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="float32"):
        logprob_ulp_metrics(behavior.to(torch.bfloat16), behavior, torch.ones(2, dtype=torch.bool))


def test_non_finite_selected_tokens_fail_loud():
    behavior = torch.tensor([-3.0, float("nan")], dtype=torch.float32)
    with pytest.raises(ValueError, match="finite"):
        logprob_ulp_metrics(behavior.clone(), behavior, torch.ones(2, dtype=torch.bool))
    trainer = torch.tensor([float("inf"), -1.0], dtype=torch.float32)
    with pytest.raises(ValueError, match="finite"):
        logprob_ulp_metrics(trainer, torch.tensor([-3.0, -1.0]), torch.ones(2, dtype=torch.bool))


def test_masked_out_non_finite_is_irrelevant():
    """The finite gate applies to the selected tokens only — a NaN outside the
    loss mask must not raise (it is never compared)."""
    behavior = torch.tensor([float("nan"), -3.0], dtype=torch.float32)
    trainer = torch.tensor([float("inf"), -3.0], dtype=torch.float32)
    result = logprob_ulp_metrics(trainer, behavior, torch.tensor([False, True]))
    assert result["count"] == 1
    assert result["exact_fraction"] == 1.0
    _require_finite_json(result)


# ---------------------------------------------------------------------------
# importance_ratio sub-manifest: exp(trainer_logprobs - behavior_logprobs)
# tails over the same selected tokens, full-step global order statistics.
# ---------------------------------------------------------------------------


def _importance_manifest(result: dict) -> dict:
    return result["importance_ratio"]


def test_importance_ratio_is_exp_trainer_minus_behavior():
    """Direction anchor: ratio > 1 iff trainer_logprob > behavior_logprob,
    ratio == 1 iff equal — computed as exp(trainer - behavior)."""
    behavior = torch.tensor([-1.0, 0.0, -2.0], dtype=torch.float32)
    trainer = behavior + torch.log(torch.tensor([2.0, 0.5, 1.0], dtype=torch.float32))
    result = logprob_ulp_metrics(trainer, behavior, torch.ones(3, dtype=torch.bool))

    ratios = _importance_manifest(result)
    # exp(ln 2) == 2.0 (trainer ABOVE behavior), exp(-ln 2) == 0.5, exp(0) == 1.0.
    assert ratios["mean"] == pytest.approx((2.0 + 0.5 + 1.0) / 3)
    assert ratios["max"] == pytest.approx(2.0)
    assert ratios["p50"] == pytest.approx(1.0)  # sorted [0.5, 1.0, 2.0]
    assert ratios["p95"] == pytest.approx(1.0 + 0.9 * (2.0 - 1.0))  # position 0.95 * 2 == 1.9
    assert ratios["p99"] == pytest.approx(1.0 + 0.98 * (2.0 - 1.0))  # position 0.99 * 2 == 1.98
    assert ratios["nonfinite_count"] == 0
    assert ratios["nonfinite_fraction"] == 0.0
    assert ratios["quantiles_finite_only"] is False
    assert result["reason"] is None  # the ULP top-level reason is untouched
    _require_finite_json(result)


def test_importance_ratio_selects_tokens_by_mask_only():
    """Masked-out tokens never enter the ratio tails, even with extreme
    logprobs that would dominate every statistic if read."""
    behavior = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    trainer = torch.tensor([0.0, 1000.0, 0.0, -1000.0], dtype=torch.float32)  # 2 masked extremes
    mask = torch.tensor([True, False, True, False])
    result = logprob_ulp_metrics(trainer, behavior, mask)

    ratios = _importance_manifest(result)
    assert result["count"] == 2
    assert ratios["mean"] == pytest.approx(1.0)
    assert ratios["max"] == pytest.approx(1.0)
    assert ratios["nonfinite_count"] == 0
    _require_finite_json(result)


def test_importance_ratio_overflow_reports_nonfinite_without_silencing():
    """exp(+1000) overflows to inf: no silent clamp/drop — the manifest reports
    nonfinite_count/fraction, top-level reason 'nonfinite_ratio', mean/max are
    None, and quantiles are computed on the FINITE values only (flagged)."""
    behavior = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    trainer = torch.tensor([1000.0, 0.0, -1000.0], dtype=torch.float32)  # inf, 1.0, 0.0
    result = logprob_ulp_metrics(trainer, behavior, torch.ones(3, dtype=torch.bool))

    ratios = _importance_manifest(result)
    assert result["reason"] == "nonfinite_ratio"
    assert ratios["nonfinite_count"] == 1
    assert ratios["nonfinite_fraction"] == pytest.approx(1 / 3)
    assert ratios["mean"] is None
    assert ratios["max"] is None
    # Finite subset is {1.0, 0.0}: quantiles are finite-only and flagged as such.
    assert ratios["quantiles_finite_only"] is True
    assert ratios["p50"] == pytest.approx(0.5)
    assert ratios["p95"] == pytest.approx(0.95)
    assert ratios["p99"] == pytest.approx(0.99)
    # The ULP section is computed regardless (inputs stayed finite).
    assert result["ulp"]["mean"] is not None
    _require_finite_json(result)


def test_importance_ratio_all_nonfinite_yields_empty_finite_quantiles():
    behavior = torch.zeros(3, dtype=torch.float32)
    trainer = torch.full((3,), 1000.0, dtype=torch.float32)
    result = logprob_ulp_metrics(trainer, behavior, torch.ones(3, dtype=torch.bool))

    ratios = _importance_manifest(result)
    assert result["reason"] == "nonfinite_ratio"
    assert ratios["nonfinite_count"] == 3
    assert ratios["nonfinite_fraction"] == pytest.approx(1.0)
    assert ratios["mean"] is None
    assert ratios["max"] is None
    assert ratios["p50"] is None  # no finite value to compute a quantile on
    assert ratios["p95"] is None
    assert ratios["p99"] is None
    assert ratios["quantiles_finite_only"] is True
    _require_finite_json(result)


def test_empty_mask_importance_ratio_stays_empty():
    behavior = torch.tensor([-3.0, -1.0], dtype=torch.float32)
    result = logprob_ulp_metrics(behavior.clone(), behavior, torch.zeros(2, dtype=torch.bool))

    ratios = _importance_manifest(result)
    assert result["reason"] == "empty_mask"
    for value in ratios.values():
        assert value is None  # uniform emptiness: no ratio statistics at all
    _require_finite_json(result)


def test_importance_ratio_mean_overflow_is_reported_json_safely():
    behavior = torch.zeros(32768, dtype=torch.float32)
    trainer = torch.full((32768,), 700.0, dtype=torch.float32)
    result = logprob_ulp_metrics(trainer, behavior, torch.ones(32768, dtype=torch.bool))

    ratios = _importance_manifest(result)
    assert result["reason"] == "nonfinite_ratio"
    assert ratios["mean"] is None
    assert ratios["max"] is not None
    assert ratios["nonfinite_count"] == 0
    assert ratios["quantiles_finite_only"] is False
    _require_finite_json(result)
