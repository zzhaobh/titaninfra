"""Tests for ``titaninfra.rl.diagnostics.logprob_ulp`` — ULP-distance between trainer and behavior logprobs.

Executable contract for the precision comparison the RL trainer needs before
trusting recomputed logprobs: per *valid* token (``loss_mask``), how far is the
trainer-side recomputed logprob from the behavior logprob the rollout actually
sampled with, measured in fp32 ULPs at the floored behavior magnitude.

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
from titaninfra.rl.services.correction import compute_geometric_sequence_mask, kish_ess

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
    json.dumps(payload, allow_nan=False)


def test_near_zero_reference_floor():
    x = torch.tensor([-1e-8, 0.0, -1.0], dtype=torch.float32)
    result = logprob_ulp_metrics(x + 0.01, x, x.isfinite())
    assert result["ulp"]["max"] < 1e8
    assert result["ulp"]["max"] == pytest.approx(0.01 / fp32_ulp(1e-3))
    assert result["near_zero_reference_fraction"] == pytest.approx(2 / 3)
    assert result["ulp_reference_floor"] == 1e-3


def test_reference_floor_boundary():
    x = torch.tensor([-0.0, -0.5, 0.0])
    result = logprob_ulp_metrics(x + 0.125, x, torch.tensor([True, True, False]), ulp_reference_floor=0.5)
    assert result["near_zero_reference_fraction"] == 0.5
    assert result["ulp"]["max"] == 0.125 / fp32_ulp(0.5)


@pytest.mark.parametrize("floor", [True, False, None, "0.1", 0, -1, float("nan"), float("inf"), float("-inf")])
def test_invalid_ulp_reference_floor(floor):
    x = torch.zeros(1)
    with pytest.raises(ValueError, match="ulp_reference_floor"):
        logprob_ulp_metrics(x, x, x.bool(), ulp_reference_floor=floor)


@pytest.mark.parametrize("gap,expected", [(0.0, 0.0), (0.1, 0.005170918), (-0.1, 0.004837418)])
def test_k3_kl_behavior_to_trainer(gap, expected):
    trainer = torch.tensor([gap], dtype=torch.float32)
    kl = logprob_ulp_metrics(trainer, torch.zeros_like(trainer), trainer.isfinite())["kl"]
    assert kl["mean"] == pytest.approx(expected)
    assert kl["max"] == pytest.approx(expected)
    assert kl["nonfinite_count"] == 0
    assert kl["finite_only"] is False


def test_k3_overflow_is_json_safe():
    trainer = torch.tensor([1000.0, 0.0])
    result = logprob_ulp_metrics(trainer, torch.zeros_like(trainer), trainer.isfinite())
    assert result["kl"] == {"mean": None, "max": None, "nonfinite_count": 1, "finite_only": True}
    _require_finite_json(result)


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
    assert result["ulp_reference_floor"] is None
    assert result["near_zero_reference_fraction"] is None
    assert result["kl"] == {"mean": None, "max": None, "nonfinite_count": None, "finite_only": None}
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


def test_uniform_kish_ess():
    d = torch.zeros(4)
    result = logprob_ulp_metrics(d, d, d.isfinite())
    assert result["ess"] == {"ess": 4.0, "fraction": 1.0, "finite_only": False}
    assert result["tis_shadow"]["ess_after_clip"] == 4.0
    assert result["tis_shadow"]["ess_fraction_after_clip"] == 1.0


def test_dominant_token_kish_ess():
    d = torch.tensor([1e6, 1e-6]).log()
    result = logprob_ulp_metrics(d, torch.zeros_like(d), d.isfinite())
    assert result["ess"]["ess"] == pytest.approx(1.0)
    assert result["ess"]["fraction"] == pytest.approx(0.5)


def test_ess_tis_shadow_hand_calculation():
    d = torch.tensor([4.0, 0.25]).log()
    result = logprob_ulp_metrics(d, torch.zeros_like(d), d.isfinite(), sequence_ids=torch.tensor([7, 7]))
    ess = 18.0625 / 16.0625
    assert result["ess"]["ess"] == pytest.approx(ess)
    assert result["ess"]["fraction"] == pytest.approx(ess / 2)
    assert result["ess"]["finite_only"] is False
    clipped = 2.25**2 / 4.0625
    assert result["tis_shadow"] == pytest.approx(
        {
            "cap": 2.0,
            "clip_fraction": 0.5,
            "mean_weight": 1.125,
            "ess_after_clip": clipped,
            "ess_fraction_after_clip": clipped / 2,
            "nonfinite_input_count": 0,
        }
    )
    assert result["sequence"]["geo_mean_log_ratio"]["mean"] == pytest.approx(0.0)
    assert result["sequence"]["geometric_mask_shadow"]["rejected_count"] == 0


def test_geometric_shadow_cancellation_and_rejection():
    d = torch.tensor([4.0, 3.0, 0.25, 3.0, float("nan")]).log()
    result = logprob_ulp_metrics(d, torch.zeros_like(d), d.isfinite(), sequence_ids=torch.tensor([9, 2, 9, 2, -1]))
    seq = result["sequence"]
    assert seq["count"] == 2
    assert seq["geo_mean_log_ratio"] == pytest.approx(
        {
            "mean": 0.54930614,
            "p50": 0.54930614,
            "p95": 1.04368167,
            "max_abs": 1.09861229,
            "min": 0.0,
        }
    )
    assert seq["max_abs_log_ratio"]["max"] == pytest.approx(1.38629436)
    assert seq["geometric_mask_shadow"] == {
        "low": 0.5,
        "high": 2.0,
        "rejected_count": 1,
        "rejected_fraction": 0.5,
    }


def test_shadow_overflow_and_underflow():
    d = torch.tensor([1000.0, 701.0, 701.0])
    result = logprob_ulp_metrics(d, torch.zeros_like(d), d.isfinite(), tis_cap=3)
    assert "sequence" not in result
    assert result["reason"] == "nonfinite_ratio"
    assert result["ess"] == {"ess": 2.0, "fraction": 2 / 3, "finite_only": True}
    assert result["tis_shadow"]["nonfinite_input_count"] == 1
    assert result["tis_shadow"]["mean_weight"] == 3.0
    assert result["tis_shadow"]["ess_after_clip"] == 3.0
    assert result["tis_shadow"]["ess_fraction_after_clip"] == 1.0
    json.dumps(result, allow_nan=False)
    for gap in (1000.0, -1000.0):
        result = logprob_ulp_metrics(torch.full_like(d, gap), torch.zeros_like(d), d.isfinite())
        assert result["ess"]["ess"] is None
        assert result["ess"]["reason"]
        json.dumps(result, allow_nan=False)


def test_empty_shadow_optional_sequence():
    x = torch.zeros(2)
    assert "sequence" not in logprob_ulp_metrics(x, x, x.bool(), sequence_ids=None)
    result = logprob_ulp_metrics(x, x, x.bool(), sequence_ids=x.long())
    assert result["ess"]["fraction"] is None
    assert result["tis_shadow"]["clip_fraction"] is None
    assert result["sequence"]["count"] == 0
    assert result["sequence"]["geometric_mask_shadow"]["rejected_fraction"] is None


@pytest.mark.parametrize("cap", [True, "2", 1.0, -2, float("nan"), float("inf")])
def test_invalid_tis_cap(cap):
    x = torch.zeros(2)
    with pytest.raises(ValueError, match="tis_cap"):
        logprob_ulp_metrics(x, x, x.bool(), tis_cap=cap)


@pytest.mark.parametrize("ids", [[1, 2], torch.zeros(2), torch.tensor([1]), torch.tensor([[1, 2]])])
def test_invalid_sequence_ids(ids):
    x = torch.zeros(2)
    with pytest.raises(ValueError, match="sequence_ids"):
        logprob_ulp_metrics(x, x, x.bool(), sequence_ids=ids)


@pytest.mark.parametrize("gap, length", [(0.0, 8), (-1000.0, 8), (1.0, 65537)])
def test_shadow_matches_correction_primitives(gap, length):
    trainer = torch.full((length,), gap, dtype=torch.float32)
    behavior = torch.zeros_like(trainer)
    ids = torch.zeros(length, dtype=torch.int64)
    if length > 8:
        ids[-1] = 1
        trainer[-1] = 0
    mask = torch.ones(length, dtype=torch.bool)
    result = logprob_ulp_metrics(trainer, behavior, mask, sequence_ids=ids)
    weights = trainer.double().exp()
    assert result["ess"]["ess"] == (kish_ess(weights) or None)
    assert result["tis_shadow"]["ess_after_clip"] == (kish_ess(weights.clamp_max(2)) or None)
    _, stats = compute_geometric_sequence_mask(trainer, behavior, mask, ids)
    shadow = result["sequence"]["geometric_mask_shadow"]
    assert shadow["rejected_count"] == stats["rejected_sequences"]
    assert shadow["rejected_fraction"] == stats["rejected_fraction"]
