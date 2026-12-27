"""Regression cases for the amount by which valid action gaps exceed 0.1."""

import math

import pytest

from titaninfra.rl.diagnostics.metrics_projection import logprob_ulp_scalars

_COUNT = "train/logprob_over_0_1_count"
_FRACTION = "train/logprob_over_0_1_fraction"
_MEAN = "train/logprob_over_0_1_excess_mean"
_MAX = "train/logprob_over_0_1_excess_max"


def _rank(tokens, over, excess, maximum):
    return {
        "count": tokens,
        "abs_diff": {"over_0_1_count": over, "over_0_1_excess_sum": excess, "max": maximum},
    }


def test_pool_excess_over_violations_only():
    ranks = [_rank(1, 1, 0.4, 0.5), {"count": 0}, _rank(9, 2, 0.3, 0.3)]
    out = logprob_ulp_scalars(ranks)
    assert out[_COUNT] == 3
    assert out[_FRACTION] == pytest.approx(3 / 10)
    assert out[_MEAN] == pytest.approx(0.7 / 3)
    assert out[_MAX] == pytest.approx(0.4)


def test_zero_excess_requires_observed_tokens():
    out = logprob_ulp_scalars([_rank(4, 0, 0.0, 0.1), {"count": 0}])
    assert out[_COUNT] == out[_FRACTION] == out[_MEAN] == out[_MAX] == 0
    empty = logprob_ulp_scalars([{"count": 0}])
    assert {_COUNT, _FRACTION, _MEAN, _MAX}.isdisjoint(empty)


def test_legacy_rank_without_sum_keeps_derivable_tail_only():
    legacy = {"count": 2, "abs_diff": {"over_0_1_count": 1, "max": 0.6}}
    out = logprob_ulp_scalars([legacy, _rank(3, 1, 0.2, 0.3)])
    assert out[_COUNT] == 2
    assert out[_FRACTION] == pytest.approx(0.4)
    assert out[_MAX] == pytest.approx(0.5)
    assert _MEAN not in out


@pytest.mark.parametrize("bad", [None, -1, 1.0, True, 2, math.nan, math.inf])
def test_bad_local_count_cannot_hide_in_the_global_denominator(bad):
    rank = _rank(1, bad, 0.4, 0.5)
    if bad is None:
        del rank["abs_diff"]["over_0_1_count"]
    out = logprob_ulp_scalars([_rank(9, 0, 0.0, 0.01), rank])
    assert {_COUNT, _FRACTION, _MEAN, _MAX}.isdisjoint(out)
    assert out["train/logprob_abs_diff_max"] == 0.5


@pytest.mark.parametrize("bad", [-0.01, math.nan, math.inf])
def test_invalid_excess_sum_does_not_poison_other_fields(bad):
    out = logprob_ulp_scalars([_rank(2, 1, bad, 0.5)])
    assert _MEAN not in out
    assert out[_MAX] == pytest.approx(0.4)
    assert out[_COUNT] == 1
    assert out[_FRACTION] == 0.5


def test_sum_uses_fp64_absolute_gaps_after_masking():
    import torch

    from titaninfra.rl.diagnostics.logprob_ulp import logprob_ulp_metrics

    trainer = torch.tensor([-0.25, -1.0, -0.0625, -100.0, math.nan], dtype=torch.float32)
    behavior = torch.tensor([-0.75, -0.75, 0.0, 0.0, math.inf], dtype=torch.float32)
    mask = torch.tensor([True, True, True, False, False])
    row = logprob_ulp_metrics(trainer, behavior, mask)
    assert row["count"] == 3
    assert row["abs_diff"]["over_0_1_count"] == 2
    assert row["abs_diff"]["over_0_1_excess_sum"] == pytest.approx(0.55, abs=1e-15)
    mask[4] = True
    with pytest.raises(ValueError, match="non-finite"):
        logprob_ulp_metrics(trainer, behavior, mask)


def test_threshold_comparison_uses_observed_fp32_values_in_fp64():
    import torch

    from titaninfra.rl.diagnostics.logprob_ulp import logprob_ulp_metrics

    # The nearest FP32 value lies just above the FP64 cutoff.
    trainer = torch.tensor([-0.1, -0.0625], dtype=torch.float32)
    behavior = torch.zeros_like(trainer)
    mask = torch.tensor([True, True])
    tail = logprob_ulp_metrics(trainer, behavior, mask)["abs_diff"]
    assert tail["over_0_1_count"] == 1
    assert tail["over_0_1_excess_sum"] == abs(trainer[0].item()) - 0.1

    mask[0] = False
    clean = logprob_ulp_metrics(trainer, behavior, mask)
    assert clean["abs_diff"]["over_0_1_count"] == 0
    assert clean["abs_diff"]["over_0_1_excess_sum"] == 0
    empty = logprob_ulp_metrics(trainer, behavior, torch.zeros_like(mask))
    scalars = logprob_ulp_scalars([clean, empty])
    assert scalars[_MEAN] == scalars[_MAX] == 0


@pytest.mark.parametrize("bad", [None, math.nan, math.inf])
def test_missing_or_nonfinite_maximum_cannot_be_replaced_by_other_rank(bad):
    out = logprob_ulp_scalars([_rank(1, 1, 0.1, 0.2), _rank(3, 2, 0.5, bad)])
    assert _MAX not in out
    assert out[_COUNT] == 3
    assert out[_FRACTION] == 0.75
