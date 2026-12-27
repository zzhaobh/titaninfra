"""Routine score evidence is token weighted and independent of exact replay."""

import pytest

from titaninfra.diagnostics.score_drift import pool_score_drift, score_drift


def test_rare_small_excess_passes_without_losing_the_tail():
    ranks = [score_drift([0.0] * 98 + [-0.1]), score_drift([0.114415])]
    result = pool_score_drift(ranks)
    assert result["verdict"] == "pass"
    assert result["count"] == 100 and result["different"] == 2
    assert result["mae"] == pytest.approx(0.00214415)
    assert result["over_0_1"] == 1 and result["over_0_1_fraction"] == 0.01
    assert result["mean_excess"] == result["max_excess"] == pytest.approx(0.014415)


def test_excess_weights_only_the_tokens_outside_the_guide():
    result = pool_score_drift([score_drift([]), score_drift([0.15]), score_drift([-0.2, 0.3, 0.0])])
    assert result["verdict"] == "watch"
    assert result["count"] == 4 and result["over_0_1"] == 3
    assert result["mean_excess"] == pytest.approx(0.35 / 3)
    assert result["max_excess"] == pytest.approx(0.2)


def test_mae_and_large_isolated_excess_are_nonblocking_watch_signals():
    assert score_drift([0.101] * 100)["verdict"] == "watch"
    widespread = score_drift([0.11] * 9 + [0.0])
    assert widespread["mae"] < 0.1 and widespread["verdict"] == "watch"
    assert score_drift([0.0] * 999 + [-2.0])["verdict"] == "watch"
    assert score_drift([0.052156] * 20)["verdict"] == "pass"


def test_missing_prefix_is_distinct_from_zero_exceedances():
    empty = pool_score_drift([score_drift([])])
    assert empty["verdict"] == "unavailable"
    assert empty["mae"] is empty["over_0_1_fraction"] is empty["max_excess"] is None
    clean = score_drift([-0.1, 0.0, 0.1])
    assert clean["verdict"] == "pass"
    assert score_drift([0.1] * 3)["verdict"] == "pass"
    assert clean["over_0_1"] == clean["mean_excess"] == clean["max_excess"] == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_action_cannot_be_diluted(bad):
    with pytest.raises(ValueError, match="Nonfinite"):
        score_drift([0.0] * 999 + [bad])
