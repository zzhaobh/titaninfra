"""Replay reward signals from before admission counts were recorded."""

import pytest

from titaninfra.rl.diagnostics.metrics_projection import reward_scalars

_REQUIRED = {
    "positive": 1,
    "score_eligible": 2,
    "scored_eligible": 2,
    "positive_eligible": 1,
    "multi_scored_groups": 1,
    "multi_scored_zero_variance_groups": 0,
    "answer_extraction_observed": 2,
    "answer_extracted": 1,
}


@pytest.mark.parametrize("count", [0, 2])
def test_historical_admission_is_unknown_and_recorded_counts_are_preserved(count):
    historical = reward_scalars({"signals": dict(_REQUIRED)})
    assert "reward/accepted_trajectories" not in historical
    assert historical["reward/positive_eligible_ratio"] == 0.5
    current = reward_scalars({"signals": {**_REQUIRED, "accepted_trajectories": count}})
    assert current == {**historical, "reward/accepted_trajectories": count}


@pytest.mark.parametrize("field", _REQUIRED)
def test_other_reward_signals_still_required_for_historical_logs(field):
    signals = dict(_REQUIRED)
    del signals[field]
    with pytest.raises(KeyError, match=field):
        reward_scalars({"signals": signals})
