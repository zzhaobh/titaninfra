import json
from dataclasses import FrozenInstanceError

import pytest

from titaninfra.rl.spec_decode import SpecDecodeMetrics

_COUNTERS = {
    "num_spec_tokens": 3,
    "num_spec_steps": 4,
    "num_draft_tokens": 11,
    "num_verified_draft_tokens": 9,
    "num_accepted_draft_tokens": 7,
    "acceptance_histogram": [1, 0, 2, 1],
}


def test_round_trip_ignores_derived_fields():
    metrics = SpecDecodeMetrics.from_payload(
        {
            **_COUNTERS,
            "draft_acceptance_rate": 0.7,
            "mean_acceptance_length": 2.75,
            "accepted_per_step": [0, 2, 2, 3],
        }
    )

    assert metrics.acceptance_histogram == (1, 0, 2, 1)
    assert metrics.to_dict() == _COUNTERS
    assert SpecDecodeMetrics.from_payload(json.loads(json.dumps(metrics.to_dict()))) == metrics
    with pytest.raises(FrozenInstanceError):
        metrics.num_spec_steps = 0


@pytest.mark.parametrize(("steps", "drafted", "verified"), [(0, 0, 0), (2, 6, 6)])
def test_zero_acceptance(steps, drafted, verified):
    payload = {
        "num_spec_tokens": 3,
        "num_spec_steps": steps,
        "num_draft_tokens": drafted,
        "num_verified_draft_tokens": verified,
        "num_accepted_draft_tokens": 0,
        "acceptance_histogram": [steps, 0, 0, 0],
    }

    assert SpecDecodeMetrics.from_payload(payload).to_dict() == payload


@pytest.mark.parametrize("include_null", [True, False])
def test_unknown_verified_count_stays_unknown(include_null):
    payload = dict(_COUNTERS)
    if include_null:
        payload["num_verified_draft_tokens"] = None
    else:
        del payload["num_verified_draft_tokens"]

    metrics = SpecDecodeMetrics.from_payload(payload)
    assert metrics.num_verified_draft_tokens is None
    assert metrics.to_dict()["num_verified_draft_tokens"] is None
    with pytest.raises(ValueError, match="accepted draft tokens"):
        SpecDecodeMetrics.from_payload({**payload, "num_draft_tokens": 6})


@pytest.mark.parametrize("field", [key for key in _COUNTERS if key != "num_verified_draft_tokens"])
def test_required_fields(field):
    payload = dict(_COUNTERS)
    del payload[field]

    with pytest.raises(ValueError, match=field):
        SpecDecodeMetrics.from_payload(payload)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("num_spec_tokens", True, "num_spec_tokens"),
        ("num_spec_steps", -1, "num_spec_steps"),
        ("num_draft_tokens", 11.0, "num_draft_tokens"),
        ("num_verified_draft_tokens", "9", "num_verified_draft_tokens"),
        ("num_accepted_draft_tokens", None, "num_accepted_draft_tokens"),
        ("acceptance_histogram", "1021", "must be an array"),
        ("acceptance_histogram", [True, 0, 2, 1], "nonnegative integer"),
        ("acceptance_histogram", [1, -1, 3, 1], "nonnegative integer"),
        ("acceptance_histogram", [1, 0, 2], "bins"),
        ("acceptance_histogram", [2, 0, 2, 1], "sum to num_spec_steps"),
        ("acceptance_histogram", [1, 1, 1, 1], "weighted sum"),
        ("num_verified_draft_tokens", 6, "verified draft tokens"),
        ("num_verified_draft_tokens", 12, "verified draft tokens"),
        ("num_draft_tokens", 13, "num_spec_tokens"),
    ],
)
def test_invalid_counters(field, value, reason):
    with pytest.raises(ValueError, match=reason):
        SpecDecodeMetrics.from_payload({**_COUNTERS, field: value})
