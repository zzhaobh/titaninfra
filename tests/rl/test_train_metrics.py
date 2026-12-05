"""Contract tests for ``titaninfra.rl.diagnostics.train_metrics`` (pure conversion helpers).

The trainer service builds its per-step manifest through these helpers; this
file pins the conversion contract itself, independent of any engine fake:

* ``coerce_scalar`` — tensor/number -> JSON-safe python scalar; non-finite
  (nan/±inf) becomes ``None`` (never silently 0); non-scalar input raises
  ``TypeError`` (fail loud, never drop a metric silently).
* ``combine_microbatch_scalars`` — combines upstream
  ``ForwardBackwardResult.loss_metrics`` (one list of dicts per microbatch
  group, one dict per microbatch) with the upstream
  ``combine_microbatch_metrics`` key rules: ``/max`` keys take the MAX,
  ``/mean``/``_mean``/``/frac``/``_frac`` keys SUM their pre-normalized
  shares, and keys with no recognized suffix keep their ordered
  per-microbatch values (returned, never masquerading as one global
  scalar). A key with ANY non-finite observation aggregates to ``None``
  and is reported in the returned non-finite key list.
* ``sum_token_count`` — safely reduces a batch token counter (int or
  tensor) to a python int; anything that is not a usable count yields
  ``None`` so the caller omits the statistic instead of inventing it.
"""

from __future__ import annotations

import json

import pytest
import torch

from titaninfra.rl.diagnostics.train_metrics import (
    NONFINITE_KEYS_METRIC,
    PER_MICROBATCH_KEYS_METRIC,
    PRENORMALIZED_KEYS_METRIC,
    coerce_scalar,
    combine_microbatch_scalars,
    combine_rank_metrics,
    sum_token_count,
)

# ---------------------------------------------------------------------------
# coerce_scalar
# ---------------------------------------------------------------------------


def test_coerce_scalar_converts_numbers_and_tensors():
    assert coerce_scalar(3) == 3
    assert isinstance(coerce_scalar(3), int)
    assert coerce_scalar(2.5) == 2.5
    assert coerce_scalar(True) == 1  # bools are numeric flags, never JSON booleans here
    assert coerce_scalar(False) == 0
    assert coerce_scalar(torch.tensor(2.5)) == 2.5
    assert coerce_scalar(torch.tensor(7)) == 7


def test_coerce_scalar_nonfinite_is_none_not_zero():
    assert coerce_scalar(float("nan")) is None
    assert coerce_scalar(float("inf")) is None
    assert coerce_scalar(float("-inf")) is None
    assert coerce_scalar(torch.tensor(float("nan"))) is None
    assert coerce_scalar(torch.tensor(float("inf"))) is None


def test_coerce_scalar_rejects_non_scalars_loudly():
    for bad in ("1.0", None, object(), [1.0], (1.0,), {"a": 1}):
        with pytest.raises(TypeError):
            coerce_scalar(bad)
    with pytest.raises(TypeError):
        coerce_scalar(torch.tensor([1.0, 2.0]))  # multi-element tensor is not a scalar


def test_coerced_values_are_json_safe():
    payload = [coerce_scalar(1.5), coerce_scalar(float("nan")), coerce_scalar(3)]
    assert json.dumps(payload) == '[1.5, null, 3]'


# ---------------------------------------------------------------------------
# combine_microbatch_scalars: upstream combine_microbatch_metrics key rules
# ---------------------------------------------------------------------------


def test_combine_sums_prenormalized_mean_and_frac_keys_across_microbatches():
    loss_metrics = [
        [{"loss/mean": torch.tensor(0.5), "loss/ratio_clipped_frac": 0.1}],
        [{"loss/mean": torch.tensor(0.25), "loss/ratio_clipped_frac": 0.2}],
        [{"loss/ratio_mean": 2.0}],  # _mean suffix shares the same rule
    ]
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(loss_metrics)
    # Upstream semantics: pre-normalized shares SUM within the rank (the
    # controller's cross-rank reduction consumes rank-level sums, not means).
    assert combined == pytest.approx(
        {"loss/mean": 0.75, "loss/ratio_clipped_frac": 0.3, "loss/ratio_mean": 2.0}
    )
    assert nonfinite == []
    assert per_microbatch == []


def test_combine_max_keys_take_the_max_never_the_mean():
    loss_metrics = [
        [{"bit_wise/logprob_diff/max": torch.tensor(0.7), "x/max": 3.0}],
        [{"bit_wise/logprob_diff/max": torch.tensor(0.2), "x/max": 5.0}],
    ]
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(loss_metrics)
    assert combined == pytest.approx({"bit_wise/logprob_diff/max": 0.7, "x/max": 5.0})
    assert nonfinite == []
    assert per_microbatch == []


def test_combine_unknown_suffix_keys_keep_every_per_microbatch_value():
    """Keys with no recognized suffix never masquerade as a global scalar:
    the manifest carries the ordered per-microbatch values and lists the key
    explicitly."""
    loss_metrics = [
        [{"reward/std": 0.4, "timing/forward_s": 1.5}],
        [{"reward/std": 0.8, "timing/forward_s": 2.5}],
    ]
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(loss_metrics)
    assert combined == {"reward/std": [0.4, 0.8], "timing/forward_s": [1.5, 2.5]}
    assert nonfinite == []
    assert per_microbatch == ["reward/std", "timing/forward_s"]
    json.dumps(combined)  # lists are JSON-safe


def test_combine_unknown_single_occurrence_still_reports_per_microbatch():
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(
        [[{"some/local_stat": 1.0}]]
    )
    assert combined == {"some/local_stat": [1.0]}
    assert per_microbatch == ["some/local_stat"]
    assert nonfinite == []


def test_combine_rules_apply_across_microbatch_groups():
    loss_metrics = [
        [{"loss/mean": 0.5, "bit_wise/logprob_diff/max": 0.1}],
        [{"loss/mean": 0.5}],
        [{"loss/mean": 1.0, "bit_wise/logprob_diff/max": 0.9}],
    ]
    combined, _, _ = combine_microbatch_scalars(loss_metrics)
    assert combined == pytest.approx({"loss/mean": 2.0, "bit_wise/logprob_diff/max": 0.9})


def test_combine_any_nonfinite_observation_contaminates_the_key():
    loss_metrics = [
        [{"loss/mean": torch.tensor(float("nan")), "trainer/entropy/mean": 0.5, "y/max": float("inf")}],
        [{"loss/mean": torch.tensor(1.0), "trainer/entropy/mean": 0.7, "y/max": 2.0}],
    ]
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(loss_metrics)
    # No fabricated partial aggregate over the finite observations; the finite
    # keys combine normally.
    assert combined["loss/mean"] is None
    assert combined["trainer/entropy/mean"] == 1.2  # finite shares still sum
    assert combined["y/max"] is None
    assert nonfinite == ["loss/mean", "y/max"]
    assert per_microbatch == []


def test_combine_unknown_key_with_nonfinite_becomes_null_and_is_listed_in_both():
    combined, nonfinite, per_microbatch = combine_microbatch_scalars(
        [[{"some/local_stat": float("nan")}, {"some/local_stat": 1.0}]]
    )
    assert combined == {"some/local_stat": None}
    assert nonfinite == ["some/local_stat"]
    assert per_microbatch == ["some/local_stat"]


def test_combine_empty_input():
    assert combine_microbatch_scalars([]) == ({}, [], [])
    assert combine_microbatch_scalars([[], []]) == ({}, [], [])


def test_combine_rejects_non_scalar_metric_loudly():
    with pytest.raises(TypeError):
        combine_microbatch_scalars([[{"loss/mean": object()}]])


def test_reserved_manifest_key_names_are_distinct():
    assert NONFINITE_KEYS_METRIC != PER_MICROBATCH_KEYS_METRIC


# ---------------------------------------------------------------------------
# sum_token_count
# ---------------------------------------------------------------------------


def test_sum_token_count_accepts_ints_and_tensors():
    assert sum_token_count(12) == 12
    assert sum_token_count(torch.tensor(12)) == 12
    assert sum_token_count(torch.tensor([3, 5])) == 8  # per-objective counts sum
    assert sum_token_count(torch.tensor([3.0, 5.0])) == 8




def test_combine_rank_metrics_aggregates_only_known_suffixes_and_keeps_raw_ranks():
    ranks = [
        {
            "loss/mean": 0.25,
            "loss/ratio_clipped_frac": 0.1,
            "bit_wise/logprob_diff/max": 0.2,
            "lr/group0": 2e-6,
            "grad_norm": 3.0,
            "nonfinite_keys": [],
            "per_microbatch_keys": ["local/a"],
            "prenormalized_metric_keys": [
                "loss/mean",
                "loss/ratio_clipped_frac",
                "bit_wise/logprob_diff/max",
            ],
            "local/a": [1.0],
        },
        {
            "loss/mean": 0.5,
            "loss/ratio_clipped_frac": 0.2,
            "bit_wise/logprob_diff/max": 0.7,
            "lr/group0": 2e-6,
            "grad_norm": 4.0,
            "nonfinite_keys": [],
            "per_microbatch_keys": ["local/a"],
            "prenormalized_metric_keys": [
                "loss/mean",
                "loss/ratio_clipped_frac",
                "bit_wise/logprob_diff/max",
            ],
            "local/a": [2.0],
        },
    ]

    combined = combine_rank_metrics(ranks)

    assert combined["loss/mean"] == pytest.approx(0.75)
    assert combined["loss/ratio_clipped_frac"] == pytest.approx(0.3)
    assert combined["bit_wise/logprob_diff/max"] == pytest.approx(0.7)
    assert combined["lr/group0"] == [2e-6, 2e-6]
    assert combined["grad_norm"] == [3.0, 4.0]
    assert combined["local/a"] == [[1.0], [2.0]]
    assert combined["per_rank"] == ranks
    assert combined["rank_local_keys"] == []
    assert combined["nonfinite_keys"] == []
    assert combined["per_microbatch_keys"] == ["local/a"]


def test_combine_rank_metrics_propagates_nonfinite_and_missing_rank_evidence():
    ranks = [
        {"loss/mean": 0.25, "prenormalized_metric_keys": ["loss/mean"], "local": 1.0, "nonfinite_keys": ["x/max"]},
        {"loss/mean": None, "prenormalized_metric_keys": ["loss/mean"], "nonfinite_keys": []},
    ]

    combined = combine_rank_metrics(ranks)

    assert combined["loss/mean"] is None
    assert combined["local"] == [1.0]
    assert combined["rank_local_keys"] == ["local"]
    assert combined["nonfinite_keys"] == ["loss/mean", "x/max"]
    assert combined["per_rank"] == ranks


def test_combine_rank_metrics_does_not_sum_actual_batch_fractions():
    ranks = [
        {
            "loss/mean": 0.25,
            "train_batch/padding_frac": 0.2,
            "loss/generator_logprob_nan_frac": 0.0,
            "prenormalized_metric_keys": ["loss/mean"],
        },
        {
            "loss/mean": 0.5,
            "train_batch/padding_frac": 0.4,
            "loss/generator_logprob_nan_frac": 0.5,
            "prenormalized_metric_keys": ["loss/mean"],
        },
    ]

    combined = combine_rank_metrics(ranks)

    assert combined["loss/mean"] == pytest.approx(0.75)
    assert combined["train_batch/padding_frac"] == [0.2, 0.4]
    assert combined["loss/generator_logprob_nan_frac"] == [0.0, 0.5]
    assert combined[PRENORMALIZED_KEYS_METRIC] == ["loss/mean"]


def test_combine_rank_metrics_rejects_empty_input_and_reserved_collision():
    with pytest.raises(ValueError, match="non-empty"):
        combine_rank_metrics([])
    with pytest.raises(ValueError, match="reserved"):
        combine_rank_metrics([{"per_rank": "not an upstream aggregate"}])
