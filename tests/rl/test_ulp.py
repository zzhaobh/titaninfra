"""Tests for ``titaninfra.rl.weights.ulp`` — bounded ULP monitoring of bf16 weight publishes.

Executable contract for the reusable precision-loss monitor behind the observed
production symptom: fp32 master weights move 87-98% of elements per optimizer
step, while the RN-bf16 publish payload moves only 0.02-0.14%. The pure
functions here pin:

* the bf16 ULP grid (zero, normal, subnormal, non-finite rejection);
* deterministic, bounded per-tensor sampling (same key/shape -> same indices
  across publishes, index memory truly O(sample_size) — never a full
  permutation of the tensor); indices are CPU int64;
* the elementwise/aggregate metrics computed between two consecutive publishes
  (changed fractions, stuck fraction, ULP-normalized master movement,
  sub-half-ULP fraction, capture ratio, current master/served lag);
* JSON-safe output with explicit reasons — a missing/unusable baseline is
  ``None`` plus a reason string, never a silent zero;
* loud failure semantics: a non-finite sampled value or a sampling failure
  raises before the tensor is yielded and the caller aborts the pass. This is
  a *sample-level* finite gate, not a full-tensor one.
"""

from __future__ import annotations

import json

import pytest
import torch

from titaninfra.rl.weights.ulp import (
    UlpPublishMonitor,
    bf16_ulp,
    compute_current_lag_ulp,
    compute_ulp_metrics,
    sample_weight_indices,
)

# ---------------------------------------------------------------------------
# bf16 ULP grid anchors
# ---------------------------------------------------------------------------


def test_ulp_of_one_is_two_to_minus_seven():
    """Anchor: the bf16 spacing at 1.0 (binade [1, 2), 7 mantissa bits)."""
    assert bf16_ulp(1.0) == 2.0**-7


def test_ulp_binade_boundaries():
    assert bf16_ulp(2.0) == 2.0**-6
    assert bf16_ulp(0.5) == 2.0**-8
    # Just below the 2.0 boundary still sits in the [1, 2) binade.
    assert bf16_ulp(1.9999999) == 2.0**-7


def test_ulp_of_zero_and_signed_zero_is_min_subnormal():
    assert bf16_ulp(0.0) == 2.0**-133
    assert bf16_ulp(-0.0) == 2.0**-133


def test_ulp_subnormals_use_the_fixed_subnormal_quantum():
    assert bf16_ulp(2.0**-130) == 2.0**-133
    # Largest subnormal (127 * 2^-133) and smallest normal share the quantum.
    assert bf16_ulp(127 * 2.0**-133) == 2.0**-133
    assert bf16_ulp(2.0**-126) == 2.0**-133


def test_ulp_sign_is_irrelevant():
    assert bf16_ulp(-1.0) == 2.0**-7
    assert bf16_ulp(-2.0**-130) == 2.0**-133


def test_ulp_rejects_non_finite():
    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="finite"):
            bf16_ulp(bad)


def test_ulp_rejects_non_real_input():
    with pytest.raises(ValueError):
        bf16_ulp("1.0")


# ---------------------------------------------------------------------------
# Deterministic bounded sampling
# ---------------------------------------------------------------------------


def test_sampling_full_coverage_when_numel_within_budget():
    indices = sample_weight_indices("some.key", (5,), 5, 1024)
    assert indices.dtype == torch.int64
    assert indices.tolist() == [0, 1, 2, 3, 4]


def test_sampling_is_deterministic_for_same_key_shape_numel():
    shape = (32, 8)
    first = sample_weight_indices("model.norm.weight", shape, 256, 64)
    second = sample_weight_indices("model.norm.weight", shape, 256, 64)
    assert torch.equal(first, second)
    assert first.numel() == 64
    assert first.unique().numel() == 64, "sampling is without replacement"
    assert int(first.min()) >= 0 and int(first.max()) < 256


def test_sampling_scales_with_budget_and_stays_distinct_across_keys():
    shape = (64, 64)
    numel = 64 * 64
    small = sample_weight_indices("a.key", shape, numel, 16)
    large = sample_weight_indices("a.key", shape, numel, 128)
    assert small.numel() == 16
    assert large.numel() == 128
    assert set(small.tolist()) <= set(large.tolist()), (
        "nested budgets must agree: a larger sample is a superset-compatible redraw"
    )


def test_sampling_rejects_invalid_budget():
    for bad in (0, -1, True, 1.5, "64", None):
        with pytest.raises(ValueError, match="sample_size"):
            sample_weight_indices("k", (4,), 4, bad)


def test_sampling_never_calls_randperm(monkeypatch):
    """The index set must be O(sample_size): a full ``torch.randperm(numel)``
    allocates a numel-sized permutation (8 bytes/element) regardless of the
    budget — forbidden for lm-head-sized tensors."""

    def _forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("torch.randperm allocates a full permutation; use the O(sample) stride scheme")

    monkeypatch.setattr(torch, "randperm", _forbidden)
    indices = sample_weight_indices("model.norm.weight", (1000,), 1000, 64)
    assert indices.dtype == torch.int64
    assert indices.numel() == 64
    assert indices.unique().numel() == 64
    assert int(indices.min()) >= 0 and int(indices.max()) < 1000


def test_sampling_handles_huge_numel_in_bounded_memory(monkeypatch):
    """A numel in the billions must yield exactly sample_size indices without
    materializing anything numel-sized (a randperm here would be ~8 GB)."""
    numel = 10**9 + 7  # prime, far beyond int32

    def _forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("torch.randperm allocates a full permutation; use the O(sample) stride scheme")

    monkeypatch.setattr(torch, "randperm", _forbidden)
    indices = sample_weight_indices("lm_head.weight", (numel,), numel, 128)
    assert indices.dtype == torch.int64
    assert indices.numel() == 128
    assert int(indices.min()) >= 0 and int(indices.max()) < numel
    assert indices.unique().numel() == 128, "stride must be coprime with numel: no collisions"


def test_sampling_disperses_across_keys(monkeypatch):
    def _forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("torch.randperm allocates a full permutation; use the O(sample) stride scheme")

    monkeypatch.setattr(torch, "randperm", _forbidden)
    shape = (4096, 4096)
    numel = 4096 * 4096
    first = sample_weight_indices("a.key", shape, numel, 256)
    second = sample_weight_indices("b.key", shape, numel, 256)
    assert first.unique().numel() == 256 and second.unique().numel() == 256
    assert not torch.equal(first, second)
    overlap = len(set(first.tolist()) & set(second.tolist()))
    assert overlap < 256, "independent keys must not sample the same element set"


# ---------------------------------------------------------------------------
# compute_ulp_metrics: anchors and validation
# ---------------------------------------------------------------------------


def _require_finite_json(payload: object) -> None:
    json.dumps(payload)  # raises if any value is not JSON-safe


def test_tiny_master_update_below_half_ulp_is_stuck_on_the_wire():
    """Anchor: 1.0 + 1e-6 moves in fp32 master but RN-bf16 serves 1.0 again."""
    prev_master = torch.tensor([1.0], dtype=torch.float32)
    curr_master = torch.tensor([1.0 + 1e-6], dtype=torch.float32)
    one = torch.tensor([1.0], dtype=torch.bfloat16)
    result = compute_ulp_metrics(prev_master, curr_master, one, one.clone())

    assert result["fractions"]["master_changed_fraction"] == 1.0
    assert result["fractions"]["served_changed_fraction"] == 0.0
    assert result["fractions"]["stuck_fraction"] == 1.0
    assert result["capture_ratio"] == 0.0
    assert result["fractions"]["sub_half_ulp_fraction"] == 1.0
    # |delta| as actually represented in fp32, over ULP(1.0) = 2^-7.
    expected_ratio = float(curr_master[0] - prev_master[0]) / 2.0**-7
    assert result["master_delta_over_ulp"]["mean"] == pytest.approx(expected_ratio)
    assert result["master_delta_over_ulp"]["p50"] == pytest.approx(expected_ratio)
    assert result["master_delta_over_ulp"]["p90"] == pytest.approx(expected_ratio)
    assert result["master_delta_over_ulp"]["max"] == pytest.approx(expected_ratio)
    # Current master 1.000001 vs served 1.0: one sub-half-ULP step behind.
    assert result["lag"]["ulp_mean"] == pytest.approx(expected_ratio)
    assert result["lag"]["ulp_max"] == pytest.approx(expected_ratio)
    assert result["reason"] is None
    _require_finite_json(result)


def test_cross_boundary_update_is_captured_by_the_served_payload():
    """Anchor: a full ULP step from 0 crosses the boundary; capture_ratio > 0."""
    prev_master = torch.tensor([0.0], dtype=torch.float32)
    curr_master = torch.tensor([2.0**-7], dtype=torch.float32)
    prev_served = torch.tensor([0.0], dtype=torch.bfloat16)
    curr_served = torch.tensor([2.0**-7], dtype=torch.bfloat16)
    result = compute_ulp_metrics(prev_master, curr_master, prev_served, curr_served)

    assert result["capture_ratio"] == pytest.approx(1.0)
    assert result["fractions"]["stuck_fraction"] == 0.0
    assert result["lag"]["ulp_mean"] == 0.0
    _require_finite_json(result)


def test_zero_update_has_no_division_by_zero():
    prev_master = torch.tensor([1.0, 2.0], dtype=torch.float32)
    curr_master = prev_master.clone()
    served = prev_master.to(torch.bfloat16)
    result = compute_ulp_metrics(prev_master, curr_master, served, served.clone())

    assert result["fractions"]["master_changed_fraction"] == 0.0
    assert result["fractions"]["served_changed_fraction"] == 0.0
    assert result["fractions"]["stuck_fraction"] == 0.0
    assert result["capture_ratio"] is None
    assert result["master_delta_over_ulp"]["mean"] is None
    assert result["fractions"]["sub_half_ulp_fraction"] is None
    assert result["sums"]["abs_master_delta"] == 0.0
    assert result["lag"]["ulp_mean"] == 0.0
    assert result["reason"] == "no_master_change"
    _require_finite_json(result)


def test_quantiles_and_mean_over_known_ratios():
    prev_master = torch.ones(4, dtype=torch.float32)
    steps = torch.tensor([1.0, 2.0, 3.0, 4.0]) * 2.0**-7
    curr_master = prev_master + steps
    served = torch.stack([prev_master, curr_master]).to(torch.bfloat16)
    result = compute_ulp_metrics(
        prev_master, curr_master, served[0].clone(), served[1].clone()
    )

    stats = result["master_delta_over_ulp"]
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["p50"] == pytest.approx(2.5)
    assert stats["p90"] == pytest.approx(3.7)
    assert stats["max"] == pytest.approx(4.0)
    assert result["capture_ratio"] == pytest.approx(1.0)


def test_shape_mismatch_fails_loud():
    prev_master = torch.ones(2, dtype=torch.float32)
    curr_master = torch.ones(3, dtype=torch.float32)
    served2 = torch.ones(2, dtype=torch.bfloat16)
    served3 = torch.ones(3, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shape"):
        compute_ulp_metrics(prev_master, curr_master, served2, served3)
    with pytest.raises(ValueError, match="shape"):
        compute_ulp_metrics(prev_master, prev_master.clone(), served2, served3)


def test_dtype_mismatch_fails_loud():
    master = torch.ones(2, dtype=torch.float32)
    served = torch.ones(2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="dtype"):
        compute_ulp_metrics(master.to(torch.float64), master.clone(), served, served.clone())
    with pytest.raises(ValueError, match="dtype"):
        compute_ulp_metrics(master, master.clone(), served.to(torch.float32), served.clone())


def test_non_finite_inputs_fail_loud_instead_of_becoming_zero():
    master = torch.tensor([1.0, float("inf")], dtype=torch.float32)
    served = torch.tensor([1.0, 1.0], dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="finite"):
        compute_ulp_metrics(master, master.clone(), served, served.clone())
    bad_served = torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="finite"):
        compute_ulp_metrics(
            torch.ones(2), torch.ones(2), bad_served, bad_served.clone()
        )


# ---------------------------------------------------------------------------
# compute_current_lag_ulp
# ---------------------------------------------------------------------------


def test_current_lag_is_zero_when_served_is_the_rounding_of_master():
    master = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float32)
    served = master.to(torch.bfloat16)
    result = compute_current_lag_ulp(master, served)
    assert result == {"ulp_mean": 0.0, "ulp_max": 0.0, "reason": None}
    _require_finite_json(result)


def test_current_lag_uses_master_side_ulp_grid():
    # Master half a ULP above the served value.
    master = torch.tensor([1.0 + 2.0**-8], dtype=torch.float32)
    served = torch.tensor([1.0], dtype=torch.bfloat16)
    result = compute_current_lag_ulp(master, served)
    assert result["ulp_mean"] == pytest.approx(0.5)
    assert result["ulp_max"] == pytest.approx(0.5)

    # One subnormal quantum away from an exact-zero master: exactly 1 ULP(0).
    master = torch.tensor([2.0**-133], dtype=torch.float32)
    served = torch.tensor([0.0], dtype=torch.bfloat16)
    result = compute_current_lag_ulp(master, served)
    assert result["ulp_mean"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# UlpPublishMonitor: pass lifecycle, bounded memory, consume semantics
# ---------------------------------------------------------------------------


def _observe(monitor: UlpPublishMonitor, master: torch.Tensor, served: torch.Tensor) -> None:
    monitor.observe("k", tuple(master.shape), master, served)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_component_matches_individual_lag_and_delta(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    batch = UlpPublishMonitor(5)
    reference = UlpPublishMonitor(5)
    for offset in (0.0, 2**-9):
        batch.begin_pass()
        reference.begin_pass()
        entries = []
        for key, size in (("small", 3), ("sampled", 19)):
            master = torch.arange(1, size + 1, dtype=torch.float32) + offset
            served = master.bfloat16()
            reference.observe(key, tuple(master.shape), master, served)
            entries.append((key, tuple(master.shape), master.to(device), served.to(device)))
        batch.observe_component(entries)
        metrics = batch.finish_pass()
        assert metrics == reference.finish_pass()
        _require_finite_json(metrics)


def test_monitor_first_pass_is_baseline_only_then_tracks_deltas():
    monitor = UlpPublishMonitor(4)
    master_v1 = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    served_v1 = master_v1.to(torch.bfloat16)

    monitor.begin_pass()
    _observe(monitor, master_v1, served_v1)
    first = monitor.finish_pass()

    assert first["version"] == 1
    tensor = first["tensors"][0]
    assert tensor["delta"]["reason"] == "first_publish_baseline"
    assert tensor["delta"]["capture_ratio"] is None
    assert tensor["lag"]["reason"] is None
    assert tensor["lag"]["ulp_mean"] == 0.0
    assert first["delta"]["reason"] == "first_publish_baseline"
    _require_finite_json(first)

    master_v2 = master_v1 + torch.tensor([1e-6, 1e-6, 1e-6, 2.0**-7])
    served_v2 = master_v2.to(torch.bfloat16)
    monitor.begin_pass()
    _observe(monitor, master_v2, served_v2)
    second = monitor.finish_pass()

    assert second["version"] == 2
    tensor = second["tensors"][0]
    assert tensor["delta"]["reason"] is None
    assert second["delta"]["fractions"]["master_changed_fraction"] == 1.0
    assert second["delta"]["fractions"]["served_changed_fraction"] == pytest.approx(0.25)
    assert second["delta"]["fractions"]["stuck_fraction"] == pytest.approx(0.75)
    assert 0.0 < second["delta"]["capture_ratio"] < 1.0
    assert second["delta"]["counts"]["master_changed"] == 4
    _require_finite_json(second)


def test_monitor_aborted_pass_leaves_no_metrics():
    monitor = UlpPublishMonitor(4)
    monitor.begin_pass()
    _observe(monitor, torch.ones(4), torch.ones(4, dtype=torch.bfloat16))
    monitor.abort_pass()
    monitor.begin_pass()
    _observe(monitor, torch.ones(4) * 2, torch.ones(4, dtype=torch.bfloat16) * 2)
    first = monitor.finish_pass()
    # The aborted partial pass never became a baseline.
    assert first["tensors"][0]["delta"]["reason"] == "first_publish_baseline"


def test_monitor_retains_only_bounded_samples():
    monitor = UlpPublishMonitor(8)
    big = torch.arange(256, dtype=torch.float32) / 100.0
    monitor.begin_pass()
    _observe(monitor, big, big.to(torch.bfloat16))
    monitor.finish_pass()

    prev = monitor._prev
    assert prev is not None
    stored = prev["k"]
    assert stored.master.numel() == 8
    assert stored.served.numel() == 8
    assert stored.sample_size == 8
    assert stored.sampled is True


def test_monitor_sample_flags_full_coverage_vs_estimate():
    monitor = UlpPublishMonitor(1024)
    small = torch.ones(16, dtype=torch.float32)
    monitor.begin_pass()
    _observe(monitor, small, small.to(torch.bfloat16))
    metrics = monitor.finish_pass()
    tensor = metrics["tensors"][0]
    assert tensor["sample_size"] == 16
    assert tensor["sampled"] is False
    assert metrics["full_coverage_tensors"] == 1
    assert metrics["sampled_tensors"] == 0


def test_monitor_skips_non_bfloat16_served_with_reason():
    monitor = UlpPublishMonitor(4)
    master = torch.ones(4, dtype=torch.float32)
    monitor.begin_pass()
    monitor.observe("k", (4,), master, master.clone())  # served fp32, not bf16
    metrics = monitor.finish_pass()
    tensor = metrics["tensors"][0]
    assert tensor["reason"] == "served_dtype_not_bfloat16"
    assert tensor["delta"]["capture_ratio"] is None
    assert tensor["lag"]["ulp_mean"] is None
    assert metrics["delta"]["reason"] == "no_sampled_tensors"
    assert metrics["lag"]["reason"] == "no_sampled_tensors"


def test_monitor_rejects_non_fp32_master_instead_of_fabricating_zero_lag():
    monitor = UlpPublishMonitor(4)
    master = torch.ones(4, dtype=torch.bfloat16)
    monitor.begin_pass()
    with pytest.raises(ValueError, match="master.*float32"):
        _observe(monitor, master, master.clone())
    monitor.abort_pass()


def test_monitor_non_finite_sample_fails_loud_naming_the_key():
    """A sampled inf/nan means the trained weights are corrupt: the publish
    must fail BEFORE the tensor is yielded, not publish-with-a-reason. This is
    a sample-level gate (sample_size elements), not a full-tensor scan."""
    monitor = UlpPublishMonitor(4)
    bad = torch.tensor([1.0, float("nan"), 1.0, 1.0], dtype=torch.float32)
    monitor.begin_pass()
    with pytest.raises(ValueError, match="model.norm.weight"):
        monitor.observe("model.norm.weight", (4,), bad, torch.ones(4, dtype=torch.bfloat16))
    # The caller owns aborting the pass; nothing was committed.
    monitor.abort_pass()
    assert monitor.consume() is None


def test_monitor_non_finite_served_sample_fails_loud():
    monitor = UlpPublishMonitor(4)
    bad_served = torch.tensor([1.0, float("inf"), 1.0, 1.0], dtype=torch.bfloat16)
    monitor.begin_pass()
    with pytest.raises(ValueError, match="non-finite"):
        monitor.observe("k", (4,), torch.ones(4), bad_served)
    monitor.abort_pass()


def test_monitor_numel_change_resets_delta_for_that_tensor():
    monitor = UlpPublishMonitor(1024)
    v1 = torch.ones(4, dtype=torch.float32)
    monitor.begin_pass()
    monitor.observe("k", (4,), v1, v1.to(torch.bfloat16))
    monitor.finish_pass()

    v2 = torch.ones(6, dtype=torch.float32)
    monitor.begin_pass()
    monitor.observe("k", (6,), v2, v2.to(torch.bfloat16))
    metrics = monitor.finish_pass()
    assert metrics["tensors"][0]["delta"]["reason"] == "numel_changed"
    assert metrics["tensors"][0]["lag"]["reason"] is None


def test_monitor_observe_type_and_shape_errors_fail_loud():
    """Sampling failures raise before the yield instead of degrading to a
    recorded reason — a broken monitor must never silently pass."""
    monitor = UlpPublishMonitor(4)

    class _NotATensor:
        pass

    monitor.begin_pass()
    with pytest.raises(ValueError, match="tensor"):
        monitor.observe("k", (4,), _NotATensor(), torch.ones(4, dtype=torch.bfloat16))
    monitor.abort_pass()
    monitor.begin_pass()
    with pytest.raises(ValueError, match="shape"):
        monitor.observe("k", (4,), torch.ones(4), torch.ones(3, dtype=torch.bfloat16))
    monitor.abort_pass()
    assert monitor.consume() is None


def test_consume_is_one_shot():
    monitor = UlpPublishMonitor(4)
    monitor.begin_pass()
    _observe(monitor, torch.ones(4), torch.ones(4, dtype=torch.bfloat16))
    monitor.finish_pass()
    first = monitor.consume()
    assert first is not None and first["version"] == 1
    assert monitor.consume() is None
