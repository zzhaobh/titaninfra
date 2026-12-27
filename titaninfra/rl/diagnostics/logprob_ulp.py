"""ULP-distance between trainer-recomputed and behavior logprobs.

Precision evidence for the RL trainer's logprob path: before recomputed
trainer logprobs feed importance-ratio / PPO-style objectives, measure how
far each *valid* token's recomputed logprob sits from the behavior logprob
the rollout actually sampled with, in fp32 ULPs at the floored behavior magnitude.

Absolute logprob differences around 1e-2 are normal across BF16 kernel graphs
(vLLM PagedAttention/fused sampler vs TorchTitan chunked logprob). Use fp32
ULPs primarily for bitwise determinism checks on identical kernel graphs.
For cross-engine comparisons prefer ``abs_diff``, ``importance_ratio`` tails,
``kl_k3_mean``, ``ess_fraction`` and ``geometric_mask_shadow``.

Numerical semantics (all values JSON-safe; non-finite *selected* tokens are
rejected, never silently coerced to 0):

* ``fp32_ulp(x)`` is the spacing of the fp32 grid at a finite value ``x``:
  ``2^(e-23)`` for ``|x|`` in the normal binade ``[2^e, 2^(e+1))`` and the
  fixed subnormal quantum ``2^-149`` for ``|x| < 2^-126`` (zero included).
  ``1.0`` has ULP ``2^-23``; non-finite values raise.
* ``logprob_ulp_metrics`` compares only the tokens selected by
  ``loss_mask`` (a bool tensor); masked-out entries are never read, so a
  NaN outside the mask is irrelevant — this is not a full-tensor finite
  gate, and no full-vocabulary recompute happens here (the caller passes
  per-token logprobs, not logits).
* per selected token: ``abs_diff = |trainer - behavior|`` and
  ``ulp_distance = abs_diff / fp32_ulp(max(|behavior|, ulp_reference_floor))``.
  ``near_zero_reference_fraction`` measures the share below the floor. Outputs include
  count, abs-diff mean/max, ULP mean/p50/p95/p99/max, ``exact_fraction``
  (abs_diff == 0), ``over_1_ulp_fraction`` (strictly > 1 ULP) and
  ``over_8_ulp_fraction`` (strictly > 8 ULPs) — this ULP section is
  unchanged by the ratio tails below.
* ``kl`` reports the nonnegative, unbiased k3 estimate of KL(behavior || trainer):
  ``expm1(gap) - gap`` for ``gap = trainer - behavior``. Any nonfinite token
  sets ``finite_only`` and suppresses both aggregates.
* the ``importance_ratio`` sub-manifest is
  ``exp(trainer_logprobs - behavior_logprobs)`` over the SAME selected
  tokens (one reduction, so its mean/max/p50/p95/p99 are full-step global
  order statistics, never microbatch-quantile averages). A non-finite ratio
  (exp overflow of a finite logprob gap) is never silently clamped or
  dropped: the manifest reports ``nonfinite_count`` /
  ``nonfinite_fraction``, sets the top-level ``reason`` to
  ``nonfinite_ratio``, leaves mean/max ``None``, and computes the quantiles
  on the finite values only — flagged explicitly by
  ``quantiles_finite_only``. All-finite ratios report
  ``nonfinite_count == 0`` and keep ``reason`` ``None``.
* Raw and TIS-clipped weights report Kish ESS ``sum(w)**2 / sum(w**2)``.
  Only the fractions divide by the full selected token count, including
  when raw ESS uses just the finite positive ratios.
* an empty mask returns ``None`` fields with reason ``empty_mask`` — no
  division by zero.

Main-line integration (not wired here): call with the per-token fp32
``trainer_logprobs`` and ``behavior_logprobs`` (``Completion.behavior_logprobs``
packed to fp32 tensors) plus the bool ``loss_mask`` of the training batch,
and attach the returned manifest to the step diagnostics.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from titaninfra.rl.services.correction import geometric_sequence_stats, kish_ess, token_tis_keep

__all__ = [
    "fp32_ulp",
    "logprob_ulp_metrics",
]

_FP32_MANTISSA_BITS = 23
_FP32_MIN_SUBNORMAL = 2.0**-149
_FP32_MIN_NORMAL = 2.0**-126


def fp32_ulp(x: float) -> float:
    """Spacing of the fp32 grid at a finite value (see module docstring)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"fp32_ulp requires a real number, got {x!r}")
    value = float(x)
    if not math.isfinite(value):
        raise ValueError(f"fp32_ulp requires a finite value, got {value!r}")
    magnitude = abs(value)
    if magnitude < _FP32_MIN_NORMAL:
        return _FP32_MIN_SUBNORMAL
    mantissa, exponent = math.frexp(magnitude)  # |x| = m * 2**e, 0.5 <= m < 1
    return math.ldexp(1.0, exponent - 1 - _FP32_MANTISSA_BITS)


def _fp32_ulp_tensor(values: torch.Tensor) -> torch.Tensor:
    """Elementwise fp32 ULP grid spacing, float64, for finite values."""
    magnitude = values.detach().to(torch.float64).abs()
    _, exponent = torch.frexp(magnitude)  # |x| = m * 2**e, 0.5 <= m < 1
    ulp = torch.exp2((exponent - 1 - _FP32_MANTISSA_BITS).to(torch.float64))
    return torch.where(magnitude < _FP32_MIN_NORMAL, _FP32_MIN_SUBNORMAL, ulp)


def _quantile(sorted_values: torch.Tensor, q: float) -> float:
    """Deterministic linear-interpolation quantile of a 1-D sorted tensor."""
    count = sorted_values.numel()
    if count == 1:
        return float(sorted_values[0])
    position = q * (count - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, count - 1)
    fraction = position - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction)


def _sequence_metrics(ids: torch.Tensor, gaps: torch.Tensor) -> dict[str, Any]:
    # Shadow thresholds only: no sample is removed from the loss.
    low, high = 0.5, 2.0
    _, index, counts = torch.unique(ids, return_inverse=True, return_counts=True)
    n = counts.numel()
    means, keep = geometric_sequence_stats(gaps, index, counts, low, high)
    peaks = gaps.new_zeros(n).scatter_reduce_(0, index, gaps.abs(), reduce="amax")
    means = means.sort().values
    rejected = int((~keep).sum())
    return {
        "count": n,
        "geo_mean_log_ratio": {
            "mean": float(means.mean()) if n else None,
            "p50": _quantile(means, 0.5) if n else None,
            "p95": _quantile(means, 0.95) if n else None,
            "max_abs": float(means.abs().max()) if n else None,
            "min": float(means[0]) if n else None,
        },
        "max_abs_log_ratio": {
            "p95": _quantile(peaks.sort().values, 0.95) if n else None,
            "max": float(peaks.max()) if n else None,
        },
        "geometric_mask_shadow": {
            "low": low,
            "high": high,
            "rejected_count": rejected,
            "rejected_fraction": rejected / n if n else None,
        },
    }


def _empty_result(reason: str) -> dict[str, Any]:
    return {
        "count": 0,
        "ulp_reference_floor": None,
        "near_zero_reference_fraction": None,
        "kl": {"mean": None, "max": None, "nonfinite_count": None, "finite_only": None},
        "abs_diff": {"mean": None, "max": None},
        "ulp": {"mean": None, "p50": None, "p95": None, "p99": None, "max": None},
        "importance_ratio": {
            "mean": None,
            "max": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "nonfinite_count": None,
            "nonfinite_fraction": None,
            "quantiles_finite_only": None,
        },
        "ess": {"ess": None, "fraction": None, "finite_only": None, "reason": reason},
        "tis_shadow": {
            "cap": None,
            "clip_fraction": None,
            "mean_weight": None,
            "ess_after_clip": None,
            "ess_fraction_after_clip": None,
            "nonfinite_input_count": None,
        },
        "exact_fraction": None,
        "over_1_ulp_fraction": None,
        "over_8_ulp_fraction": None,
        "reason": reason,
    }


def logprob_ulp_metrics(
    trainer_logprobs: torch.Tensor,
    behavior_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    tis_cap: float = 2.0,
    mask_low: float | None = None,
    mask_high: float | None = None,
    sequence_ids: torch.Tensor | None = None,
    ulp_reference_floor: float = 1e-3,
) -> dict[str, Any]:
    """Per-valid-token ULP distance and observation-only ratio diagnostics.

    Before and after shadow clipping, Kish ESS is ``sum(w)**2 / sum(w**2)``
    and its fraction is ``ESS / count`` over all selected tokens.
    Optional IDs group packed tokens
    across masked gaps. Neither TIS nor geometric thresholds affect training.
    """
    from numbers import Real

    if isinstance(tis_cap, bool) or not isinstance(tis_cap, Real) or not (1 < tis_cap < math.inf):
        raise ValueError("tis_cap must be a finite real number greater than 1")
    tis_cap = float(tis_cap)
    if (
        isinstance(ulp_reference_floor, bool)
        or not isinstance(ulp_reference_floor, Real)
        or not 0 < ulp_reference_floor < math.inf
    ):
        raise ValueError("ulp_reference_floor must be a positive finite real number")
    ulp_reference_floor = float(ulp_reference_floor)
    for name, tensor in (
        ("trainer_logprobs", trainer_logprobs),
        ("behavior_logprobs", behavior_logprobs),
        ("loss_mask", loss_mask),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if trainer_logprobs.dtype != torch.float32:
        raise ValueError(f"trainer_logprobs must be float32, got {trainer_logprobs.dtype}")
    if behavior_logprobs.dtype != torch.float32:
        raise ValueError(f"behavior_logprobs must be float32, got {behavior_logprobs.dtype}")
    if loss_mask.dtype != torch.bool:
        raise ValueError(f"loss_mask must be torch.bool, got {loss_mask.dtype}")
    shapes = {
        "trainer_logprobs": tuple(trainer_logprobs.shape),
        "behavior_logprobs": tuple(behavior_logprobs.shape),
        "loss_mask": tuple(loss_mask.shape),
    }
    if len(set(shapes.values())) != 1:
        raise ValueError(f"logprob/mask shape mismatch: {shapes}")

    if sequence_ids is not None and (
        not isinstance(sequence_ids, torch.Tensor)
        or sequence_ids.dtype != torch.int64
        or sequence_ids.ndim != 1
        or sequence_ids.shape != loss_mask.shape
    ):
        raise ValueError("sequence_ids must be a 1D int64 tensor matching loss_mask")
    selected_trainer = trainer_logprobs.detach()[loss_mask]
    selected_behavior = behavior_logprobs.detach()[loss_mask]
    count = int(selected_trainer.numel())
    if not torch.isfinite(selected_trainer).all():
        raise ValueError("trainer_logprobs contains non-finite values in masked-in tokens")
    if not torch.isfinite(selected_behavior).all():
        raise ValueError("behavior_logprobs contains non-finite values in masked-in tokens")

    gaps = selected_trainer.double() - selected_behavior.double()
    extra: dict[str, Any] = {}
    if sequence_ids is not None:
        ids = sequence_ids[loss_mask.to(sequence_ids.device)].to(gaps.device)
        extra["sequence"] = _sequence_metrics(ids, gaps)
    shadow = {}
    if mask_low is not None or mask_high is not None:
        if not isinstance(mask_low, Real) or not isinstance(mask_high, Real):
            raise ValueError("mask_low and mask_high must be set together as real numbers")
        keep = token_tis_keep(gaps, mask_low, mask_high)
        shadow = {
            "mask_low": float(mask_low),
            "mask_high": float(mask_high),
            "masked_fraction": float((~keep).double().mean()) if count else None,
        }
    if count == 0:
        empty = _empty_result("empty_mask")
        empty["tis_shadow"].update(shadow)
        return {**empty, **extra}
    abs_diff = gaps.abs()
    magnitude = selected_behavior.double().abs()
    ulp_distance = abs_diff / _fp32_ulp_tensor(magnitude.clamp_min(ulp_reference_floor))
    extra["ulp_reference_floor"] = ulp_reference_floor
    extra["near_zero_reference_fraction"] = float((magnitude < ulp_reference_floor).double().mean())
    sorted_distance, _ = torch.sort(ulp_distance)

    k3 = (torch.expm1(gaps) - gaps).clamp_min(0.0)
    kl_nonfinite = int((~torch.isfinite(k3)).sum())
    kl_mean = float(k3.mean())
    extra["kl"] = {
        "mean": kl_mean if math.isfinite(kl_mean) else None,
        "max": None if kl_nonfinite else float(k3.max()),
        "nonfinite_count": kl_nonfinite,
        "finite_only": bool(kl_nonfinite),
    }

    importance_ratio_T = torch.exp(gaps)
    finite = torch.isfinite(importance_ratio_T)
    nonfinite_count = int((~finite).sum().item())
    finite_ratio_T = importance_ratio_T[finite] if nonfinite_count else importance_ratio_T
    ess = kish_ess(finite_ratio_T) or None
    extra["ess"] = {
        "ess": ess,
        "fraction": ess / count if ess is not None else None,
        "finite_only": bool(nonfinite_count),
    }
    if ess is None:
        extra["ess"]["reason"] = "zero_weights" if finite_ratio_T.numel() else "no_finite_ratios"
    clipped = importance_ratio_T.clamp_max(tis_cap)
    clipped_ess = kish_ess(clipped) or None
    mean_weight = float(clipped.mean())
    if not math.isfinite(mean_weight):
        mean_weight = float((clipped / tis_cap).mean()) * tis_cap
    extra["tis_shadow"] = {
        **shadow,
        "cap": tis_cap,
        "clip_fraction": float((importance_ratio_T > tis_cap).double().mean()),
        "mean_weight": mean_weight,
        "ess_after_clip": clipped_ess,
        "ess_fraction_after_clip": clipped_ess / count if clipped_ess is not None else None,
        "nonfinite_input_count": nonfinite_count,
    }
    if nonfinite_count:
        sorted_finite, _ = torch.sort(finite_ratio_T)
        importance_ratio = {
            "mean": None,
            "max": None,
            "p50": _quantile(sorted_finite, 0.5) if finite_ratio_T.numel() else None,
            "p95": _quantile(sorted_finite, 0.95) if finite_ratio_T.numel() else None,
            "p99": _quantile(sorted_finite, 0.99) if finite_ratio_T.numel() else None,
            "nonfinite_count": nonfinite_count,
            "nonfinite_fraction": nonfinite_count / count,
            "quantiles_finite_only": True,
        }
        reason: str | None = "nonfinite_ratio"
    else:
        sorted_ratio, _ = torch.sort(importance_ratio_T)
        mean = float(importance_ratio_T.mean())
        maximum = float(importance_ratio_T.max())
        mean_finite = math.isfinite(mean)
        maximum_finite = math.isfinite(maximum)
        importance_ratio = {
            "mean": mean if mean_finite else None,
            "max": maximum if maximum_finite else None,
            "p50": _quantile(sorted_ratio, 0.5),
            "p95": _quantile(sorted_ratio, 0.95),
            "p99": _quantile(sorted_ratio, 0.99),
            "nonfinite_count": 0,
            "nonfinite_fraction": 0.0,
            "quantiles_finite_only": False,
        }
        reason = None if mean_finite and maximum_finite else "nonfinite_ratio"

    # Export one compact FP64 summary per rank. The tail mean needs the
    # excess mass and its own denominator, even for uneven packed batches.
    excess = (abs_diff - 0.1).clamp_min_(0)
    mean_abs, max_abs, over, excess_sum, p95, p99 = torch.cat((
        torch.stack((abs_diff.mean(), abs_diff.max(), (excess > 0).sum(), excess.sum())),
        torch.quantile(abs_diff, abs_diff.new_tensor([0.95, 0.99])),
    )).tolist()
    return {
        "count": count,
        "abs_diff": {
            "mean": mean_abs, "max": max_abs, "p95": p95, "p99": p99,
            "over_0_1_count": int(over), "over_0_1_excess_sum": excess_sum,
        },
        "ulp": {
            "mean": float(ulp_distance.mean()),
            "p50": _quantile(sorted_distance, 0.5),
            "p95": _quantile(sorted_distance, 0.95),
            "p99": _quantile(sorted_distance, 0.99),
            "max": float(ulp_distance.max()),
        },
        **extra,
        "importance_ratio": importance_ratio,
        "exact_fraction": float((abs_diff == 0).to(torch.float64).mean()),
        "over_1_ulp_fraction": float((ulp_distance > 1.0).to(torch.float64).mean()),
        "over_8_ulp_fraction": float((ulp_distance > 8.0).to(torch.float64).mean()),
        "reason": reason,
    }
