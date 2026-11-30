"""ULP-distance between trainer-recomputed and behavior logprobs.

Precision evidence for the RL trainer's logprob path: before recomputed
trainer logprobs feed importance-ratio / PPO-style objectives, measure how
far each *valid* token's recomputed logprob sits from the behavior logprob
the rollout actually sampled with, in fp32 ULPs at the behavior value.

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
  ``ulp_distance = abs_diff / fp32_ulp(behavior)``; the output carries
  count, abs-diff mean/max, ULP mean/p50/p95/p99/max, ``exact_fraction``
  (abs_diff == 0), ``over_1_ulp_fraction`` (strictly > 1 ULP) and
  ``over_8_ulp_fraction`` (strictly > 8 ULPs) — this ULP section is
  unchanged by the ratio tails below.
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


def _empty_result(reason: str) -> dict[str, Any]:
    return {
        "count": 0,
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
        "exact_fraction": None,
        "over_1_ulp_fraction": None,
        "over_8_ulp_fraction": None,
        "reason": reason,
    }


def logprob_ulp_metrics(
    trainer_logprobs: torch.Tensor,
    behavior_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
) -> dict[str, Any]:
    """Per-valid-token ULP distance between trainer and behavior logprobs.

    All three inputs must be same-shaped tensors; the logprobs must be fp32
    and the mask bool. Only masked-in tokens are compared: they are checked
    for finiteness (loud ``ValueError``), differenced, and reduced into the
    JSON-safe manifest. Inputs are never mutated; an all-False mask returns
    ``None`` fields with reason ``empty_mask``.
    """
    for name, tensor in (
        ("trainer_logprobs", trainer_logprobs),
        ("behavior_logprobs", behavior_logprobs),
        ("loss_mask", loss_mask),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if trainer_logprobs.dtype != torch.float32:
        raise ValueError(
            f"trainer_logprobs must be float32, got {trainer_logprobs.dtype}"
        )
    if behavior_logprobs.dtype != torch.float32:
        raise ValueError(
            f"behavior_logprobs must be float32, got {behavior_logprobs.dtype}"
        )
    if loss_mask.dtype != torch.bool:
        raise ValueError(f"loss_mask must be torch.bool, got {loss_mask.dtype}")
    shapes = {
        "trainer_logprobs": tuple(trainer_logprobs.shape),
        "behavior_logprobs": tuple(behavior_logprobs.shape),
        "loss_mask": tuple(loss_mask.shape),
    }
    if len(set(shapes.values())) != 1:
        raise ValueError(f"logprob/mask shape mismatch: {shapes}")

    selected_trainer = trainer_logprobs.detach()[loss_mask]
    selected_behavior = behavior_logprobs.detach()[loss_mask]
    count = int(selected_trainer.numel())
    if count == 0:
        return _empty_result("empty_mask")
    if not torch.isfinite(selected_trainer).all():
        raise ValueError("trainer_logprobs contains non-finite values in masked-in tokens")
    if not torch.isfinite(selected_behavior).all():
        raise ValueError("behavior_logprobs contains non-finite values in masked-in tokens")

    abs_diff = (selected_trainer.to(torch.float64) - selected_behavior.to(torch.float64)).abs()
    ulp_distance = abs_diff / _fp32_ulp_tensor(selected_behavior)
    sorted_distance, _ = torch.sort(ulp_distance)

    # Importance-ratio tails over the SAME selected tokens, in one reduction:
    # exp(trainer - behavior). Inputs are finite, but exp of a large finite
    # gap overflows — non-finite ratios are reported, never clamped/dropped.
    importance_ratio_T = torch.exp(
        selected_trainer.to(torch.float64) - selected_behavior.to(torch.float64)
    )
    nonfinite_count = int((~torch.isfinite(importance_ratio_T)).sum().item())
    if nonfinite_count:
        finite_ratio_T = importance_ratio_T[torch.isfinite(importance_ratio_T)]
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

    return {
        "count": count,
        "abs_diff": {"mean": float(abs_diff.mean()), "max": float(abs_diff.max())},
        "ulp": {
            "mean": float(ulp_distance.mean()),
            "p50": _quantile(sorted_distance, 0.5),
            "p95": _quantile(sorted_distance, 0.95),
            "p99": _quantile(sorted_distance, 0.99),
            "max": float(ulp_distance.max()),
        },
        "importance_ratio": importance_ratio,
        "exact_fraction": float((abs_diff == 0).to(torch.float64).mean()),
        "over_1_ulp_fraction": float((ulp_distance > 1.0).to(torch.float64).mean()),
        "over_8_ulp_fraction": float((ulp_distance > 8.0).to(torch.float64).mean()),
        "reason": reason,
    }
