"""Behavior-to-old correction for packed actions with identical prefixes.

Use frozen old logprobs as the PPO denominator and weight advantages once.
The sequence filter uses uncapped log-ratios, independently of token TIS.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from torch import Tensor


def _check_vectors(first: Tensor, *others: Tensor) -> None:
    if first.ndim != 1 or any(x.shape != first.shape or x.device != first.device for x in others):
        raise ValueError("expected aligned 1D tensors with the same shape and device")


def _action_deltas(old: Tensor, behavior: Tensor, mask: Tensor) -> Tensor:
    _check_vectors(old, behavior, mask)
    if not old.is_floating_point() or old.dtype != behavior.dtype:
        raise ValueError("old and behavior logprobs must share a floating dtype")
    if mask.dtype != torch.bool:
        raise ValueError("loss_mask must be boolean")
    o = old.detach()[mask]
    b = behavior.detach()[mask]
    if not (torch.isfinite(o) & torch.isfinite(b)).all():
        raise ValueError("old and behavior logprobs must be finite on loss_mask")
    return o.double() - b.double()


def token_tis_keep(delta: Tensor, low: float, high: float) -> Tensor:
    """Compare uncapped action ratios in log space, including both endpoints."""
    if not 0 < low < 1 < high < math.inf:
        raise ValueError("expected finite bounds with 0 < mask_low < 1 < mask_high")
    return (delta >= math.log(low)) & (delta <= math.log(high))


def compute_token_tis_weights(
    old_logprobs: Tensor,
    behavior_logprobs: Tensor,
    loss_mask: Tensor,
    *,
    cap: float = 2.0,
) -> Tensor:
    """Return detached fp32 min(old / behavior, cap), zero off-mask."""
    if not 1 < cap <= torch.finfo(torch.float32).max:
        raise ValueError("cap must be greater than one and finite in fp32")
    delta = _action_deltas(old_logprobs, behavior_logprobs, loss_mask)
    weights = torch.zeros_like(old_logprobs, dtype=torch.float32)
    weights[loss_mask] = delta.clamp_max(math.log(cap)).exp().float()
    return weights


def geometric_sequence_stats(
    delta: Tensor, actions: Tensor, counts: Tensor, low: float, high: float, mode: str = "geometric"
) -> tuple[Tensor, Tensor]:
    """Return mean log-ratios and inclusive keep flags for indexed action groups."""
    sums = delta.new_zeros(counts.numel()).scatter_add_(0, actions, delta)
    means = sums / counts.clamp_min(1)
    keep = (counts > 0) & (means <= math.log(high))
    if mode == "geometric":
        keep = keep & (means >= math.log(low))
    return means, keep


def compute_geometric_sequence_mask(
    old_logprobs: Tensor,
    behavior_logprobs: Tensor,
    loss_mask: Tensor,
    sequence_ids: Tensor,
    *,
    low: float = 0.5,
    high: float = 2.0,
    mode: Literal["geometric", "upper_only"] = "geometric",
    collect_metrics: bool = True,
) -> tuple[Tensor, dict[str, Any]]:
    """Filter by mean action log-ratio. Rejection rate excludes empty IDs."""
    if not 0 < low < 1 < high < math.inf:
        raise ValueError("expected 0 < low < 1 < high with finite bounds")
    if mode not in ("geometric", "upper_only"):
        raise ValueError("mode must be geometric or upper_only")
    _check_vectors(old_logprobs, sequence_ids)
    if sequence_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("sequence_ids must be int32 or int64")
    delta = _action_deltas(old_logprobs, behavior_logprobs, loss_mask)
    ids, inverse = torch.unique(sequence_ids, return_inverse=True)
    actions = inverse[loss_mask]
    total = ids.numel()
    counts = torch.bincount(actions, minlength=total)
    _, keep = geometric_sequence_stats(delta, actions, counts, low, high, mode)
    selected = loss_mask & keep[inverse]
    if not collect_metrics:
        return selected, {}
    kept = int(keep.sum().item())
    empty = int((counts == 0).sum().item())
    rejected = total - empty - kept
    return selected, {
        "num_sequences": total,
        "kept_sequences": kept,
        "rejected_sequences": rejected,
        "empty_sequences": empty,
        "rejected_fraction": rejected / (total - empty) if total > empty else 0.0,
    }


def apply_correction_to_advantages(
    advantages: Tensor, weights: Tensor, sequence_mask: Tensor | None = None
) -> Tensor:
    """Apply nonnegative TIS weights before PPO clipping, preserving dtype."""
    _check_vectors(advantages, weights)
    if not advantages.is_floating_point() or not weights.is_floating_point():
        raise ValueError("advantages and weights must be floating point")
    active = weights != 0
    if sequence_mask is not None:
        _check_vectors(advantages, sequence_mask)
        if sequence_mask.dtype != torch.bool:
            raise ValueError("sequence_mask must be boolean")
        active = active & sequence_mask
    return torch.where(active, advantages * weights.detach(), 0.0).to(advantages.dtype)


def kish_ess(weights: Tensor) -> float:
    """Kish effective sample size over strictly positive weights."""
    _check_vectors(weights)
    if not weights.is_floating_point() or not torch.isfinite(weights).all():
        raise ValueError("weights must be finite floating point values")
    positive = weights.detach()[weights > 0].double()
    if positive.numel() == 0:
        return 0.0
    scaled = positive / positive.max()
    ess = scaled.sum().square() / scaled.square().sum()
    return ess.clamp(1, positive.numel()).item()


def ess_fraction(weights: Tensor, total_count: int) -> float:
    """Normalize by the supplied population size, including zero weights."""
    if total_count < 0:
        raise ValueError("total_count must be nonnegative")
    return kish_ess(weights) / total_count if total_count else 0.0
