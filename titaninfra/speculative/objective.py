"""Auxiliary losses for built-in heads and detached drafts on the native token layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from titaninfra.speculative.targets import DraftTargets

if TYPE_CHECKING:
    from titaninfra.data.loss import WeightedCELoss


def depth_scale(mtp_scale: float, depths: int, *, dp_degree: int = 1) -> float:
    """Keep empty depths in the configured split. Compensate for DP averaging only when needed."""
    return mtp_scale * dp_degree / depths


def builtin_auxiliary_loss(
    pred: tuple[torch.Tensor, ...],
    labels: tuple[torch.Tensor, ...],
    counts: tuple[torch.Tensor, ...],
    *,
    main: torch.Tensor,
    mtp_weights: torch.Tensor,
    mtp_scale: float,
    weighted_ce: WeightedCELoss,
) -> torch.Tensor:
    """Add auxiliary CE in depth order using the caller's bound head loss.

    Slot zero belongs to the main objective. Labels and weights have already
    been shifted before loss chunking, and counts span the entire update.
    """
    from torchtitan.components.loss import IGNORE_INDEX

    auxiliary = main.new_zeros(())
    scale = depth_scale(mtp_scale, len(pred) - 1)
    for index in range(1, len(pred)):
        weights = mtp_weights[:, index - 1]
        target = labels[index].masked_fill(weights.eq(0), IGNORE_INDEX)
        # Even an empty rank/depth must traverse the same head backward.
        term, _ = weighted_ce(pred[index], target, counts[index].clamp_min(1), loss_weights=weights)
        auxiliary = auxiliary + term * scale
    return auxiliary


def draft_depth_loss_sums(logits: torch.Tensor, targets: DraftTargets) -> torch.Tensor:
    """Sum valid token losses per configured candidate depth."""
    if logits.shape[:-1] != targets.token_ids.shape:
        raise ValueError("draft logits must match the target layout")
    valid = targets.valid_mask
    selected_logits = logits[valid]
    if selected_logits.dtype in (torch.float16, torch.bfloat16):
        selected_logits = selected_logits.float()
    token_losses = F.cross_entropy(selected_logits, targets.token_ids[valid].long(), reduction="none")
    return token_losses.new_zeros(valid.shape).masked_scatter(valid, token_losses).reshape(-1, valid.size(-1)).sum(0)


def weighted_draft_depth_loss_sums(
    logits: torch.Tensor, targets: DraftTargets, weights: torch.Tensor, anchors: torch.Tensor
) -> torch.Tensor:
    """Use the candidate's shifted label weight, never its anchor's weight."""
    valid = targets.valid_mask
    offsets = torch.arange(1, valid.size(1) + 1, device=anchors.device)
    indices = (anchors[:, None] + offsets).masked_fill(~valid, 0)
    losses = F.cross_entropy(logits[valid].float(), targets.token_ids[valid], reduction="none")
    return weights.new_zeros(valid.shape).masked_scatter(valid, losses * weights[indices[valid]]).sum(0)


def draft_cross_entropy(
    logits: torch.Tensor,
    targets: DraftTargets,
    global_counts: torch.Tensor,
    *,
    dp_degree: int,
) -> torch.Tensor:
    """Average depth-wise cross entropy over all configured depths.

    The caller supplies counts summed across all ranks and microbatches for
    the optimizer step. Empty depths contribute zero. Scaling the local sums
    compensates for the gradient average over DP ranks.
    """
    if global_counts.shape != targets.counts.shape:
        raise ValueError("global counts must match the target layout")
    if dp_degree < 1:
        raise ValueError("dp_degree must be positive")

    depth_sums = draft_depth_loss_sums(logits, targets)
    counts = global_counts.to(device=depth_sums.device)
    return (depth_sums / counts.clamp_min(1)).sum() * depth_scale(1.0, global_counts.numel(), dp_degree=dp_degree)
