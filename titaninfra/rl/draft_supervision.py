"""Action-aligned supervision for an anchor followed by draft candidates."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class DraftTargets:
    """Candidate labels and validity at each anchor, with counts by depth."""

    token_ids: torch.Tensor
    valid_mask: torch.Tensor
    counts: torch.Tensor


def build_draft_targets(
    labels: torch.Tensor,
    action_mask: torch.Tensor,
    document_ids: torch.Tensor,
    turn_ids: torch.Tensor,
    *,
    block_size: int,
) -> DraftTargets:
    """Read candidates after the anchor in each row of shifted RL labels.

    All inputs align with the shifted labels, including the action mask and
    turn IDs. The caller applies whole-rollout eligibility before packing.
    Negative document or turn IDs mark padding. Valid candidates form an
    uninterrupted eligible prefix within the anchor's document and turn.
    """
    if labels.ndim == 0 or any(t.shape != labels.shape for t in (action_mask, document_ids, turn_ids)):
        raise ValueError("draft supervision requires aligned label, mask, document and turn rows")
    if action_mask.dtype != torch.bool:
        raise ValueError("action_mask must be boolean")
    if block_size < 2:
        raise ValueError("draft block_size must include an anchor and at least one candidate")

    depths = block_size - 1
    row_length = labels.size(-1)
    target_shape = (*labels.shape, depths)
    token_ids = labels.new_zeros(target_shape)
    valid_mask = action_mask.new_zeros(target_shape)
    eligible = action_mask & (document_ids >= 0) & (turn_ids >= 0)
    adjacent = (
        eligible[..., :-1]
        & eligible[..., 1:]
        & (document_ids[..., :-1] == document_ids[..., 1:])
        & (turn_ids[..., :-1] == turn_ids[..., 1:])
    )
    prefix = eligible
    for offset in range(1, min(block_size, row_length)):
        prefix = prefix[..., :-1] & adjacent[..., offset - 1 :]
        valid_mask[..., :-offset, offset - 1] = prefix
        token_ids[..., :-offset, offset - 1] = labels[..., offset:].masked_fill(~prefix, 0)

    counts = valid_mask.reshape(-1, depths).sum(dim=0)
    return DraftTargets(token_ids, valid_mask, counts)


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
    return (depth_sums / counts.clamp_min(1)).sum() * (dp_degree / global_counts.numel())
