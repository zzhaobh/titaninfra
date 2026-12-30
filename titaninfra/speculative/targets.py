"""Future labels within uninterrupted spans of an already shifted native batch."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def depth_counts(valid: torch.Tensor) -> torch.Tensor:
    """Count selected positions in each final-axis depth over all rows."""
    return valid.reshape(-1, valid.size(-1)).sum(dim=0)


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
    """Read candidates after the anchor in each row of shifted labels.

    All inputs align with the shifted labels, including the action mask and
    turn IDs. The caller supplies the stage-specific eligibility mask.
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

    counts = depth_counts(valid_mask)
    return DraftTargets(token_ids, valid_mask, counts)


@dataclass(frozen=True, slots=True)
class DepthTargets:
    """[T, depth] columns aligned to the main prediction positions."""

    weights: torch.Tensor
    routing: torch.Tensor

    def counts(self) -> torch.Tensor:
        """Local loss and routing counts before accumulation and DP reduction."""
        return torch.stack((depth_counts(self.weights.gt(0)), depth_counts(self.routing)))


def depth_targets(
    labels: torch.Tensor,
    positions: torch.Tensor,
    padding_mask: torch.Tensor,
    *,
    depths: int,
    eligible: torch.Tensor | None,
    weights: torch.Tensor | None,
) -> DepthTargets:
    """Keep each positive-weight target only if the whole prediction chain is eligible.

    The first label already predicts the next token. Depth d at row i predicts
    labels[i+d], with the weight at i+d. Routing still sees unsupervised context.
    """
    from torchtitan.components.loss import IGNORE_INDEX

    if eligible is None:
        # Legacy text packing shifts after concatenation. An input reset
        # at i+1 invalidates label i. Explicit loader masks preserve the
        # original last target of each independently shifted row.
        eligible = labels.ne(IGNORE_INDEX)
        eligible[:-1] &= ~(positions[1:].eq(0) & ~padding_mask[1:])
    if depths < 1 or labels.ndim != 1 or any(t.shape != labels.shape for t in (positions, padding_mask, eligible)):
        raise ValueError("MTP requires positive depth and aligned flat token arrays")
    if weights is not None and weights.shape != labels.shape:
        raise ValueError("MTP loss weights must match the flat labels")
    routed = ~padding_mask
    valid = routed & eligible & labels.ne(IGNORE_INDEX)
    if weights is not None:
        valid = valid & weights.gt(0)
    targets = labels.new_zeros((labels.numel(), depths), dtype=torch.float32)
    routes = torch.zeros_like(targets, dtype=torch.bool)
    # Extend by one edge at a time. Endpoint tests alone miss holes in the
    # action mask, padding and resets inside a multi-step prediction.
    consecutive = positions[1:].eq(positions[:-1] + 1)
    for depth in range(1, min(depths + 1, labels.numel())):
        routed = routed[:-1] & consecutive[depth - 1 :] & ~padding_mask[depth:]
        valid = valid[:-1] & routed & eligible[depth:] & labels[depth:].ne(IGNORE_INDEX)
        if weights is not None:
            valid = valid & weights[depth:].gt(0)
            targets[:-depth, depth - 1] = torch.where(valid, weights[depth:], 0)
        else:
            targets[:-depth, depth - 1] = valid
        routes[:-depth, depth - 1] = routed
    return DepthTargets(targets, routes)
