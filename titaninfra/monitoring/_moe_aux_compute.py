"""Pure compute for MoE auxiliary load-balancing loss (CPU-testable).

L_aux = N * sum_i(f_i * P_i), where f_i is the detached routed-slot fraction
and P_i is the differentiable mean routing probability. Balanced routing
approaches 1.0; collapsed routing approaches N. This matches the Switch/GShard
convention and HF load_balancing_loss_func divided by top_k.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


def normalize_counts(counts: torch.Tensor) -> torch.Tensor:
    """Normalize expert counts to a detached fraction vector summing to one.

    All-zero input returns a uniform vector instead of NaN.
    """
    counts = counts.detach().float()
    total = counts.sum()
    n = counts.shape[0]
    if total <= 0:
        return torch.full((n,), 1.0 / n, dtype=counts.dtype, device=counts.device)
    return counts / total


def compute_load_balancing_loss(
    p_sum: torch.Tensor,
    token_count: int | float,
    f_global: torch.Tensor,
    n_experts: int,
) -> torch.Tensor:
    """Compute N * sum_i(f_global[i].detach() * P_i).

    Args:
        p_sum: Gradient-carrying per-expert summed probabilities, shape (N,).
        token_count: Number of tokens contributing to p_sum.
        f_global: Detached routed-slot fractions, shape (N,).
        n_experts: Number of experts, N.

    Returns:
        Scalar tensor whose gradient flows only through p_sum.
    """
    if token_count <= 0:
        return p_sum.sum() * 0.0  # Preserve graph connectivity with value zero.
    p_mean = p_sum / float(token_count)
    return n_experts * (f_global.detach() * p_mean).sum()


class DocumentGroups(NamedTuple):
    """Compact document IDs shared by all router layers in a microbatch."""

    index: torch.Tensor
    counts: torch.Tensor
    valid: torch.Tensor

    @classmethod
    def from_ids(cls, seq_ids: torch.Tensor) -> DocumentGroups:
        ids, index, counts = torch.unique(seq_ids, return_inverse=True, return_counts=True)
        return cls(index.long(), counts.float(), ids >= 0)


def compute_sequence_load_balancing_loss(
    probs: torch.Tensor,
    topk_indices: torch.Tensor,
    seq_ids: torch.Tensor | DocumentGroups,
    n_experts: int,
) -> torch.Tensor:
    """Compute the mean per-sequence DeepSeek V3/V4 load-balancing loss.

    For each sequence, f_i is the detached top-k hit fraction and P_i is the
    mean differentiable routing probability. Padding sequence IDs below zero
    are ignored. Gradient flows only through probs.
    """
    if probs.shape[0] == 0:
        return probs.sum() * 0.0
    groups = seq_ids if isinstance(seq_ids, DocumentGroups) else DocumentGroups.from_ids(seq_ids)
    index, counts, valid = groups
    # Aggregate per-document selections and probability sums without a CPU
    # round trip for each document and layer. Negative IDs only fill scratch rows.
    selected = index[:, None] * n_experts + topk_indices
    hits = torch.zeros(counts.numel() * n_experts, dtype=torch.float32, device=probs.device)
    hits.scatter_add_(0, selected.flatten(), torch.ones_like(selected, dtype=hits.dtype).flatten())
    sums = probs.new_zeros(counts.numel(), n_experts).index_add_(0, index, probs)
    per_doc = (hits.view_as(sums) * sums).sum(dim=1) * n_experts / (counts.square() * topk_indices.shape[1])
    return per_doc.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
