"""Select anchors on packed shifted labels, preserving the original sampling budgets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from titaninfra.speculative.checkpoint import INKLING2_TARGET_TAPS
from titaninfra.speculative.targets import DraftTargets, build_draft_targets

if TYPE_CHECKING:
    from titaninfra.speculative.draft import DraftRows


def _select_anchors(
    rows: DraftRows,
    *,
    device: torch.device,
    hidden: int,
    block_size: int,
    limit: int,
    per_document: int | None = None,
) -> tuple[torch.Tensor, DraftTargets]:
    """Return selected row indices and the full targets reused by all anchor chunks."""
    integer_rows = (rows.labels, rows.document_ids, rows.turn_ids, rows.positions)
    if (
        rows.labels.ndim != 1
        or any(t.shape != rows.labels.shape or t.dtype != torch.long for t in integer_rows)
        or rows.action_mask.shape != rows.labels.shape
        or rows.action_mask.dtype != torch.bool
        or rows.taps.shape != (rows.labels.numel(), len(INKLING2_TARGET_TAPS), hidden)
        or not rows.taps.is_floating_point()
        or any(t.device != device for t in (*integer_rows, rows.action_mask, rows.taps))
    ):
        raise ValueError("invalid aligned packed rows for the draft step")
    if ((rows.labels < 0) & rows.action_mask).any():
        raise ValueError("admitted draft actions must have nonnegative labels")

    targets = build_draft_targets(
        rows.labels, rows.action_mask, rows.document_ids, rows.turn_ids, block_size=block_size
    )
    eligible = targets.valid_mask[:, 0].nonzero().flatten()
    if per_document is not None:
        if type(per_document) is not int or not 1 <= per_document <= 32:
            raise ValueError("anchors_per_document must be an integer in [1, 32]")

        # Packed document IDs are contiguous. Evaluate the same endpoint or
        # midpoint rule as the microbatch selector within each document.
        _, sizes = rows.document_ids[eligible].unique_consecutive(return_counts=True)
        starts = sizes.cumsum(0) - sizes
        sizes = sizes[:, None]
        quotas = sizes.clamp_max(per_document)
        slots = torch.arange(per_document, device=device)
        offsets = slots * (sizes - 1) // (quotas - 1).clamp_min(1)
        offsets = torch.where(quotas == 1, (sizes - 1) // 2, offsets)
        selected = (starts[:, None] + offsets)[slots < quotas]
        if selected.numel() > limit:
            raise ValueError(
                f"per-document draft selection needs {selected.numel()} anchors, "
                f"exceeding anchors_per_microbatch={limit}"
            )
        return eligible[selected], targets

    count = min(limit, eligible.numel())
    if count == 1:
        midpoint = (eligible.numel() - 1) // 2
        anchors = eligible[midpoint : midpoint + 1]
    elif count > 1:
        offsets = torch.arange(count, device=device) * (eligible.numel() - 1) // (count - 1)
        anchors = eligible[offsets]
    else:
        anchors = eligible
    return anchors, targets
