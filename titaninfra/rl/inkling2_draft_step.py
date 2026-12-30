"""Compatibility imports for the shared detached draft update."""

from titaninfra.speculative.anchors import _select_anchors
from titaninfra.speculative.draft import (
    DRAFT_GRADIENT_PROBES,
    DraftRows,
    _check_peer_failure,
    train_draft_step,
)
from titaninfra.speculative.objective import draft_depth_loss_sums

__all__ = [
    "DRAFT_GRADIENT_PROBES",
    "DraftRows",
    "_check_peer_failure",
    "_select_anchors",
    "draft_depth_loss_sums",
    "train_draft_step",
]
