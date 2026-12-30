"""Compatibility imports for RL callers of the shared MTP supervision functions."""

from titaninfra.speculative.objective import draft_cross_entropy, draft_depth_loss_sums
from titaninfra.speculative.targets import DraftTargets, build_draft_targets

__all__ = ["DraftTargets", "build_draft_targets", "draft_cross_entropy", "draft_depth_loss_sums"]
