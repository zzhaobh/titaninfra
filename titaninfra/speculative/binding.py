"""Bind the detached optimizer once, before constructing a training runtime."""

from __future__ import annotations

from dataclasses import dataclass

from titaninfra.config import AdamWConfig, DistMuonConfig, MTPConfig, MuonAdamWConfig
from titaninfra.config.mtp import resolve_mtp_optimizer
from titaninfra.speculative.checkpoint import draft_recipe_sha256


@dataclass(frozen=True)
class DraftOptimizerBinding:
    optimizer: AdamWConfig | DistMuonConfig
    recipe_sha256: str


def bind_draft_optimizer(
    mtp: MTPConfig,
    policy: AdamWConfig | DistMuonConfig | MuonAdamWConfig,
    *,
    saved: str | None = None,
    planned: AdamWConfig | DistMuonConfig | None = None,
) -> DraftOptimizerBinding:
    """Select schema 1 only for an exact legacy identity or a native AdamW policy.

    The caller must also check the selected checkpoint's physical inventory
    and the identity restored by DCP. A missing receipt on an exact resume
    is an error at the owning loader.
    """
    legacy = saved is not None and saved == draft_recipe_sha256(mtp)
    if legacy or planned is None:
        optimizer = resolve_mtp_optimizer(mtp, None if legacy else policy)
    else:
        # Admission rebuilt this choice from the exact recipe. Only a
        # verified historical identity can override the policy family.
        if isinstance(planned, DistMuonConfig) != isinstance(policy, DistMuonConfig):
            raise ValueError("Planned draft optimizer disagrees with the main optimizer family")
        optimizer = planned
    recipe = draft_recipe_sha256(mtp, optimizer)
    if saved is not None and recipe != saved:
        raise ValueError("Incompatible draft recipe for exact resume. Load weights only to change optimizers.")
    return DraftOptimizerBinding(optimizer, recipe)
