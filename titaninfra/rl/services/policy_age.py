"""Attribute the packed policy loss denominator to behavior versions."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan.rl.trainer.training_sample_builder import TrainingSample

LOSS_TOKENS_BY_POLICY_AGE = "batch/loss_tokens_by_policy_age"


def sample_loss_tokens(sample: TrainingSample) -> int:
    """Use the pinned Batcher's shifted mask and float32 logprob eligibility."""
    import numpy as np

    logprobs = np.asarray(sample.logprobs[1:], dtype=np.float32)
    return int(np.count_nonzero(sample.loss_mask[1:] & np.isfinite(logprobs)))


def policy_age_loss_tokens(
    by_version: dict[int, int] | None, *, trainer_version: int, denominator: int | None, mask_changed: bool = False
) -> dict[str, int] | None:
    """Emit a complete partition only when the final denominator can be attributed."""
    if not by_version or denominator is None or denominator <= 0:
        return None
    if any(not 0 <= version <= trainer_version for version in by_version):
        return None
    if mask_changed:
        if len(by_version) != 1:
            return None
        return {str(trainer_version - next(iter(by_version))): denominator}
    if sum(by_version.values()) != denominator:
        raise ValueError("policy age loss tokens disagree with the global loss denominator")
    return {
        str(trainer_version - version): count
        for version, count in sorted(by_version.items(), reverse=True)
        if count
    }
