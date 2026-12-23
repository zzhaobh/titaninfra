"""Fatal rollout policy contract failures and their actor reply."""

from dataclasses import dataclass


class RolloutPolicyError(ValueError):
    """Generation evidence violates the policy contract for this batch."""


@dataclass(frozen=True, slots=True)
class RolloutPolicyFailure:
    """Carry the original error message across an actor RPC."""

    reason: str
