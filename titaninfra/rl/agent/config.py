"""Typed configuration for bounded trajectory compaction and version provenance."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CompactionConfig(BaseModel):
    """Oldest-first interaction pruning budget for synchronous message rollouts."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    trigger_tokens: int = Field(gt=0)
    max_compactions: int = Field(default=1, gt=0)

    def check_budget(self, turns: int, context: int | None) -> None:
        if context is None or self.trigger_tokens > context:
            raise ValueError("compaction trigger_tokens must fit max_context_tokens")
        if self.max_compactions > turns - 2:
            raise ValueError("max_compactions must leave room for the retained turn and next request")


class PartialRolloutConfig(BaseModel):
    """Policy on trajectories whose sampled tokens span multiple policy versions."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    mixed_version_policy: Literal["reject", "audit", "latest_only"] = "reject"
