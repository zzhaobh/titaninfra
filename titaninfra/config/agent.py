"""Typed configuration for bounded trajectory compaction and version provenance."""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from titaninfra.config._base import ConfigModel


class BaseCompactionConfig(ConfigModel):
    """Oldest-first interaction pruning budget for synchronous message rollouts."""

    model_config = ConfigDict(strict=True, frozen=True)

    trigger_tokens: int = Field(gt=0)
    max_compactions: int = Field(default=1, gt=0)

    def check_budget(self, turns: int, context: int | None, *, has_history_policy: bool = False) -> None:
        if has_history_policy:
            raise ValueError("history_policy and compaction require separate history windows and cannot be combined")
        if context is None or self.trigger_tokens > context:
            raise ValueError(f"compaction.trigger_tokens={self.trigger_tokens} must fit max_context_tokens={context}")
        if self.max_compactions > turns - 2:
            raise ValueError(
                f"max_compactions={self.max_compactions} must leave room for the retained turn "
                f"and next request within max_turns={turns}"
            )


class PartialRolloutConfig(ConfigModel):
    """Policy on trajectories whose sampled tokens span multiple policy versions."""

    model_config = ConfigDict(strict=True, frozen=True)

    mixed_version_policy: Literal["reject", "audit", "latest_only"] = "reject"


class PolicyCompactionConfig(ConfigModel):
    model_config = ConfigDict(strict=True, frozen=True)

    enabled: bool = False
    max_summary_tokens: int = Field(default=128, gt=0)
    train_summary_tokens: bool = False
    summarizer_policy: Literal["current"] = "current"
    on_invalid_summary: Literal["drop_oldest", "fail"] = "drop_oldest"

    @model_validator(mode="after")
    def _validate_training(self) -> PolicyCompactionConfig:
        if self.train_summary_tokens and not self.enabled:
            raise ValueError("train_summary_tokens requires enabled policy compaction")
        if not self.enabled:
            # Full manifests include the inactive defaults. Reject only ineffective overrides.
            for key in ("max_summary_tokens", "on_invalid_summary"):
                if key in self.model_fields_set and getattr(self, key) != type(self).model_fields[key].default:
                    raise ValueError(f"policy.{key}={getattr(self, key)!r} requires policy.enabled=True")
        return self


class CompactionConfig(BaseCompactionConfig):
    policy: PolicyCompactionConfig = PolicyCompactionConfig()
