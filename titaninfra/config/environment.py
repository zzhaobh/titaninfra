"""Configuration for single-turn functions and bounded message rollouts."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

import msgspec
from pydantic import ConfigDict, Field, WithJsonSchema, field_serializer, field_validator, model_validator

from titaninfra.config._base import ConfigModel
from titaninfra.config._callable import _TRUSTED_IMPORT_PATH, RolloutReference
from titaninfra.config._history import history_policy_schema, parse_history_policy
from titaninfra.config.agent import BaseCompactionConfig, CompactionConfig, PartialRolloutConfig
from titaninfra.config.gym import normalize_trusted_path
from titaninfra.config.message_mask import MessageMaskConfig
from titaninfra.config.repetition import RepetitionDetectionConfig
from titaninfra.data.schema import HistoryPolicy

_HistoryPolicyConfig = Annotated[
    HistoryPolicy | None,
    WithJsonSchema({"anyOf": [history_policy_schema(stream=False), {"type": "null"}]}),
]

__all__ = ["FunctionEnvConfig", "MessageRolloutConfig"]


def validate_dataset_kwargs(value: Any) -> dict[str, Any]:
    """Keep the same dataset arguments after saving and reloading a recipe."""
    if not isinstance(value, dict):
        raise ValueError(f"dataset_kwargs must be a mapping, got {value!r}")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"dataset_kwargs must be JSON-serializable: {exc}") from exc
    # A JSON encoder silently converts numeric keys, including keys nested in lists.
    pending: list[Any] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            for key in item:
                if not isinstance(key, str):
                    raise ValueError(f"dataset_kwargs keys must be strings, got {key!r}")
            pending.extend(item.values())
        elif isinstance(item, (tuple, list)):
            pending.extend(item)
    return value


class FunctionEnvConfig(ConfigModel):
    """Tunables and trusted import paths for the single-turn function environment.

    ``dataset`` and ``rollout_fn`` stay optional so runtime-only callers keep
    working with the default ``FunctionEnvConfig()``; the root
    ``titaninfra.config.RLConfig`` requires both for a production recipe.
    The type parses ``max_turns >= 1``, but any value other than 1 is
    rejected — by ``RLConfig`` at recipe level and by
    ``run_function_rollout`` at runtime — because the function environment
    is strictly single-turn in this phase.
    """

    model_config = ConfigDict(frozen=True)

    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    dataset: str | None = Field(default=None, min_length=1)
    rollout_fn: RolloutReference | None = Field(
        default=None,
        min_length=1,
        description="Importable rollout function or trusted module:qualname path. Workers receive only the path.",
    )
    max_turns: int = Field(default=1, ge=1, strict=True)
    dataset_mode: Literal["stream", "fixed_batch"] = "stream"
    """Dataset traversal policy. ``stream`` consumes each sample once in order.
    ``fixed_batch`` reuses the first ``num_prompts_per_step`` unique samples for
    every update, including after resume; the persisted cursor counts presented
    prompt slots rather than unique samples skipped from the dataset.
    """
    dataset_kwargs: dict[str, Any] = Field(default_factory=dict)
    """Keyword arguments handed exactly once to the trusted dataset config or
    factory when the facade instantiates it (e.g. ``split`` / ``seed`` /
    ``max_samples`` for ``GSM8KDatasetConfig``).

    Keys must be strings and the mapping must be JSON-serializable because the
    recipe dump — kwargs included — is hashed into the resolved config. The
    default empty mapping keeps the legacy default-construction semantics.
    """

    @field_validator("dataset", "rollout_fn", mode="before")
    @classmethod
    def _normalize_gym_trusted_paths(cls, value: Any) -> Any:
        # Legacy titaninfra.rl.{rl_gym,if_gym} gym paths in historical recipes
        # normalize to the canonical titaninfra.rl.gym home before any Literal
        # or trusted-path validation runs.
        return normalize_trusted_path(value)

    @field_validator("dataset", "rollout_fn")
    @classmethod
    def _validate_paths(cls, value: str | None) -> str | None:
        if value is not None and not _TRUSTED_IMPORT_PATH.fullmatch(value):
            raise ValueError(f"expected a trusted 'module:attr' import path, got {value!r}")
        return value

    @field_validator("dataset_kwargs", mode="before")
    @classmethod
    def _validate_dataset_kwargs(cls, value: Any) -> dict[str, Any]:
        return validate_dataset_kwargs(value)


class MessageRolloutConfig(ConfigModel):
    """Infrastructure budgets for the bounded multi-turn message environment.

    ``max_turns`` is a strict integer in ``[1, 8]`` (default 2): pydantic's
    lax int coercion would silently accept ``True``/``1.0``/``"3"``, so only
    actual integers inside the bound are admitted.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    repetition_detection: RepetitionDetectionConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    message_mask: MessageMaskConfig | None = None
    history_policy: _HistoryPolicyConfig = None
    require_session_score: bool = Field(default=False, strict=True)
    max_turns: int = Field(default=2, strict=True, ge=1, le=8)
    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_context_tokens: int | None = Field(default=None, ge=1, strict=True)
    compaction: CompactionConfig | BaseCompactionConfig | None = None
    partial_rollout: PartialRolloutConfig = PartialRolloutConfig()
    turn_ledger: str | None = Field(default=None, min_length=1, pattern=r"\S")

    @field_validator("history_policy", mode="before")
    @classmethod
    def _validate_history_policy(cls, value: Any) -> HistoryPolicy | None:
        return parse_history_policy(value)

    @field_serializer("history_policy", when_used="json-unless-none")
    def _serialize_history_policy(self, value: HistoryPolicy | None) -> dict[str, Any] | None:
        return msgspec.to_builtins(value) if value is not None else None

    @model_validator(mode="after")
    def _validate_budget(self) -> MessageRolloutConfig:
        if self.message_mask and (self.turn_ledger or self.compaction):
            raise ValueError("message_mask requires a complete episode with turn_ledger=None and compaction=None")
        if self.compaction is not None:
            self.compaction.check_budget(
                self.max_turns, self.max_context_tokens, has_history_policy=self.history_policy is not None,
            )
        return self
