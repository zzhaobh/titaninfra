"""Shared supervision settings for message streams and rollouts."""

from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_serializer

from titaninfra.config._base import ConfigModel


class MessageMaskConfig(ConfigModel):
    model_config = ConfigDict(strict=True)

    history_scope: Literal["all_assistant", "last_user_turn", "last_assistant"] = "all_assistant"
    type_overrides: dict[str, float] = Field(default_factory=dict)
    supervise_only: list[Literal["action", "text", "thinking", "tool_use"]] | None = Field(default=None, min_length=1)

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Existing replay identities must stay byte-for-byte stable.
        data = handler(self)
        if self.supervise_only is None:
            data.pop("supervise_only", None)
        return data

    @field_validator("type_overrides")
    @classmethod
    def _validate_weights(cls, values: dict[str, float]) -> dict[str, float]:
        for kind, weight in values.items():
            if kind in {"image", "tool_result", "history_summary"}:
                if weight != 0:
                    raise ValueError(f"{kind} is external input and requires weight 0")
            elif kind not in {"text", "action", "thinking", "tool_use"}:
                raise ValueError(f"unknown message block type: {kind}")
            else:
                block_multiplier(kind, None, values)
        return values

    @field_validator("supervise_only")
    @classmethod
    def _validate_selection(cls, values: list[str] | None) -> list[str] | None:
        if values is not None and len(set(values)) != len(values):
            raise ValueError("supervise_only must list each block type at most once")
        return values


def block_multiplier(tag: str, weight: float | None, overrides: dict[str, float] | None = None) -> float:
    """Explicit block weights are probabilities; type multipliers may amplify loss."""
    value = weight if weight is not None else (overrides or {}).get(tag, 1.0)
    if type(value) not in (int, float) or not 0 <= value <= (1.0 if weight is not None else 3.4028234663852886e38):
        raise ValueError(
            f"invalid {tag} weight: expected a finite nonnegative float32 multiplier or block weight in [0,1]"
        )
    return float(value)
