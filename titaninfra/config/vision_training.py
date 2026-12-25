"""Stage-local vision controls kept independent of the training model registry."""

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from titaninfra.config._base import ConfigModel


class VisionGroupTrainingConfig(ConfigModel):
    """Optional freeze and scheduled-base LR multiplier for one vision group."""

    model_config = ConfigDict(frozen=True, strict=True)
    freeze: bool | None = Field(
        default=None,
        description="Freeze the entire group when true, train it when false, or inherit the stage default when null.",
    )
    lr_multiplier: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Positive finite factor on the group's scheduled base LR. Explicit freeze=True takes precedence "
            "and keeps the multiplier inactive until the group is unfrozen."
        ),
    )

    @model_validator(mode="after")
    def _require_option(self):
        if self.freeze is None and self.lr_multiplier is None:
            raise ValueError("a vision group requires freeze or lr_multiplier")
        return self


class VisionTrainingConfig(ConfigModel):
    """Stage-local vision training controls. An omitted group inherits the stage."""

    model_config = ConfigDict(frozen=True, strict=True)
    backbone: VisionGroupTrainingConfig | None = Field(
        default=None, description="Controls the model-declared vision backbone excluding any nested connector."
    )
    connector: VisionGroupTrainingConfig | None = Field(
        default=None, description="Controls the model-declared vision merger or independent projector."
    )

    def lr_multiplier_for(self, group: Literal["backbone", "connector"], *, frozen_by_default: bool) -> float | None:
        """Return the active group's multiplier, or None when it has no optimizer state."""
        if group == "backbone":
            option = self.backbone
        elif group == "connector":
            option = self.connector
        else:
            raise ValueError(f"Unknown vision group {group!r}")
        if option is None:
            return None if frozen_by_default else 1.0
        if option.freeze is True:
            return None
        if option.freeze is None and frozen_by_default:
            if option.lr_multiplier is not None:
                raise ValueError(f"{group} LR multiplier requires an active group or explicit freeze")
            return None
        return option.lr_multiplier if option.lr_multiplier is not None else 1.0
