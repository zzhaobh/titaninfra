"""Stage-local vision controls kept independent of the training model registry."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VisionGroupTrainingConfig(BaseModel):
    """Optional freeze and scheduled-base LR multiplier for one vision group."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    freeze: bool | None = Field(
        default=None,
        description="Freeze the entire group when true, train it when false, or inherit the stage default when null.",
    )
    lr_multiplier: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Positive finite factor on this group's scheduled optimizer base LR. A frozen group has no LR.",
    )

    @model_validator(mode="after")
    def _require_option(self):
        if self.freeze is None and self.lr_multiplier is None:
            raise ValueError("a vision group requires freeze or lr_multiplier")
        return self


class VisionTrainingConfig(BaseModel):
    """Stage-local vision training controls. An omitted group inherits the stage."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    backbone: VisionGroupTrainingConfig | None = Field(
        default=None, description="Controls the model-declared vision backbone excluding any nested connector."
    )
    connector: VisionGroupTrainingConfig | None = Field(
        default=None, description="Controls the model-declared vision merger or independent projector."
    )
