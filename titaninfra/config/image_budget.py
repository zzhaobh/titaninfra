"""Prompt image sizing limits, independent of the image processor and training runtime."""

from typing import Self

from pydantic import ConfigDict, Field, model_validator

from titaninfra.config._base import ConfigModel
from titaninfra.data.budget import INKLING_PATCH_SIDE


class ImageBudgetConfig(ConfigModel):
    """Limits for one ordered group of prompt images."""

    model_config = ConfigDict(frozen=True, strict=True)
    min_side: int = Field(ge=1, description="Positive minimum pixel length of either side after resizing.")
    max_side: int = Field(ge=1, description="Pixel ceiling on either side, at least min_side.")
    max_tokens_per_image: int = Field(ge=1, description="Positive per-image placeholder limit after grid padding.")
    max_tokens_total: int = Field(ge=1, description="Shared placeholder limit, also bounded by remaining prompt space.")

    @model_validator(mode="after")
    def _validate_limits(self) -> Self:
        if self.min_side > self.max_side:
            raise ValueError(f"min_side={self.min_side} cannot exceed max_side={self.max_side} pixels")
        return self


class Inkling2ImageBudgetConfig(ImageBudgetConfig):
    """Mini image bounds from the model card and configurable token limits."""

    min_side: int = Field(40, ge=40, le=4096, description="Smallest resized side in pixels, 40 to 4096.")
    max_side: int = Field(4096, ge=40, le=4096, description="Largest resized side in pixels, min_side to 4096.")
    max_tokens_per_image: int = Field(1024, ge=1, description="Positive limit on padded 40-pixel cells per image.")
    max_tokens_total: int = Field(2048, ge=1, description="Positive cell limit across all views in one sequence.")

    @model_validator(mode="after")
    def _validate_minimum_grid(self) -> Self:
        cells = (self.min_side + INKLING_PATCH_SIDE - 1) // INKLING_PATCH_SIDE
        required = cells * cells
        if required > min(self.max_tokens_per_image, self.max_tokens_total):
            raise ValueError(
                f"min_side={self.min_side} pixels needs at least {required} tokens for one minimum-sized image. "
                f"Set both max_tokens_per_image={self.max_tokens_per_image} and "
                f"max_tokens_total={self.max_tokens_total} to at least {required} or reduce min_side."
            )
        return self
