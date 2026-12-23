"""Opt-in image sizing for multimodal models with a monotone token grid."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from PIL import Image


class ImageBudgetConfig(BaseModel):
    """Limits for one ordered group of prompt images."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    min_side: int = Field(ge=1, description="Positive minimum pixel length of either side after resizing.")
    max_side: int = Field(ge=1, description="Pixel ceiling on either side, at least min_side.")
    max_tokens_per_image: int = Field(ge=1, description="Positive per-image placeholder limit after grid padding.")
    max_tokens_total: int = Field(ge=1, description="Shared placeholder limit, also bounded by remaining prompt space.")

    @model_validator(mode="after")
    def _validate_limits(self):
        if self.min_side > self.max_side:
            raise ValueError("min_side cannot exceed max_side")
        return self


@dataclass(frozen=True)
class ImageTokenMeasurement:
    visual_tokens: int
    grid_thw: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class ImageDecision:
    original_size: tuple[int, int]
    resized_size: tuple[int, int]
    grid_thw: tuple[int, int, int] | None
    visual_tokens: int
    transform: str
    scale_xy: tuple[float, float]

    def map_point(self, x: float, y: float, *, inverse: bool = False) -> tuple[float, float]:
        """Map continuous pixel-edge coordinates; two mapped corners give a box."""
        width, height = self.resized_size if inverse else self.original_size
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= width and 0 <= y <= height):
            raise ValueError("point is outside the image's pixel-edge coordinates")
        target_w, target_h = self.original_size if inverse else self.resized_size
        return x / width * target_w, y / height * target_h


@dataclass(frozen=True)
class ImageBudgetPlan:
    decisions: tuple[ImageDecision, ...]
    config: ImageBudgetConfig
    available_prompt_tokens: int

    @property
    def visual_tokens(self) -> int:
        return sum(decision.visual_tokens for decision in self.decisions)

    @property
    def effective_token_limit(self) -> int:
        return min(self.config.max_tokens_total, self.available_prompt_tokens)

    def audit(self) -> dict:
        return {
            "schema_version": 1,
            "available_prompt_tokens": self.available_prompt_tokens,
            "config": self.config.model_dump(),
            "effective_token_limit": self.effective_token_limit,
            "visual_tokens": self.visual_tokens,
            "alpha_policy": "preserve alpha for downstream processing",
            "decisions": [asdict(decision) for decision in self.decisions],
        }


def _resize_size(size: tuple[int, int], long_side: int) -> tuple[int, int]:
    width, height = size
    short, long = min(size), max(size)
    # One uniform scale, rounding the shorter dimension to the nearest pixel.
    short_side = (2 * short * long_side + long) // (2 * long)
    return (long_side, short_side) if width >= height else (short_side, long_side)


def _max_fitting(lower, upper, fits):
    # lower is already known to fit, and token counts are monotone.
    while lower < upper:
        middle = (lower + upper + 1) // 2
        if fits(middle):
            lower = middle
        else:
            upper = middle - 1
    return lower


def plan_image_budget(
    sizes: Sequence[tuple[int, int]],
    config: ImageBudgetConfig,
    *,
    available_prompt_tokens: int,
    measure: Callable[[int, int], ImageTokenMeasurement],
) -> ImageBudgetPlan:
    """Plan one group without altering order or dropping a view.

    Supply the measured space left for image placeholders after rendering the
    prompt (including each image marker) and reserving any response tokens.
    This budget can be smaller than the model's nominal sequence limit.
    A family adapter must measure the final image sent to its patchifier;
    the measured token count must be monotone along aspect-preserving sizes.
    """
    if type(available_prompt_tokens) is not int or available_prompt_tokens < 0:
        raise ValueError("available_prompt_tokens must be a nonnegative integer")

    def tokens(size):
        return measure(*size).visual_tokens

    def max_side_fitting(size, lower, upper, token_limit):
        return _max_fitting(lower, upper, lambda side: tokens(_resize_size(size, side)) <= token_limit)

    sizes = tuple(tuple(size) for size in sizes)
    lows, highs = [], []
    for index, size in enumerate(sizes):
        if len(size) != 2 or any(type(n) is not int or n < 1 for n in size):
            raise ValueError(f"image {index} needs positive integer (width, height)")
        short, long = min(size), max(size)
        # Smallest long side whose rounded short side reaches min_side.
        numerator = (2 * config.min_side - 1) * long
        minimum = (numerator + 2 * short - 1) // (2 * short)
        if minimum > config.max_side:
            raise ValueError(f"image {index} aspect ratio cannot fit the side limits without stretching")
        if tokens(_resize_size(size, minimum)) > config.max_tokens_per_image:
            raise ValueError(f"image {index} cannot fit the per-image visual token budget")
        preferred = min(config.max_side, max(minimum, long))
        maximum = max_side_fitting(size, minimum, preferred, config.max_tokens_per_image)
        lows.append(minimum)
        highs.append(maximum)

    limit = min(config.max_tokens_total, available_prompt_tokens)
    if sum(tokens(_resize_size(size, low)) for size, low in zip(sizes, lows, strict=True)) > limit:
        raise ValueError("image group cannot fit the visual token budget without dropping an image")
    denominator = max(highs, default=1)

    def final_sizes(scale):
        return [
            _resize_size(size, max(low, high * scale // denominator))
            for size, low, high in zip(sizes, lows, highs, strict=True)
        ]

    scale = _max_fitting(0, denominator, lambda candidate: sum(map(tokens, final_sizes(candidate))) <= limit)
    selected = final_sizes(scale)
    remaining = limit - sum(map(tokens, selected))
    decisions = []
    for original, final, high in zip(sizes, selected, highs, strict=True):
        # The common scale can leave spare slots at a simultaneous grid jump.
        # Spend those slots in document order without displacing another view.
        count = tokens(final)
        side = max_side_fitting(original, max(final), high, count + remaining)
        final = _resize_size(original, side)
        remaining -= tokens(final) - count
        width, height = final
        measurement = measure(width, height)
        transform = "unchanged" if original == final else "upsample" if max(final) > max(original) else "downsample"
        decisions.append(
            ImageDecision(
                original,
                final,
                measurement.grid_thw,
                measurement.visual_tokens,
                transform,
                (width / original[0], height / original[1]),
            )
        )
    return ImageBudgetPlan(tuple(decisions), config, available_prompt_tokens)


def apply_image_budget(images: Sequence[Image.Image], plan: ImageBudgetPlan) -> list[Image.Image]:
    """Apply a size plan to decoded PIL images in their original order."""
    from PIL import Image

    if len(images) != len(plan.decisions):
        raise ValueError("image count differs from the visual budget plan")
    for image, decision in zip(images, plan.decisions, strict=True):
        if image.size != decision.original_size:
            raise ValueError("image dimensions or order differ from the visual budget plan")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("image budgeting requires a single-frame PIL image")
    result = []
    for image, decision in zip(images, plan.decisions, strict=True):
        if decision.transform == "unchanged":
            result.append(image)
            continue
        # Convert palette and keyed transparency before filtering.
        transparent = "A" in image.getbands() or "a" in image.getbands() or "transparency" in image.info
        pixels = image.convert("RGBA" if transparent else "RGB")
        result.append(pixels.resize(decision.resized_size, resample=Image.Resampling.LANCZOS))
    return result
