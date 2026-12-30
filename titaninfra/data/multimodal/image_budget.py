"""Opt-in, whole-view image sizing against the native processor's token grid."""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

from titaninfra.config import ImageBudgetConfig as _ImageBudgetConfig
from titaninfra.config import Inkling2ImageBudgetConfig as _Inkling2ImageBudgetConfig
from titaninfra.data.budget import INKLING_PATCH_SIDE, KIMI_PATCH_SIDE, KIMI_TOKEN_PIXELS
from titaninfra.data.multimodal.image_processor import inkling2_image_grid, kimi_image_grid, uses_kimi_grid
from titaninfra.data.schema import InvalidSampleError

if TYPE_CHECKING:
    from PIL import Image


class ImageBudgetExceeded(ValueError):
    """The complete image group cannot fit the remaining native prompt space."""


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
    config: _ImageBudgetConfig
    available_prompt_tokens: int
    rgb_resize: bool = False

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
            "alpha_policy": (
                "convert to RGB before Kimi resize" if self.rgb_resize else "preserve alpha for downstream processing"
            ),
            "decisions": [asdict(decision) for decision in self.decisions],
        }


def _resize_size(size: tuple[int, int], long_side: int) -> tuple[int, int]:
    width, height = size
    short, long = min(size), max(size)
    # One uniform scale, rounding the shorter dimension to the nearest pixel.
    short_side = (2 * short * long_side + long) // (2 * long)
    return (long_side, short_side) if width >= height else (short_side, long_side)


def _max_fitting(lower, upper, fits):
    # A native resize can reduce padding at the largest size (e.g. Kimi
    # 897² -> 1089 tokens, 910² -> 1024). Always try it first. If it fails,
    # keep a known-fitting lower bound throughout the search.
    if fits(upper):
        return upper
    while lower < upper:
        middle = (lower + upper + 1) // 2
        if fits(middle):
            lower = middle
        else:
            upper = middle - 1
    return lower


def plan_image_budget(
    sizes: Sequence[tuple[int, int]],
    config: _ImageBudgetConfig,
    *,
    available_prompt_tokens: int,
    measure: Callable[[int, int], ImageTokenMeasurement],
) -> ImageBudgetPlan:
    """Plan one group without altering order or dropping a view.

    Supply the measured space left for image placeholders after rendering the
    prompt (including each image marker) and reserving any response tokens.
    This budget can be smaller than the model's nominal sequence limit.
    A family adapter must measure the final image sent to its patchifier.
    On a nonmonotone grid a smaller fit need not be the largest possible.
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
        preferred = min(config.max_side, max(minimum, long))
        minimum_cost = tokens(_resize_size(size, minimum))
        preferred_cost = tokens(_resize_size(size, preferred))
        if preferred_cost < minimum_cost:
            minimum = preferred
        if min(preferred_cost, minimum_cost) > config.max_tokens_per_image:
            raise ValueError(f"image {index} cannot fit the per-image visual token budget")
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

    def fits_group(scale):
        counts = [tokens(size) for size in final_sizes(scale)]
        return max(counts, default=0) <= config.max_tokens_per_image and sum(counts) <= limit

    scale = _max_fitting(0, denominator, fits_group)
    selected = final_sizes(scale)
    remaining = limit - sum(map(tokens, selected))
    decisions = []
    for original, final, high in zip(sizes, selected, highs, strict=True):
        # The common scale can leave spare slots at a simultaneous grid jump.
        # Spend those slots in document order without displacing another view.
        count = tokens(final)
        side = max_side_fitting(original, max(final), high, min(config.max_tokens_per_image, count + remaining))
        final = _resize_size(original, side)
        width, height = final
        measurement = measure(width, height)
        remaining -= measurement.visual_tokens - count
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
        if plan.rgb_resize:
            # Kimi converts to RGB before filtering, even for transparent pixels.
            result.append(image.convert("RGB").resize(decision.resized_size, Image.Resampling.BICUBIC))
            continue
        # Convert palette and keyed transparency before filtering.
        transparent = "A" in image.getbands() or "a" in image.getbands() or "transparency" in image.info
        pixels = image.convert("RGBA" if transparent else "RGB")
        result.append(pixels.resize(decision.resized_size, resample=Image.Resampling.LANCZOS))
    return result


def _measure_inkling2(width: int, height: int) -> ImageTokenMeasurement:
    grid = inkling2_image_grid(width, height)
    return ImageTokenMeasurement(math.prod(grid), grid)


def plan_inkling2_image_budget(
    sizes: Sequence[tuple[int, int]], config: _Inkling2ImageBudgetConfig, *, available_prompt_tokens: int
) -> ImageBudgetPlan:
    """Plan Mini's padded grid before its native alpha compositing."""
    return plan_image_budget(sizes, config, available_prompt_tokens=available_prompt_tokens, measure=_measure_inkling2)


def plan_kimi_image_budget(
    sizes: Sequence[tuple[int, int]], config: _ImageBudgetConfig, *, available_prompt_tokens: int
) -> ImageBudgetPlan:
    """Plan native Kimi views. Each 2x2 group of padded patches needs one placeholder."""

    def measure(width: int, height: int) -> ImageTokenMeasurement:
        if max(width, height) > 200 * min(width, height):
            return ImageTokenMeasurement(config.max_tokens_per_image + 1)
        try:
            grid = kimi_image_grid(width, height)
        except InvalidSampleError:
            # A smaller candidate can fit the native spatial embedding table.
            return ImageTokenMeasurement(config.max_tokens_per_image + 1)
        return ImageTokenMeasurement(math.prod(grid) // 4, grid)

    if any(max(size) > 200 * min(size) for size in sizes):
        raise ValueError("Kimi-VL image aspect ratio exceeds 200")
    plan = plan_image_budget(sizes, config, available_prompt_tokens=available_prompt_tokens, measure=measure)
    for view in plan.decisions:
        # Admission reserves source and padded output pixels. Don't materialize
        # an enlarged intermediate that the native processor would shrink again.
        if view.transform == "upsample" and math.prod(view.resized_size) > view.visual_tokens * KIMI_TOKEN_PIXELS:
            raise ValueError("Kimi-VL minimum side requires upsampling beyond the native grid")
    return replace(plan, rgb_resize=True)


def budget_image_bytes(
    raw_images: list[bytes],
    config: _ImageBudgetConfig,
    *,
    family: str,
    token_limit: int,
    measure_tokens: Callable[[list], int],
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
) -> tuple[list[bytes], ImageBudgetPlan | None]:
    """Reserve the entire rendered row using one visual placeholder per view.

    The caller reserves response space before passing the sequence limit.
    Only the number of visual placeholders may change in the final render.
    """
    if type(token_limit) is not int or token_limit < 1:
        raise ValueError("expected a positive integer token_limit after reserving the response")
    mini = family == "inkling2_loop"
    mini_config = _Inkling2ImageBudgetConfig.model_validate(config.model_dump()) if mini else None
    if not mini and not uses_kimi_grid(family, min_pixels, max_pixels):
        raise ValueError("image_budget requires Mini or native Kimi-VL grid; custom smart_resize may change the grid")
    if not raw_images:
        return [], None

    import torch
    from PIL import Image

    with ExitStack() as sources:
        try:
            images = [sources.enter_context(Image.open(io.BytesIO(raw))) for raw in raw_images]
            if any(getattr(im, "n_frames", 1) != 1 for im in images):
                raise InvalidSampleError("image budgeting requires single-frame images")
            if mini:
                cell = torch.zeros(1, INKLING_PATCH_SIDE, INKLING_PATCH_SIDE, 3), torch.tensor([1, 1, 1])
            else:
                cell = torch.zeros(4, 3 * KIMI_PATCH_SIDE**2, dtype=torch.float32), torch.tensor([1, 2, 2])
            count = measure_tokens([cell] * len(images))
            if type(count) is not int or count < len(images):
                raise ValueError("invalid native image token measurement")
            if count > token_limit:
                raise ImageBudgetExceeded("complete text, image markers and one token per view exceed the token limit")
            remaining = token_limit - count + len(images)
            sizes = [image.size for image in images]
            try:
                if mini_config is not None:
                    plan = plan_inkling2_image_budget(sizes, mini_config, available_prompt_tokens=remaining)
                else:
                    plan = plan_kimi_image_budget(sizes, config, available_prompt_tokens=remaining)
            except ValueError as exc:
                raise ImageBudgetExceeded(str(exc)) from exc

            encoded = []
            images = apply_image_budget(images, plan)
            for raw, image, view in zip(raw_images, images, plan.decisions, strict=True):
                if mini:
                    # Preserve Mini's existing lossless RGBA handoff, including unscaled views.
                    pixels = image.convert("RGBA")
                elif view.transform == "unchanged":
                    encoded.append(raw)
                    continue
                else:
                    pixels = image
                pixels.info.clear()
                buffer = io.BytesIO()
                pixels.save(buffer, format="PNG")
                encoded.append(buffer.getvalue())
        except (OSError, Image.DecompressionBombError) as exc:
            raise InvalidSampleError("invalid image for native image budgeting") from exc
    return encoded, plan
