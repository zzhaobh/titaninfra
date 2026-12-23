"""Image budget adapter for the native Inkling-2-Mini patchifier."""

import io
from collections.abc import Callable, Sequence
from contextlib import ExitStack

from pydantic import Field, model_validator

from titaninfra.data.multimodal.image_budget import (
    ImageBudgetConfig,
    ImageBudgetPlan,
    ImageTokenMeasurement,
    plan_image_budget,
)
from titaninfra.data.multimodal.image_budget import (
    apply_image_budget as apply_inkling2_image_budget,
)
from titaninfra.data.multimodal.image_processor import estimate_image_tokens
from titaninfra.data.schema import InvalidSampleError

_PATCH_SIDE = 40

__all__ = [
    "ImageBudgetExceeded", "Inkling2ImageBudgetConfig", "apply_inkling2_image_budget",
    "budget_image_bytes", "plan_inkling2_image_budget",
]


class ImageBudgetExceeded(ValueError):
    """The complete image group cannot fit the remaining native prompt space."""


def _measure(width: int, height: int) -> ImageTokenMeasurement:
    grid = (1, (height + _PATCH_SIDE - 1) // _PATCH_SIDE, (width + _PATCH_SIDE - 1) // _PATCH_SIDE)
    return ImageTokenMeasurement(estimate_image_tokens(width, height, family="inkling2_loop"), grid)


class Inkling2ImageBudgetConfig(ImageBudgetConfig):
    """Mini image bounds from the model card and configurable token limits."""

    min_side: int = Field(40, ge=40, le=4096, description="Smallest resized side in pixels, 40 to 4096.")
    max_side: int = Field(4096, ge=40, le=4096, description="Largest resized side in pixels, min_side to 4096.")
    max_tokens_per_image: int = Field(1024, ge=1, description="Positive limit on padded 40-pixel cells per image.")
    max_tokens_total: int = Field(2048, ge=1, description="Positive cell limit across all views in one sequence.")

    @model_validator(mode="after")
    def _validate_minimum_grid(self):
        if _measure(self.min_side, self.min_side).visual_tokens > min(self.max_tokens_per_image, self.max_tokens_total):
            raise ValueError("visual token limits cannot fit even one minimum-sized image")
        return self


def plan_inkling2_image_budget(
    sizes: Sequence[tuple[int, int]], config: Inkling2ImageBudgetConfig, *, available_prompt_tokens: int
) -> ImageBudgetPlan:
    """Plan Mini's 40-pixel grid; the patchifier handles padding and alpha composition."""
    return plan_image_budget(sizes, config, available_prompt_tokens=available_prompt_tokens, measure=_measure)


def budget_image_bytes(
    raw_images: list[bytes],
    config: ImageBudgetConfig,
    *,
    token_limit: int,
    measure_tokens: Callable[[list], int],
) -> tuple[list[bytes], ImageBudgetPlan | None]:
    """Size all views using an exact native render with one placeholder per view.

    The caller reserves any response space before passing the positive sequence
    limit. The measurement callback must encode the complete row without truncation.
    The original media order and alpha channel survive a lossless PNG handoff.
    """
    if type(token_limit) is not int or token_limit < 1:
        raise ValueError("expected a positive integer token_limit after reserving the response")
    policy = Inkling2ImageBudgetConfig.model_validate(config.model_dump())
    if not raw_images:
        return [], None
    import torch
    from PIL import Image

    with ExitStack() as sources:
        try:
            images = [sources.enter_context(Image.open(io.BytesIO(raw))) for raw in raw_images]
            if any(getattr(im, "n_frames", 1) != 1 for im in images):
                raise ValueError("image budgeting requires single-frame images")
            # The same marker and wrappers appear in the final render. Only the
            # cell counts vary, so one cell per image is sufficient for sizing.
            cell = torch.zeros(1, _PATCH_SIDE, _PATCH_SIDE, 3), torch.tensor([1, 1, 1])
            count = measure_tokens([cell] * len(images))
            if type(count) is not int or count < len(images):
                raise ValueError("invalid native image token measurement")
            try:
                plan = plan_inkling2_image_budget(
                    [im.size for im in images], policy, available_prompt_tokens=token_limit - count + len(images)
                )
            except ValueError as exc:
                raise ImageBudgetExceeded(str(exc)) from exc
            encoded = []
            for image in apply_inkling2_image_budget(images, plan):
                rgba = image.convert("RGBA")
                rgba.info.clear()
                buffer = io.BytesIO()
                rgba.save(buffer, format="PNG")
                encoded.append(buffer.getvalue())
        except (OSError, Image.DecompressionBombError) as exc:
            raise InvalidSampleError("invalid image for native image budgeting") from exc
    return encoded, plan
