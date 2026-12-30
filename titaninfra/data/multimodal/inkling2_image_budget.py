"""Compatibility entry points for the native Inkling-2-Mini patchifier."""

from collections.abc import Callable

from titaninfra.config import ImageBudgetConfig as _ImageBudgetConfig
from titaninfra.data.multimodal.image_budget import (
    ImageBudgetExceeded,
    ImageBudgetPlan,
    plan_inkling2_image_budget,
)
from titaninfra.data.multimodal.image_budget import (
    apply_image_budget as apply_inkling2_image_budget,
)
from titaninfra.data.multimodal.image_budget import (
    budget_image_bytes as _budget_image_bytes,
)

__all__ = [
    "ImageBudgetExceeded", "apply_inkling2_image_budget",
    "budget_image_bytes", "plan_inkling2_image_budget",
]


def budget_image_bytes(
    raw_images: list[bytes],
    config: _ImageBudgetConfig,
    *,
    token_limit: int,
    measure_tokens: Callable[[list], int],
) -> tuple[list[bytes], ImageBudgetPlan | None]:
    """Retain the Mini-specific signature used by training and rollout."""
    return _budget_image_bytes(
        raw_images, config, family="inkling2_loop", token_limit=token_limit, measure_tokens=measure_tokens
    )
