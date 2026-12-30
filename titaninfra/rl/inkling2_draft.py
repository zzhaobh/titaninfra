"""Mini rollout coverage and compatibility imports for existing DSpark callers."""

from titaninfra.speculative.checkpoint import (
    MINI_CONFIG_SHA256,
    MINI_DRAFT_SHA256,
    MINI_DRAFT_TENSOR_COUNT,
    Inkling2DraftAssets,
    _draft_shapes,
    draft_recipe_sha256,
    inspect_inkling2_draft,
)

__all__ = [
    "MINI_CONFIG_SHA256",
    "MINI_DRAFT_SHA256",
    "MINI_DRAFT_TENSOR_COUNT",
    "Inkling2DraftAssets",
    "_draft_shapes",
    "draft_recipe_sha256",
    "inspect_inkling2_draft",
    "is_full_mini_draft_count",
]


def is_full_mini_draft_count(value: object) -> bool:
    """Check the number of private BF16 source tensors compared by one TP1 worker."""
    return type(value) is int and value == MINI_DRAFT_TENSOR_COUNT
