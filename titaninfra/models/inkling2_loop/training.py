"""Shared budgets and LR rules for Inkling training jobs."""

from titaninfra.config import inkling2_loop_settings

# These are recipe budgets, independent of the model's architectural limit.
# A response includes generated reasoning. The rendered prompt must also fit.
MINI_CONTEXT_TOKENS = 32_768
MINI_RESPONSE_TOKENS = 16_384


def layer_lr_overrides(
    flavor: str,
    *,
    loop_lr_multiplier: float | None = 0.5,
    router_lr_multiplier: float | None = None,
    freeze_router: bool = False,
) -> dict[str, float] | None:
    """Return the same physical-layer overrides used by CPU recipe previews."""
    return inkling2_loop_settings(
        flavor,
        loop_lr_multiplier=loop_lr_multiplier,
        router_lr_multiplier=router_lr_multiplier,
        freeze_router=freeze_router,
    ).layer_lr_overrides
