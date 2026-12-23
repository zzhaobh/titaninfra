"""Shared Inkling Mini recipe defaults and physical language-layer LR rules."""

import math
import warnings
from typing import Annotated

from pydantic import Field, StrictBool, validate_call

from .flavors import MODEL_FLAVORS

# These are recipe budgets, independent of the model's architectural limit.
# A response includes generated reasoning. The rendered prompt must also fit.
MINI_CONTEXT_TOKENS = 32_768
MINI_RESPONSE_TOKENS = 16_384

_Multiplier = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
_GATE = r"feed_forward\.router\.gate\.weight$"


@validate_call
def layer_lr_overrides(
    flavor: str,
    *,
    loop_lr_multiplier: _Multiplier | None = 0.5,
    router_lr_multiplier: _Multiplier | None = None,
    freeze_router: StrictBool = False,
) -> dict[str, float] | None:
    """Build disjoint patterns for train.layer_lr_overrides.

    Both multipliers are finite and positive and apply to each optimizer's
    scheduled base rate. None omits that rule. Freeze the physical gate in
    ModelConfig as well when freeze_router is true. A frozen weight has no
    optimizer state. Repeated visits to one parameter do not create groups.
    """
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown Inkling loop flavor {flavor!r}")
    shape = MODEL_FLAVORS[flavor]
    loop = shape.loop
    if not 0 <= loop.start < loop.end <= shape.num_layers or loop.passes <= 1:
        raise ValueError(f"Invalid shared loop metadata for {flavor}")
    if freeze_router and router_lr_multiplier is not None:
        warnings.warn("freeze_router takes precedence over router_lr_multiplier", UserWarning, stacklevel=2)
        router_lr_multiplier = None

    def layers(indices):
        return r"^layers\.(?:" + "|".join(map(str, indices)) + r")\."

    core = layers(range(loop.start, loop.end))
    rules = {}
    if router_lr_multiplier is not None:
        # One rule per intersection so even first-match optimizers compose
        # both multipliers exactly once and preserve the optimizer family.
        outside = [i for i in range(shape.num_layers) if not loop.start <= i < loop.end]
        if outside:
            rules[layers(outside) + _GATE] = router_lr_multiplier
        product = router_lr_multiplier * (loop_lr_multiplier if loop_lr_multiplier is not None else 1.0)
        if not math.isfinite(product) or product <= 0:
            raise ValueError("combined loop and router LR multiplier must be finite and positive")
        rules[core + _GATE] = product
    if loop_lr_multiplier is not None:
        suffix = f"(?!{_GATE})" if router_lr_multiplier is not None or freeze_router else ""
        rules[core + suffix] = loop_lr_multiplier
    return rules or None
