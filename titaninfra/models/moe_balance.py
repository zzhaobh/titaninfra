"""Runtime adapter for family-level MoE balance settings and private extensions."""

from titaninfra.config._moe_balance import _REGISTRY, MoEBalanceSpec, get_moe_balance, resolve_coefficients

__all__ = ["MoEBalanceSpec", "get_moe_balance", "register_moe_balance", "resolve_balance", "resolve_gamma_at"]


def register_moe_balance(family: str, spec: MoEBalanceSpec) -> None:
    """Register a family specification and reject duplicate registration."""
    if family in _REGISTRY:
        raise ValueError(f"MoE balance spec for family {family!r} already registered")
    _REGISTRY[family] = spec


def resolve_balance(family: str, model_config) -> MoEBalanceSpec:
    """Apply the same checks to runtime adapters that supply a partial configuration."""
    return resolve_coefficients(
        family,
        bias_gamma=getattr(model_config, "moe_load_balance_coeff", None),
        aux_coeff=getattr(model_config, "moe_aux_loss_coeff", None),
    )


def resolve_gamma_at(
    step: int,
    base_gamma: float | None,
    *,
    calibration_steps: int,
    calibration_multiplier: float,
    freeze_after: int | None,
) -> float | None:
    """Resolve effective bias gamma for a 1-based training step.

    None disables bias updates. Otherwise late freezing takes precedence,
    followed by the cold-start calibration multiplier, then the base value.
    """
    if base_gamma is None:
        return None
    if freeze_after is not None and step > freeze_after:
        return 0.0
    if calibration_steps and step <= calibration_steps:
        return base_gamma * calibration_multiplier
    return base_gamma
