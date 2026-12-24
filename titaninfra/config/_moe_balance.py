"""Family defaults and override checks shared by configuration and runtime model builders."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.train import TrainConfig


@dataclass(frozen=True)
class MoEBalanceSpec:
    """A missing coefficient means the family exposes no override for that mechanism."""

    bias_gamma: float | None = None
    aux_coeff: float | None = None
    aux_scope: Literal["sequence", "global"] = "sequence"


_NONE = MoEBalanceSpec()
# Previous adapters advertised a nonzero weight but never connected it to
# the training loss. Preserve the objective of recipes that omit the field.
_DEEPSEEK = MoEBalanceSpec(bias_gamma=1e-3, aux_coeff=0.0)
_REGISTRY = {
    "deepseek_v3": _DEEPSEEK,
    "deepseek_v4": _DEEPSEEK,
    "inkling2_loop": MoEBalanceSpec(bias_gamma=1e-3),
}
# Private adapters registered later can use their own bias implementation.
_TORCHTITAN_BIAS_FAMILIES = frozenset(_REGISTRY)


def get_moe_balance(family: str) -> MoEBalanceSpec:
    """Return the family defaults without importing model implementations."""
    return _REGISTRY.get(family, _NONE)


def validate_bias_schedule(model: "ModelConfig", train: "TrainConfig") -> None:
    """Allow LR-only calibration when expert bias is absent or frozen."""
    schedule = train.moe_bias_schedule
    if schedule is None:
        return
    if model.freeze_expert_bias:
        reason = "model.freeze_expert_bias=True already disables expert bias updates"
    elif get_moe_balance(model.family).bias_gamma is None:
        reason = f"model.name={model.name!r} has no expert bias"
    else:
        return
    if schedule.freeze_after is not None:
        raise ValueError(
            f"{reason}. Set train.moe_bias_schedule.freeze_after=None instead of {schedule.freeze_after}."
        )
    if schedule.calibration_multiplier != type(schedule).model_fields["calibration_multiplier"].default:
        raise ValueError(
            f"{reason}. Remove train.moe_bias_schedule.calibration_multiplier={schedule.calibration_multiplier} "
            "and use calibration_steps alone for zero-LR steps."
        )


def resolve_coefficients(family: str, *, bias_gamma: float | None, aux_coeff: float | None) -> MoEBalanceSpec:
    base = get_moe_balance(family)
    if bias_gamma is None and aux_coeff is None:
        return base
    if bias_gamma is not None and base.bias_gamma is None:
        raise ValueError(
            f"moe_load_balance_coeff={bias_gamma!r} requires expert-bias feedback. "
            f"Leave it unset for model family {family!r}."
        )
    if aux_coeff is not None and base.aux_coeff is None:
        raise ValueError(
            f"moe_aux_loss_coeff={aux_coeff!r} requires a configurable MoE auxiliary loss. "
            f"Leave it unset for model family {family!r}."
        )
    # TorchTitan requires a positive coefficient to create the bias buffer.
    # An optional freeze_after schedule can set it to zero after construction.
    if family in _TORCHTITAN_BIAS_FAMILIES and bias_gamma is not None and bias_gamma <= 0:
        raise ValueError(
            f"{family} requires moe_load_balance_coeff > 0 to retain the expert bias buffer. "
            "To disable updates, omit moe_load_balance_coeff and set freeze_expert_bias=True."
        )
    return replace(
        base,
        bias_gamma=base.bias_gamma if bias_gamma is None else bias_gamma,
        aux_coeff=base.aux_coeff if aux_coeff is None else aux_coeff,
    )
