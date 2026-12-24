"""Check flat DistMuon momentum before unflattening or casting saved state."""

from collections.abc import Mapping
from typing import Any

from torch import Tensor


def validate_fqn_momentum(group: Mapping[str, Any], flat: Mapping[str, Any], *, bound: bool) -> None:
    """Check the sealed Mini group or identified members of a native K3 group.

    Native DistMuon has no per-parameter step. A cold or older checkpoint
    need not identify every member. Once a native sibling has momentum,
    FlexShard must have initialized all its trainable members together.
    """
    members = tuple(zip(group["param_names"], group["params"], strict=True))
    if not bound:
        members = tuple(
            (name, param)
            for name, param in members
            if param.requires_grad and f"param_groups.{name}.ns_coefficients" in flat
        )
        if not any(f"state.{name}.momentum_buffer" in flat for name, _ in members):
            return
    for name, param in members:
        key = f"state.{name}.momentum_buffer"
        if key not in flat:
            raise ValueError(f"DistMuon FQN checkpoint is missing parameter momentum for {name!r}")
        momentum = flat[key]
        # DTensor.shape is global, including when this rank has no rows.
        # FlexShard checks the target placement and local layout before use.
        if not isinstance(momentum, Tensor) or momentum.shape != param.shape or momentum.dtype != param.dtype:
            raise ValueError(f"DistMuon FQN checkpoint has invalid parameter momentum for {name!r}")
