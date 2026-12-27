"""Check flat DistMuon momentum before unflattening or casting saved state."""

from collections.abc import Mapping
from typing import Any

from torch import Tensor


def validate_fqn_momentum(group: Mapping[str, Any], flat: Mapping[str, Any], *, bound: bool) -> None:
    """Check bound groups and any supplied native momentum before restore.

    Native DistMuon has no per-parameter step. A cold or older checkpoint
    need not identify every member. Once a native sibling has momentum,
    FlexShard must have initialized all its trainable members together.
    """
    members = tuple(zip(group["param_names"], group["params"], strict=True))
    # Markers establish which missing entries are errors. TorchTitan looks
    # up supplied state by FQN even when a legacy group lacks these markers.
    required = {
        name
        for name, param in members
        if bound or (param.requires_grad and f"param_groups.{name}.ns_coefficients" in flat)
    }
    if not bound and not any(f"state.{name}.momentum_buffer" in flat for name in required):
        required.clear()
    for name, param in members:
        key = f"state.{name}.momentum_buffer"
        if key not in flat:
            if name not in required:
                continue
            raise ValueError(f"DistMuon FQN checkpoint is missing parameter momentum for {name!r}")
        momentum = flat[key]
        # DTensor.shape is global, including when this rank has no rows.
        # FlexShard checks the target placement and local layout before use.
        if not isinstance(momentum, Tensor) or momentum.shape != param.shape or momentum.dtype != param.dtype:
            raise ValueError(f"DistMuon FQN checkpoint has invalid parameter momentum for {name!r}")
