"""Keep live optimizer settings and apply the resumed schedule before the next step."""

import logging
from dataclasses import dataclass
from typing import Any

from torch import Tensor
from torchtitan.components.optim import OptimizersContainer as _OptimizersContainer
from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer as _LRSchedulersContainer

logger = logging.getLogger(__name__)


class OptimizersContainer(_OptimizersContainer):
    """Load FQN-keyed moments with the current recipe's parameter groups."""

    @dataclass(kw_only=True, slots=True)
    class Config(_OptimizersContainer.Config):
        pass

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # TorchTitan 0.5 reads each group's settings from its first FQN. Overlay
        # only those entries, leaving caller-owned metadata and tensors intact.
        # Let TorchTitan handle dtype, placement and optimizer-specific hooks.
        flat = state_dict.copy()
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                prefix = f"param_groups.{group['param_names'][0]}."
                changed = []
                for name, value in group.items():
                    if name in ("params", "param_names", "capturable"):
                        continue
                    key = prefix + name
                    if name != "lr" and key in flat and flat[key] != value:
                        changed.append(name)
                    flat[key] = value
                if changed:
                    logger.warning("Using configured %s for %s", ", ".join(changed), prefix)
        super().load_state_dict(flat)


class LRSchedulersContainer(_LRSchedulersContainer):
    """Synchronize the scheduler's recomputed rates with the live optimizer."""

    @dataclass(kw_only=True, slots=True)
    class Config(_LRSchedulersContainer.Config):
        pass

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        # Optimizer.step runs before scheduler.step. Keep graph-captured LR
        # tensors at the same address and use the newly computed host values.
        for scheduler in self.schedulers:
            for group, rate in zip(scheduler.optimizer.param_groups, scheduler.get_last_host_lrs(), strict=True):
                if isinstance(group["lr"], Tensor):
                    group["lr"].fill_(rate)
                else:
                    group["lr"] = rate
