"""Keep live optimizer settings and apply the resumed schedule before the next step."""

import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from torch import Tensor
from torch.optim.lr_scheduler import LRScheduler
from torchtitan.components.optim import DistMuon
from torchtitan.components.optim import OptimizersContainer as _OptimizersContainer
from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer as _LRSchedulersContainer

from titaninfra.optimizers._dist_muon_state import validate_fqn_momentum

logger = logging.getLogger(__name__)


def current_learning_rates(schedulers: Iterable[LRScheduler]) -> dict[str, float]:
    """Snapshot live group LRs before the optimizer and scheduler advance."""
    rates: dict[str, list[float]] = defaultdict(list)
    for scheduler in schedulers:
        optimizer = scheduler.optimizer
        host_lrs = None
        for index, group in enumerate(optimizer.param_groups):
            if not group["params"]:
                continue
            rate = group["lr"]
            if isinstance(rate, Tensor) and rate.device.type != "cpu":
                # Captured optimizers update a device tensor in place. TorchTitan
                # retains the corresponding host values on step and restore.
                if host_lrs is None:
                    read_host_lrs = getattr(scheduler, "get_last_host_lrs", None)
                    if read_host_lrs is None:
                        raise RuntimeError("device learning rates require a host mirror")
                    host_lrs = read_host_lrs()
                rate = host_lrs[index]
                if isinstance(rate, Tensor):
                    raise TypeError("captured learning rates require a host scalar")
            rates[type(optimizer).__name__].append(float(rate))

    # A layer override may create another optimizer or another group in one
    # optimizer. Give either representation one stable, flat group index.
    metrics = {}
    for name, values in rates.items():
        if len(values) == 1:
            metrics[f"lr/{name}"] = values[0]
        else:
            for index, value in enumerate(values):
                metrics[f"lr/{name}/{index}"] = value
    return metrics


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
                if isinstance(optimizer, DistMuon):
                    validate_fqn_momentum(group, state_dict, bound=False)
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

    def get_metrics(self) -> dict[str, float]:
        return current_learning_rates(self.schedulers)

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
