"""Assign a separate base LR to private predictors inside the native AdamW update."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from torchtitan.components.optim import AdamW
from torchtitan.components.optim.optimizer import BaseOptimizer

from titaninfra.config.mtp import materialized_prediction_depth
from titaninfra.optimizers.resume import OptimizersContainer

if TYPE_CHECKING:
    from torch import nn
    from torch.optim import Optimizer


def _private_parameters(model: nn.Module) -> frozenset[int]:
    """Resolve the registered prediction subtree after wrapping and exclude every external alias."""
    materialized_prediction_depth(model)
    layers = model.mtp_layers
    roots = tuple(f"{name}." for name, module in model.named_modules(remove_duplicate=False) if module is layers)
    if not roots:
        raise ValueError("Explicit mtp.lr requires a registered prediction layer container")
    private = {id(param) for param in layers.parameters() if param.requires_grad}
    for name, param in model.named_parameters(remove_duplicate=False):
        if not name.startswith(roots):
            private.discard(id(param))
    if not private:
        raise ValueError("Explicit mtp.lr requires trainable private prediction parameters")
    return frozenset(private)


def validate_prediction_rates(model: nn.Module, optimizers: list[Optimizer], state: dict[str, Any]) -> None:
    """Verify private base rates before the native loader overlays live group settings.

    A previously separate group can merge back into the trunk when a
    recipe drops mtp.lr. Check every private FQN, including non-leading
    members. Unscheduled optimizers store just the constant lr.
    """
    private = _private_parameters(model)
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            field = "initial_lr" if "initial_lr" in group else "lr"
            for name, param in zip(group["param_names"], group["params"], strict=True):
                if id(param) not in private:
                    continue
                saved = state.get(f"param_groups.{name}.{field}")
                if type(saved) not in (int, float) or saved != group[field]:
                    raise ValueError(
                        f"Saved MTP {field} for {name} is {saved!r}, expected {group[field]!r}. "
                        "Restore the original optimizer and mtp.lr or start from weights only."
                    )


@dataclass(kw_only=True, slots=True)
class _PredictionRule(BaseOptimizer.Config):
    """Split a group after native first-match selection, before AdamW allocates any slots."""

    entry: AdamW.Config
    private: frozenset[int]
    rate: float

    def build(self, *, params: list[dict[str, Any]], parallelism_context=None) -> AdamW:
        (group,) = params
        if any(id(param) in self.private for param in group["params"]):
            main = {**group, "params": [], "param_names": []}
            head = {**group, "params": [], "param_names": [], "lr": self.rate}
            for name, param in zip(group["param_names"], group["params"], strict=True):
                owner = head if id(param) in self.private else main
                owner["params"].append(param)
                owner["param_names"].append(name)
            params = [main, head] if main["params"] else [head]
        return self.entry.build(params=params, parallelism_context=parallelism_context)


@dataclass(kw_only=True, slots=True)
class BuiltinAdamWConfig(OptimizersContainer.Config):
    """Keep only recipe rates on the config. Recompute physical ownership on each build."""

    prediction_rates: tuple[float, ...]

    def build(self, *, model_parts: list[nn.Module], **kwargs: Any) -> OptimizersContainer:
        if len(model_parts) != 1:
            raise ValueError("Explicit mtp.lr requires a single model part")
        private = _private_parameters(model_parts[0])
        rules = []
        for entry, rate in zip(self.optimizers, self.prediction_rates, strict=True):
            if not isinstance(entry, AdamW.Config) or not math.isfinite(rate) or rate < 0:
                raise ValueError("Explicit mtp.lr requires finite nonnegative AdamW group rates")
            rules.append(_PredictionRule(pattern=entry.pattern, entry=entry, private=private, rate=rate))
        return OptimizersContainer.Config(optimizers=rules).build(model_parts=model_parts, **kwargs)
