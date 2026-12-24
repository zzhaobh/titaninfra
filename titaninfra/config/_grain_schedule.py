"""Grain checkpoint fields known before constructing the model or data loader."""

from __future__ import annotations

from typing import TYPE_CHECKING

from titaninfra.config._dist_muon import muon_recipe

if TYPE_CHECKING:
    from titaninfra.config.train import TrainConfig


def schedule_recipe(train: TrainConfig) -> list[object]:
    """Preserve the positional v1 schedule in sealed Grain checkpoint headers."""
    optimizer, scheduler = train.optimizer, train.scheduler
    recipe: list[object] = [
        optimizer.lr,
        scheduler.name,
        scheduler.min_lr_ratio,
        optimizer.beta1,
        optimizer.beta2,
        optimizer.eps,
        optimizer.weight_decay,
        train.max_grad_norm,
        optimizer.state_dtype,
    ]
    if optimizer.name == "MuonAdamW":
        recipe.append(muon_recipe(train))
    if getattr(train, "chunked_loss", False):
        recipe.append({"loss_num_chunks": train.loss_num_chunks})
    return recipe


def layer_rates(train: TrainConfig) -> dict[str, object]:
    """Preserve first-match precedence across a JSON round trip."""
    optimizer = getattr(train, "optimizer", None)
    rules = optimizer.layer_lr_overrides if optimizer is not None else None
    return {"layer_lr_overrides": [[key, value] for key, value in rules.items()]} if rules else {}


def execution_settings(train: TrainConfig) -> dict[str, object]:
    """The v1 wire format records only active flags, including the seed for deterministic training."""
    settings: dict[str, object] = {}
    if getattr(train, "deterministic_training", False):
        settings["deterministic_training"] = {"seed": train.seed}
    if (alignment := getattr(train, "grain_trim_alignment", None)) is not None:
        settings["grain_trim_alignment"] = alignment
    return settings
