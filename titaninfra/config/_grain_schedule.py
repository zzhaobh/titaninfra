"""Grain checkpoint fields known before constructing the model or data loader."""

from __future__ import annotations

from typing import TYPE_CHECKING

from titaninfra.config._dist_muon import muon_recipe
from titaninfra.config.mtp import prediction_lr

if TYPE_CHECKING:
    from titaninfra.config.model import ModelConfig
    from titaninfra.config.train import TrainConfig


def text_input_binding(model: ModelConfig, tokenizer_name: str | None) -> dict[str, str] | None:
    """Bind a scratch text adapter to its decoder, even when two decoders have identical shapes."""
    from ._grain_inputs import grain_inputs

    native = grain_inputs(model)
    if not tokenizer_name or native.vision or tokenizer_name == native.family:
        return None
    return {"decoder": model.name, "tokenizer": tokenizer_name}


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
    mtp = getattr(train, "mtp", None)
    if mtp is not None and not mtp.detached:
        recipe.append({"builtin_mtp_scale": mtp.mtp_scale})
    return recipe


def layer_rates(train: TrainConfig) -> dict[str, object]:
    """Preserve first-match precedence and explicit prediction rates across a JSON round trip."""
    optimizer = getattr(train, "optimizer", None)
    rules = optimizer.layer_lr_overrides if optimizer is not None else None
    settings: dict[str, object] = {}
    if rules:
        settings["layer_lr_overrides"] = [[key, value] for key, value in rules.items()]
    if (rate := prediction_lr(getattr(train, "mtp", None))) is not None:
        settings["builtin_mtp_lr"] = rate
    return settings


def execution_settings(train: TrainConfig, *, mix_unit: str | None = None) -> dict[str, object]:
    """The v1 wire format records only active flags, including the seed for deterministic training."""
    settings: dict[str, object] = {}
    if getattr(train, "deterministic_training", False):
        settings["deterministic_training"] = {"seed": train.seed}
    if (alignment := getattr(train, "grain_trim_alignment", None)) is not None:
        settings["grain_trim_alignment"] = alignment
    unit = mix_unit if mix_unit is not None else getattr(train, "mix_unit", None)
    if unit is not None and unit != "row":
        settings["mix_unit"] = unit
    return settings
