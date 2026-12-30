"""Bind full-preload cursors and optimizer ownership to the selected native DCP."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.config import ModelConfig, TrainConfig
    from titaninfra.planning.ownership import ParameterOwnership
    from titaninfra.utils.resume import CheckpointSetup


@dataclass(frozen=True)
class QuotaResume:
    requested_steps: int | None
    version: int | None = None
    saved_steps: int | None = None
    saved_digest: str | None = None

    @property
    def legacy(self) -> bool:
        return self.version in (1, 2, 3)

    def validate(self, *, steps: int, digest: str) -> None:
        if self.legacy or self.version == 5 and (self.saved_steps, self.saved_digest) != (steps, digest):
            raise ValueError("Saved preload quota plan changed. Restore the original recipe or use a fresh cursor.")
        if self.requested_steps is not None and self.requested_steps != steps:
            raise ValueError(f"Packed quota requires {steps} steps, got steps={self.requested_steps}. Omit steps.")


def _training_source(setup: CheckpointSetup, train: TrainConfig) -> Path | str | None:
    """Mirror TorchTitan's folder precedence, step-zero seed and model-only initialization."""
    from titaninfra.checkpointing.grain import latest

    selected = latest(Path(setup.dump_folder) / setup.ckpt_subdir)
    if selected is not None:
        return None if selected.name == "step-0" else selected
    if setup.initial_load_path and not setup.initial_load_in_hf and not train.initial_load_model_only:
        if "://" in str(setup.initial_load_path):
            return setup.initial_load_path
        return Path(setup.initial_load_path)
    return None


@dataclass(frozen=True)
class PreloadFreeze:
    """A legacy choice needs positive evidence. Unmarked, unrelated resumes retain their old behavior."""

    patterns: tuple[str, ...] = ()
    optimizer: str = ""
    legacy_zero_lr: bool = False
    saved_key: str | None = None
    saved_names: frozenset[str] | None = None
    saved_generation: str | None = None
    zero_names: frozenset[str] = frozenset()
    save_key: str | None = None

    def check_metadata(self, metadata) -> None:
        """Run inside the manager's actual load plan, including the reverse transition to no rules."""
        from .execution import preload_freeze_key, preload_optimizer_names

        keys = metadata.state_dict_metadata
        if preload_freeze_key(keys) != self.saved_key:
            raise ValueError("Checkpoint full_preload freeze identity differs from the selected recipe")
        if (
            self.saved_generation is not None
            and getattr(metadata.storage_meta, "save_id", None) != self.saved_generation
        ):
            raise ValueError("Selected full_preload checkpoint changed before restore")
        if self.patterns and self.saved_names != preload_optimizer_names(keys):
            raise ValueError("Checkpoint full_preload optimizer ownership changed after selection")


def _legacy_zero_names(reader, train, model, names: frozenset[str]) -> frozenset[str]:
    """Check every member before the optimizer overlays live rates on the first FQN of each group."""
    import torch.distributed.checkpoint as dcp

    from titaninfra.config.train import compile_freeze_patterns

    if train.optimizer.name not in ("AdamW", "DistMuon"):
        raise ValueError("This optimizer never supported full_preload zero-LR freeze groups")
    patterns = compile_freeze_patterns(train.freeze_params)
    overrides = [(re.compile(rule), scale) for rule, scale in (train.optimizer.layer_lr_overrides or {}).items()]
    # Legacy Mini claimed frozen names first. Other families offered them to layer overrides first.
    claimed, zeros = set(), set()
    for name in names:
        scale = next((scale for rule, scale in overrides if rule.search(name)), None)
        index = next((i for i, rule in enumerate(patterns) if rule.search(name)), None)
        if index is not None and (scale is None or model.family == "inkling2_loop"):
            claimed.add(index)
            zeros.add(name)
        elif scale == 0:
            zeros.add(name)
    if len(claimed) != len(patterns):
        raise ValueError("No dedicated legacy zero-LR optimizer group for every full_preload freeze rule")

    # The current LR alone may be zero during calibration or warmup. The
    # complete initial-rate inventory also detects omitted historical rules.
    rates = {f"param_groups.{name}.initial_lr": -1.0 for name in names}
    rates.update({f"param_groups.{name}.lr": -1.0 for name in zeros})
    state = {"optimizer": rates}
    try:
        dcp.load(state, storage_reader=reader, no_dist=True)
    except dcp.CheckpointException as exc:
        raise ValueError("Incomplete historical full_preload optimizer rates") from exc
    for key, value in state["optimizer"].items():
        name = key.removeprefix("param_groups.").rsplit(".", 1)[0]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (value == 0) != (name in zeros):
            raise ValueError(
                f"Historical zero-LR freeze differs for {name!r}. Restore the original recipe or weights only."
            )
    return frozenset(zeros)


def select_preload_freeze(setup: CheckpointSetup, train: TrainConfig, model: ModelConfig) -> PreloadFreeze:
    """Resolve only ordinary preload training. Model-only initialization always uses real freezes."""
    if not train.freeze_params:
        return PreloadFreeze()
    choice = PreloadFreeze(tuple(train.freeze_params), train.optimizer.name)
    if "optimizer" in train.exclude_from_loading:
        return choice
    source = _training_source(setup, train)
    if source is None:
        return choice
    from .execution import PRELOAD_ZERO_LR_PREFIX, preload_freeze_key, preload_optimizer_names, storage_reader_type

    reader = storage_reader_type(source)(source)
    metadata = reader.read_metadata()
    keys = metadata.state_dict_metadata
    saved = preload_freeze_key(keys)
    names = preload_optimizer_names(keys)
    if not names or "grain.snapshot" in keys:
        raise ValueError("Expected a full_preload optimizer checkpoint for freeze_params")
    legacy = saved is None or saved.startswith(PRELOAD_ZERO_LR_PREFIX)
    zeros = frozenset()
    if legacy:
        if (
            train.exclude_from_loading
            or not {"dataloader.token_loader_version", "lr_scheduler.last_epoch", "train_state.step"} <= keys.keys()
        ):
            raise ValueError("Historical zero-LR freeze requires a full training resume")
        zeros = _legacy_zero_names(reader, train, model, names)
    return replace(
        choice,
        legacy_zero_lr=legacy,
        saved_key=saved,
        saved_names=names,
        zero_names=zeros,
        saved_generation=getattr(metadata.storage_meta, "save_id", None),
    )


def bind_preload_freeze(engine, freeze: PreloadFreeze, *, ownership: ParameterOwnership | None = None) -> None:
    """Bind logical target owners across ranks. A DCP step never identifies a local placement or path."""
    manager = getattr(engine, "checkpointer", None)
    if freeze.patterns:
        from .execution import preload_freeze_identity

        key = preload_freeze_identity(
            ownership,
            patterns=freeze.patterns,
            optimizer=freeze.optimizer,
            saved_key=freeze.saved_key,
            saved_names=freeze.saved_names,
            legacy_zero_lr=freeze.legacy_zero_lr,
            zero_names=freeze.zero_names,
        )
        freeze = replace(freeze, save_key=key)
    if manager is None:
        if freeze.patterns:
            raise ValueError("full_preload freeze ownership requires the native checkpoint manager")
        return
    if getattr(manager, "_preload_freeze", None) not in (None, freeze):
        raise ValueError("Conflicting full_preload freeze decisions")
    manager._preload_freeze = freeze


def saved_draft_recipe(setup: CheckpointSetup, train: TrainConfig) -> str | None:
    """Inspect only the private header before constructing the legacy loader's optimizer."""
    source = _training_source(setup, train)
    if source is None:
        return None
    import torch
    import torch.distributed.checkpoint as dcp

    from titaninfra.speculative.checkpoint import validate_draft_keys

    metadata = dcp.FileSystemReader(source).read_metadata()
    validate_draft_keys(metadata.state_dict_metadata, preload=True)
    state = {"inkling2_mtp": {"identity": torch.empty(32, dtype=torch.uint8)}}
    dcp.load(state, checkpoint_id=source, no_dist=True)
    return bytes(state["inkling2_mtp"]["identity"].tolist()).hex()


def _saved_cursor(setup: CheckpointSetup, train: TrainConfig) -> tuple[object, object] | None:
    if "dataloader" in train.exclude_from_loading:
        return None
    source = _training_source(setup, train)
    if source is None:
        return None

    # Reading these two bytes leaves requires no model, collective or
    # materialized tensor. The normal restore checks the full cursor again.
    import torch.distributed.checkpoint as dcp

    state = {"dataloader": {"token_loader_version": 0, "yielded": 0}}
    try:
        dcp.load(state, checkpoint_id=source, no_dist=True)
    except dcp.CheckpointException as error:
        raise ValueError(f"Cannot identify full_preload cursor at {source}. Check the original DCP.") from error
    return state["dataloader"]["token_loader_version"], state["dataloader"]["yielded"]


def check_mix_cursor(setup: CheckpointSetup, train: TrainConfig) -> str | None:
    """Only explicit requests and restricted archives need this extra preflight."""
    from titaninfra.config.data import saved_preload_mix_unit

    if train.mix_unit is None and not train.requires_loss_token_cursor:
        return None
    saved = _saved_cursor(setup, train)
    unit = saved_preload_mix_unit(*saved) if saved is not None else None
    if train.requires_loss_token_cursor and unit != "loss_tokens":
        raise ValueError("Historical train.mix_unit requires the matching full_preload v4 loss_tokens cursor.")
    if train.mix_unit is not None and unit is not None and train.mix_unit != unit:
        raise ValueError(
            f"train.mix_unit={train.mix_unit!r} conflicts with saved mix_unit={unit!r}. "
            "Start with a fresh cursor to switch units."
        )
    return unit


def quota_resume(setup: CheckpointSetup, train: TrainConfig) -> QuotaResume:
    requested = train.steps if "steps" in train.model_fields_set else None
    saved = _saved_cursor(setup, train)
    if saved is None:
        return QuotaResume(requested)
    version, cursor = saved
    if type(version) is int:
        if version in (1, 2, 3):
            return QuotaResume(requested, version)
        if (
            version == 5 and isinstance(cursor, tuple) and len(cursor) == 7
            and isinstance(cursor[5], str) and len(cursor[5]) == 64
            and type(cursor[6]) is int and cursor[6] > 0
        ):
            return QuotaResume(requested, version, cursor[6], cursor[5])
    raise ValueError("Incompatible full_preload quota cursor. Restore the original recipe or use a fresh cursor.")
