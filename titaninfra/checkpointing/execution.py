"""Check changed model semantics in the selected DCP's existing metadata read."""

import hashlib
import json
import re
from typing import TYPE_CHECKING

import torch.distributed.checkpoint as dcp

from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEYS

if TYPE_CHECKING:
    from titaninfra.planning.ownership import ParameterOwnership

_KEY = "titaninfra_execution_"
_PREFIX = f"train_state.{_KEY}"
_REFERENCE = "dist_muon_mla_kda_torchtitan_"


def bind_execution(engine, model):
    """Bind the effective model choice before recovery, independently of run logging."""
    from titaninfra.config._decoder import dist_muon_layout
    from titaninfra.monitoring.experiment import record_model_execution

    manager = getattr(engine, "checkpointer", None)
    if manager is None:
        return None
    state = {}
    record_model_execution(state, model, getattr(engine, "model_config", None), engine=engine)
    tag = _model_tag(model, state)
    optimizers = getattr(getattr(engine, "optim", None), "optimizers", None)
    binding = getattr(optimizers, "dist_muon_execution_tag", None)
    if isinstance(binding, str) and binding:
        if tag:
            # A full checkpoint has one identity slot. Admit this combination
            # only once a joint format checks changes to either choice.
            raise ValueError("Checkpoint format cannot bind both model execution and DistMuon identities")
        tag = binding
    elif (
        not tag
        and dist_muon_layout(model) not in ("mla_kda", *MATRIX_DIST_MUON_KEYS)
        and getattr(model, "family", None) not in {"qwen2_5", "gemma4", "deepseek_v3", "deepseek_v4"}
    ):
        # Keep the checked reader for historical defaults and for an AdamW
        # destination that would otherwise ignore extra matrix optimizer keys.
        return None
    if getattr(manager, "_execution_tag", None) not in (None, tag):
        raise ValueError("Conflicting model execution on an existing checkpoint manager")
    manager._execution_tag = tag
    return tag


def _model_tag(model, state):
    # None leaves other families entirely upstream. An empty tag checks the
    # reverse transition from a changed execution to the historical default.
    tag = ""
    if record := state.get("model_execution"):
        # The archive hash also pins the mesh. DCP must allow elastic DP changes.
        choice = {k: v for k, v in record.items() if k != "model_sha256"}
        identity = [model.family, model.flavor.removesuffix("_titaninfra"), choice]
        tag = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return tag


def _grain_matrix_owner(keys) -> str | None:
    """Recognize the versioned Grain owner before inspecting momentum-only leaves.

    The same DCP metadata cannot also claim a different container or a
    named MLA/KDA recipe. Grain verifies the actual digest and schedule
    from the header before binding the destination's parameter groups.
    """
    owners = {key for key in keys if key.startswith("optimizer.titaninfra.dist_muon.")}
    if not owners:
        return None
    owner = next(iter(owners))
    key = owner.removeprefix("optimizer.")
    if (
        len(owners) != 1
        or key not in MATRIX_DIST_MUON_KEYS.values()
        or not isinstance(keys[owner], dcp.BytesStorageMetadata)
        or not isinstance(keys.get("grain.snapshot"), dcp.BytesStorageMetadata)
        or any(key.endswith(("_dist_muon_container_recipe_sha256", ".dist_muon_recipe_sha256")) for key in keys)
    ):
        raise ValueError("Checkpoint model execution has an invalid or conflicting Grain matrix identity")
    return key


def _legacy_matrix_state(keys):
    """Only the original FlexShard path omitted a full-checkpoint recipe."""
    if any(k.startswith("optimizer.") and k.endswith("_dist_muon_container_recipe_sha256") for k in keys):
        return False
    prefix, suffix = "optimizer.param_groups.", ".ns_coefficients"
    names = [k[len(prefix) : -len(suffix)] for k in keys if k.startswith(prefix) and k.endswith(suffix)]
    return bool(names) and all(
        f"optimizer.state.{name}.momentum_buffer" in keys and f"optimizer.state.{name}.step" not in keys
        for name in names
    )


def check_execution(keys, tag) -> str | None:
    """The reserved key itself identifies the effect. No extra shard read is needed."""
    saved = {key for key in keys if key.startswith(_PREFIX)}
    if owner := _grain_matrix_owner(keys):
        if saved or tag:
            raise ValueError("Checkpoint model execution cannot mix Grain matrix and tagged execution identities")
        return owner
    if not saved and _legacy_matrix_state(keys):
        if (
            tag.startswith(_REFERENCE)
            and "grain.snapshot" not in keys
            and not any(k.endswith(".dist_muon_recipe_sha256") for k in keys)
        ):
            return None
        raise ValueError("Checkpoint model execution requires the legacy TorchTitan DistMuon backend")
    expected = {_PREFIX + tag} if tag else set()
    if saved != expected or any(not isinstance(keys[key], dcp.BytesStorageMetadata) for key in saved):
        raise ValueError(
            "Checkpoint model execution differs or is unverifiable. Check attn_backend, moe_top_k, "
            "moe_aux_loss_coeff and the DistMuon backend, layout and parameter groups. "
            "Use the original training code for ambiguous historical checkpoints."
        )
    return None


_FREEZE = "titaninfra_preload_freeze_"
PRELOAD_ZERO_LR_PREFIX = _FREEZE + "v1_zero_lr_"
_FROZEN = _FREEZE + "v1_frozen_"
_GROUP = "optimizer.param_groups."


def preload_freeze_key(keys) -> str | None:
    tags = [key for key in keys if key.startswith("train_state." + _FREEZE)]
    if not tags:
        return None
    key = tags[0].removeprefix("train_state.")
    if (
        len(tags) != 1
        or not isinstance(keys[tags[0]], dcp.BytesStorageMetadata)
        or not re.fullmatch(_FREEZE + r"v1_(?:zero_lr|frozen)_[0-9a-f]{64}", key)
    ):
        raise ValueError("Invalid or conflicting full_preload freeze identities")
    return key


def preload_optimizer_names(keys) -> frozenset[str]:
    names = frozenset(key[len(_GROUP) : -3] for key in keys if key.startswith(_GROUP) and key.endswith(".lr"))
    for key in keys:
        if key.startswith("optimizer.state.") and key.endswith(
            (".step", ".exp_avg", ".exp_avg_sq", ".momentum_buffer")
        ):
            name = key.removeprefix("optimizer.state.").rsplit(".", 1)[0]
            if name not in names:
                raise ValueError(f"Orphan full_preload optimizer state for {name!r}")
    return names


def preload_freeze_identity(
    ownership: "ParameterOwnership | None",
    *,
    patterns: tuple[str, ...],
    optimizer: str,
    saved_key: str | None,
    saved_names: frozenset[str] | None,
    legacy_zero_lr: bool = False,
    zero_names: frozenset[str] = frozenset(),
) -> str:
    """Verify the same logical parameter inventory on native resume and offline migration."""
    if ownership is None or ownership.legacy_zero_lr != legacy_zero_lr or ownership.draft_only:
        raise ValueError("Expected matching global full_preload freeze ownership")
    if tuple(rule for rule, _ in ownership.matches) != patterns:
        raise ValueError("full_preload freeze rules differ from the bound target")
    if saved_names is not None and saved_names != frozenset(ownership.trainable):
        raise ValueError("Checkpoint full_preload optimizer ownership differs from the bound target")
    key = PRELOAD_ZERO_LR_PREFIX if legacy_zero_lr else _FROZEN
    identity = (
        key,
        optimizer,
        patterns,
        sorted(ownership.trainable),
        sorted(ownership.frozen),
        sorted(ownership.aliases),
        sorted(ownership.shapes),
        sorted(zero_names),
    )
    key += hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
    if saved_key is not None and saved_key != key:
        raise ValueError("Checkpoint full_preload freeze identity differs from the bound target")
    return key


def storage_reader_type(checkpoint_id):
    """Use the same storage for small preflight reads and the actual DCP load."""
    reader = dcp.FileSystemReader
    if not reader.validate_checkpoint_id(checkpoint_id):
        from torch.distributed.checkpoint.fsspec_filesystem import FsspecReader

        if not FsspecReader.validate_checkpoint_id(checkpoint_id):
            raise ValueError("Cannot resolve DCP checkpoint storage")
        reader = FsspecReader
    return reader


def execution_reader(checkpoint_id, tag, *, optimizer=None, preload_freeze=None):
    """Use DCP's normal file or URI storage, checking the metadata used by its load plan."""
    reader = storage_reader_type(checkpoint_id)

    # A model's structural compatibility does not imply which optimizer
    # is bound. Check both directions before DCP can ignore any extra keys.
    expected = MATRIX_DIST_MUON_KEYS.get(getattr(optimizer, "dist_muon_layout", None))
    bound = getattr(optimizer, "_checkpoint_key", None)
    if bound not in MATRIX_DIST_MUON_KEYS.values():
        bound = None

    class CheckedReader(reader):
        # TorchTitan selects completed global .metadata snapshots. Do not
        # retry a failed global check against an unrelated __rank.metadata.
        def read_metadata(self):
            metadata = super().read_metadata()
            if preload_freeze is not None:
                preload_freeze.check_metadata(metadata)
                if tag is None:
                    return metadata
            owner = check_execution(metadata.state_dict_metadata, tag)
            if owner != expected or owner != bound:
                raise ValueError("Checkpoint model execution differs from the bound Grain matrix optimizer")
            return metadata

    return CheckedReader(checkpoint_id)
