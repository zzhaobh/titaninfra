"""Check changed model semantics in the selected DCP's existing metadata read."""

import hashlib
import json

import torch.distributed.checkpoint as dcp

_KEY = "titaninfra_execution_"
_PREFIX = f"train_state.{_KEY}"


def bind_execution(engine, model):
    """Bind the effective model choice before recovery, independently of run logging."""
    from titaninfra.monitoring.experiment import record_model_execution

    if getattr(model, "family", None) not in {"qwen2_5", "gemma4", "deepseek_v3", "deepseek_v4"}:
        return None
    manager = getattr(engine, "checkpointer", None)
    if manager is None:
        return None
    state = {}
    record_model_execution(state, model, getattr(engine, "model_config", None), engine=engine)
    # None leaves other families entirely upstream. An empty tag checks the
    # reverse transition from a changed execution to the historical default.
    tag = ""
    if record := state.get("model_execution"):
        # The archive hash also pins the mesh. DCP must allow elastic DP changes.
        choice = {k: v for k, v in record.items() if k != "model_sha256"}
        identity = [model.family, model.flavor.removesuffix("_titaninfra"), choice]
        tag = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if getattr(manager, "_execution_tag", None) not in (None, tag):
        raise ValueError("Conflicting model execution on an existing checkpoint manager")
    manager._execution_tag = tag
    return tag


def check_execution(keys, tag):
    """The reserved key itself identifies the effect. No extra shard read is needed."""
    saved = {key for key in keys if key.startswith(_PREFIX)}
    expected = {_PREFIX + tag} if tag else set()
    if saved != expected or any(not isinstance(keys[key], dcp.BytesStorageMetadata) for key in saved):
        raise ValueError(
            "Checkpoint model execution differs or is unverifiable. Check attn_backend, moe_top_k "
            "and moe_aux_loss_coeff. Use the original training code for ambiguous historical checkpoints."
        )


def execution_reader(checkpoint_id, tag):
    """Use DCP's normal file or URI storage, checking the metadata used by its load plan."""
    reader = dcp.FileSystemReader
    if not reader.validate_checkpoint_id(checkpoint_id):
        from torch.distributed.checkpoint.fsspec_filesystem import FsspecReader

        if not FsspecReader.validate_checkpoint_id(checkpoint_id):
            raise ValueError("Cannot resolve DCP checkpoint storage")
        reader = FsspecReader

    class CheckedReader(reader):
        # TorchTitan selects completed global .metadata snapshots. Do not
        # retry a failed global check against an unrelated __rank.metadata.
        def read_metadata(self):
            metadata = super().read_metadata()
            check_execution(metadata.state_dict_metadata, tag)
            return metadata

    return CheckedReader(checkpoint_id)
