"""Opt-in local trainer readback of the fresh Inkling action SFT checkpoint."""

import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path

ACTION_ROW = 200007
ACTION_KEYS = ("model.language_model.embed_tokens.weight", "lm_head.weight")
RECEIPT = "sft-policy-readback.json"
OPT_IN = "TITANINFRA_INKLING2_ACTION_TRAINER_READBACK"
_MAX_CHUNK_ELEMENTS = 1 << 20


def _sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _index(path):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate Inkling HF index entry")
        return result

    index = path / "model.safetensors.index.json"
    data = index.read_bytes()
    weights = json.loads(data, object_pairs_hook=unique)["weight_map"]
    if not weights or any(
        not isinstance(name, str)
        or Path(name).name != name
        or not name.endswith(".safetensors")
        or not (path / name).is_file()
        for name in weights.values()
    ):
        raise ValueError("invalid Inkling SFT weight index")
    return weights, hashlib.sha256(data).hexdigest()


def _local_layout(tensor):
    from torch.distributed.tensor import DTensor, Replicate, Shard
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    from torch.distributed.tensor.placement_types import _StridedShard

    if not isinstance(tensor, DTensor):
        return tensor, (0,) * tensor.ndim
    for axis, placement in enumerate(tensor.placements):
        if not isinstance(placement, (Replicate, Shard, _StridedShard)):
            raise ValueError(f"unsupported Inkling local HF placement {placement}")
        if isinstance(placement, _StridedShard):
            # HF storage accepts contiguous rectangles only. A strided prefix
            # becomes contiguous once the matching later shard axes consume it.
            later = math.prod(
                tensor.device_mesh.size(index)
                for index in range(axis + 1, len(tensor.placements))
                if type(tensor.placements[index]) is Shard and tensor.placements[index].dim == placement.dim
            )
            if later != placement.split_factor:
                raise ValueError("Inkling HF readback requires contiguous local shard extents")
    shape, offset = compute_local_shape_and_global_offset(tensor.shape, tensor.device_mesh, tensor.placements)
    local = tensor.to_local()
    if tuple(local.shape) != shape or len(offset) != tensor.ndim:
        raise ValueError("Inkling local shard shape differs from its HF extent")
    return local, offset


def _compare_local(name, local, offset, reference):
    """Compare the model storage against its matching HF rectangle after dtype cast."""
    import torch

    if not local.is_floating_point():
        raise ValueError(f"expected floating-point Inkling tensor {name}")
    if local.numel() == 0:
        return None
    shape = tuple(local.shape)
    global_shape = reference.get_shape()
    if (
        len(shape) != len(global_shape)
        or len(offset) != len(shape)
        or any(
            start < 0 or start + size > maximum
            for start, size, maximum in zip(offset, shape, global_shape, strict=True)
        )
    ):
        raise ValueError(f"invalid local HF extent for {name}")
    if not shape:
        chunks = [((), ())]
    else:
        # A single leading row may be larger than the target block size
        # for MoE matrices. Never copy more than one such row per chunk.
        rows = max(1, _MAX_CHUNK_ELEMENTS // math.prod(shape[1:]))
        tail = tuple(slice(start, start + size) for start, size in zip(offset[1:], shape[1:], strict=True))
        chunks = [
            (
                slice(start, min(start + rows, shape[0])),
                (slice(offset[0] + start, offset[0] + min(start + rows, shape[0])), *tail),
            )
            for start in range(0, shape[0], rows)
        ]
    action_row = None
    for relative, region in chunks:
        actual = local[relative].detach().cpu()
        expected = reference[region].to(dtype=actual.dtype)
        difference = ~(torch.isfinite(actual) & torch.isfinite(expected) & actual.eq(expected))
        if difference.any().item():
            first = difference.nonzero()[0].tolist()
            chunk_offset = [section.start for section in region]
            coordinate = [x + start for x, start in zip(first, chunk_offset, strict=True)]
            raise ValueError(f"Inkling fresh SFT tensor {name} differs at HF coordinate {coordinate}")
        if name in ACTION_KEYS and region[0].start <= ACTION_ROW < region[0].stop:
            row = actual[ACTION_ROW - region[0].start].contiguous().view(torch.uint8).numpy()
            action_row = {
                "row": ACTION_ROW,
                "column_start": offset[1],
                "column_stop": offset[1] + shape[1],
                "sha256": hashlib.sha256(row).hexdigest(),
                "dtype": str(actual.dtype),
            }
    return action_row


def verify_rank(engine, path, *, rank, plan):
    """Read full HF extents for one already-initialized EP4/HSDP2x4 rank."""
    import torch
    from safetensors import safe_open

    from titaninfra.recipes.action.assets import read_override
    from titaninfra.recipes.action.portable import encoder_hashes
    from titaninfra.rl.task_pair import _assets

    path = Path(path).resolve(strict=True)
    if (
        read_override(path, "inkling2_loop") != plan
        or plan["ids"] != {"<|content_action|>": ACTION_ROW}
        or plan["encoder"] != encoder_hashes("inkling2_loop")
    ):
        raise ValueError("Inkling action vocabulary differs from the training source")
    if (plan["input"], plan["output"], plan["base_input"], plan["base_output"]) != (201024, 200058, 201024, 200058):
        raise ValueError("Inkling action readback requires an unchanged reserved-slot vocabulary")
    context = engine.parallelism_context
    mesh = {axis: context.get_mesh(axis).mesh.tolist() for axis in ("dp", "dp_shard", "dp_replicate", "ep")}
    if (
        len(mesh["dp"]) != 8
        or len(mesh["dp_replicate"]) != 2
        or len(mesh["dp_shard"]) != 4
        or mesh["dp_shard"] != mesh["ep"]
        or rank not in mesh["dp_shard"]
    ):
        raise ValueError("Inkling readback expects the eight-rank HSDP2x4 EP4 layout")
    if len(engine.model_parts) != 1 or any(p.grad is not None for p in engine.model_parts[0].parameters()):
        raise ValueError("Inkling SFT readback must run before training creates gradients")

    weights, index_sha = _index(path)
    by_shard = {}
    for key, shard in weights.items():
        by_shard.setdefault(shard, set()).add(key)

    def stamp(name):
        stat = (path / name).stat()
        return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    names = sorted({*by_shard, "model.safetensors.index.json", "vocab_override.json"})
    before = [stamp(name) for name in names]
    rows = {}
    elements = 0
    with ExitStack() as stack, torch.no_grad():
        readers = {
            shard: stack.enter_context(safe_open(path / shard, framework="pt", device="cpu"))
            for shard in sorted(by_shard)
        }
        for shard, reader in readers.items():
            if set(reader.keys()) != by_shard[shard]:
                raise ValueError(f"Inkling SFT shard differs from index: {shard}")
        state = engine.state_dict_adapter.to_hf(engine.model_parts[0].state_dict())
        if state.keys() != weights.keys() or not set(ACTION_KEYS) <= state.keys():
            raise ValueError("loaded Inkling trainer inventory differs from the full SFT HF index")
        for key, tensor in state.items():
            reference = readers[weights[key]].get_slice(key)
            if tuple(tensor.shape) != tuple(reference.get_shape()) or reference.get_dtype() not in (
                "BF16",
                "F32",
                "F16",
            ):
                raise ValueError(f"Inkling SFT weight shape or dtype differs for {key}")
            local, offset = _local_layout(tensor)
            action = _compare_local(key, local, offset, reference)
            if action is not None:
                rows[key] = action
            elements += local.numel()
    if not elements:
        raise ValueError("no Inkling SFT weights checked on this rank")
    vocab_sha = _sha_file(path / "vocab_override.json")
    assets = {asset.name: asset.sha256 for asset in _assets(path)} if rank == 0 else None
    if before != [stamp(name) for name in names] or (
        assets is not None
        and (assets.get("model.safetensors.index.json") != index_sha or assets.get("vocab_override.json") != vocab_sha)
    ):
        raise ValueError("Inkling SFT assets changed during trainer readback")
    return {
        "status": "matched",
        "source": str(path),
        "load_kind": "fresh_hf",
        "policy_version": 0,
        "global_rank": rank,
        "mesh": mesh,
        "index_sha256": index_sha,
        "vocab_override_sha256": vocab_sha,
        "encoder_sha256": plan["encoder"],
        "asset_sha256": assets,
        "compared_tensors": len(state),
        "compared_elements": elements,
        "action_rows": rows,
        "comparison": "exact finite value equality after casting the SFT HF value to each training tensor dtype",
    }


def write_fresh_readback(engine, output, source, plan, *, loaded):
    """Write a worker-local receipt only after a proven fresh HF initialization."""
    import torch.distributed as dist

    checkpointer = engine.checkpointer
    path = Path(source).resolve(strict=True)
    actual_source = checkpointer.initial_load_path
    if (
        loaded is not True
        or engine.num_completed_steps != 0
        or not checkpointer.initial_load_in_hf
        or not checkpointer.initial_load_model_only
        or not actual_source
        or Path(actual_source).resolve() != path
        or output is None
        or not dist.is_initialized()
        or dist.get_world_size() != 8
    ):
        raise ValueError("Inkling SFT trainer readback requires a fresh full-model HF load on eight ranks")
    receipt = verify_rank(engine, path, rank=dist.get_rank(), plan=plan)
    identity = output.identity
    receipt.update(run_id=identity.run_id, attempt=identity.attempt, config_digest=identity.config_digest)
    with (output.directory / RECEIPT).open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
