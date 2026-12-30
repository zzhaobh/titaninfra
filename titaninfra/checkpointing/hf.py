"""Write the live training model into a caller-owned HF staging directory."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor
from torchtitan.components.checkpointer import export_state_dict
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.config import TORCH_DTYPE_MAP

from titaninfra.convert import _auto_shard_mapping, _check_output, _copy_hf_assets, _verify_hf
from titaninfra.data.grain_workers import Group

if TYPE_CHECKING:
    from torchtitan.models.base.state_dict_adapter import BaseStateDictAdapter
    from torchtitan.training_engine import TrainingEngine

_INDEX = "model.safetensors.index.json"


def _live_state(engine: TrainingEngine, dtype: str) -> dict[str, torch.Tensor]:
    """Keep the complete model, including frozen parameters and persistent buffers."""
    if len(engine.model_parts) != 1 or engine.state_dict_adapter is None:
        raise ValueError("Live HF export requires one model part and its state dict adapter")
    target = TORCH_DTYPE_MAP.get(dtype)
    if target not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported HF export dtype: {dtype}")

    model = engine.model_parts[0]
    raw = model.state_dict()
    state = {canonical_fqn(key): value for key, value in raw.items()}
    if not state or len(state) != len(raw):
        raise ValueError("Expected unique nonempty native model keys")
    if missing := {canonical_fqn(k) for k, _ in model.named_parameters()} - state.keys():
        raise ValueError(f"Incomplete live model state: {min(missing)}")
    # Some adapters omit unknown keys. Reject unmerged factors before
    # conversion can turn a trained model into a plausible base-only HF file.
    if any({"lora_a", "lora_b"}.intersection(name.split(".")) for name in state):
        raise ValueError("Unmerged LoRA factors require save_merged_hf with complete, unsharded weights")

    # Match the public converter's precision rules before the adapter changes
    # names or reshapes weights. TT owns parameter exceptions to the cast.
    buffers = {canonical_fqn(key) for key, _ in model.named_buffers(remove_duplicate=False)}
    params = {key: value for key, value in state.items() if key not in buffers}
    state.update(export_state_dict(params, dtype=target, model_parts=engine.model_parts))
    return state


def _layout(weights: dict[str, torch.Tensor]) -> str:
    """Compare global layouts without communicating any model data."""
    layout = {}
    for key, tensor in weights.items():
        if not isinstance(tensor, torch.Tensor) or tensor.is_meta:
            raise ValueError(f"Missing materialized model tensor: {key}")
        if isinstance(tensor, DTensor) and any(p.is_partial() for p in tensor.placements):
            raise ValueError(f"Cannot export a pending reduction: {key}")
        layout[key] = (list(tensor.shape), str(tensor.dtype))
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()


def _shard_plan(adapter: BaseStateDictAdapter, source: Path, weights: dict[str, torch.Tensor]) -> dict[str, int]:
    """Check source headers once on the leader. The adapter's tokenizer path can differ."""
    if not (source / "config.json").is_file():
        raise ValueError(f"Missing HF config.json in {source}")
    metadata = adapter.get_hf_storage_reader(str(source)).read_metadata()
    original = metadata.state_dict_metadata
    if different := original.keys() ^ weights.keys():
        raise ValueError(f"Live HF keys differ from source: {min(different)}")
    for name, value in weights.items():
        entry = original[name]
        if (
            not isinstance(entry, dcp.TensorStorageMetadata)
            or len(entry.chunks) != 1
            or entry.chunks[0].sizes != entry.size
            or entry.size != value.shape
            or entry.properties.dtype.is_floating_point != value.is_floating_point()
        ):
            raise ValueError(f"Incompatible source tensor: {name}")

    # Reuse the physical source's shard grouping, never a filename from its JSON.
    mapping = {key.fqn: Path(info.relative_path).name for key, info in metadata.storage_data.items()}
    index = source / _INDEX
    if not index.exists():
        if set(mapping.values()) != {"model.safetensors"}:
            raise ValueError("Multiple HF shards require a source index")
        return _auto_shard_mapping(weights)
    if mapping != json.loads(index.read_bytes())["weight_map"]:
        raise ValueError("HF source index disagrees with the actual shards")
    indices = {name: i for i, name in enumerate(sorted(set(mapping.values())), 1)}
    return {key: indices[name] for key, name in mapping.items()}


def _local(value: torch.Tensor) -> torch.Tensor:
    return value.to_local() if isinstance(value, DTensor) else value


def _check_finite(weights: dict[str, torch.Tensor]) -> None:
    """Reduce after the export cast. An overflow can occur even with a finite FP32 master."""
    checks: dict[torch.device, dict[str, torch.Tensor]] = {}
    for name, value in weights.items():
        local = _local(value)
        if local.is_floating_point() and local.numel():
            # aminmax propagates NaN and exposes infinities without allocating
            # a per-element mask. Synchronize once per device, not per weight.
            lo, hi = torch.aminmax(local)
            checks.setdefault(local.device, {})[name] = torch.isfinite(lo) & torch.isfinite(hi)
    for flags in checks.values():
        for name, valid in zip(flags, torch.stack(list(flags.values())).tolist(), strict=True):
            if not valid:
                raise ValueError(f"Non-finite HF export tensor: {name}")


def _samples(value: torch.Tensor) -> Iterator[tuple[tuple[slice, ...], torch.Tensor]]:
    """Map the first and last short runs of each local storage chunk to HF coordinates."""
    local = _local(value)
    if not local.numel():
        return
    if not local.ndim:
        yield (), local
        return
    if isinstance(value, DTensor):
        # Use the same integer placement helper as planning.layouts. One
        # strided shard can own multiple runs at different global offsets.
        from torch.distributed.tensor._utils import _compute_local_shape_and_chunks

        mesh = value.device_mesh
        coord = mesh.get_coordinate()
        if coord is None:
            raise ValueError("HF writer is outside the tensor mesh")
        shape, offsets, starts, sizes = _compute_local_shape_and_chunks(
            tuple(value.shape), tuple(mesh.shape), coord, value.placements
        )
        if tuple(shape) != tuple(local.shape) or sum(math.prod(size) for size in sizes) != local.numel():
            raise ValueError("Mismatched local HF shard extents")
    else:
        offsets = starts = [(0,) * local.ndim]
        sizes = [local.shape]

    for offset, start, size in zip(offsets, starts, sizes, strict=True):
        if not math.prod(size):
            continue
        width = (1,) * (local.ndim - 1) + (min(16, size[-1]),)
        first = (0,) * local.ndim
        last = tuple(n - w for n, w in zip(size, width, strict=True))
        for delta in (first, last) if first != last else (first,):
            disk = tuple(slice(a + d, a + d + w) for a, d, w in zip(offset, delta, width, strict=True))
            here = tuple(slice(a + d, a + d + w) for a, d, w in zip(start, delta, width, strict=True))
            yield disk, local[here]


def _verify_samples(path: Path, weights: dict[str, torch.Tensor]) -> None:
    """Read only bounded slices on each owning rank, including replicated and frozen tensors."""
    from safetensors import safe_open

    missing = set(weights)
    for file in path.glob("*.safetensors"):
        with safe_open(file, framework="pt") as shard:
            for key in shard.keys():
                missing.remove(key)
                for region, expected in _samples(weights[key]):
                    actual = shard.get_slice(key)[region] if region else shard.get_tensor(key)
                    if actual.dtype != expected.dtype or not torch.equal(actual, expected.cpu()):
                        raise ValueError(f"HF value mismatch for {key} at {region}")
    if missing:
        raise ValueError(f"Cannot read exported HF tensor: {min(missing)}")


def _finish(adapter: BaseStateDictAdapter, source: Path, hf_path: Path, weights: dict[str, torch.Tensor]) -> None:
    _copy_hf_assets(source, hf_path)
    if finalize := getattr(adapter, "finalize_hf_export", None):
        finalize(hf_path)
    if not (hf_path / _INDEX).is_file():
        raise ValueError("HF writer produced no shard index")
    _verify_hf(hf_path, weights)
    # Both consolidation paths have completed and the final inventory is valid.
    fragments = hf_path / "sharded"
    if fragments.is_dir():
        shutil.rmtree(fragments)


@torch.no_grad()
def export_live_hf(engine: TrainingEngine, *, hf_path: Path, source: Path, dtype: str) -> None:
    """Collectively export one complete main model after the final successful step.

    All ranks share a fresh staging directory. The caller owns publication and
    cleanup on failure. Only tensor metadata crosses the control collectives.
    The HF storage writer consumes DTensors directly, without a training
    checkpoint or a full-model gather.
    """
    group = Group()
    native: dict[str, torch.Tensor] = {}
    weights: dict[str, torch.Tensor] = {}

    def prepare() -> tuple[str, str, str, str]:
        dest = _check_output(hf_path, source)
        native.update(_live_state(engine, dtype))
        return str(dest), str(source.resolve(strict=True)), dtype, _layout(native)

    start = perf_counter()
    group.agree(prepare)
    adapter = engine.state_dict_adapter

    def convert() -> str:
        weights.update(adapter.to_hf(native))
        return _layout(weights)

    group.agree(convert)
    native.clear()
    group.agree(lambda: _check_finite(weights))
    converted = perf_counter()
    plan = group.leader(lambda: _shard_plan(adapter, source, weights))
    distributed = group.size > 1
    # As in TorchTitan's DCP manager, distribute whole destination shards.
    # The verified source layout is global here (no PP). Keep the writer's
    # built-in merge for a single destination file.
    split_merge = distributed and len(set(plan.values())) > 1
    storage = hf_path / "sharded" if split_merge else hf_path
    writer = dcp.HuggingFaceStorageWriter(
        path=str(storage),
        fqn_to_index_mapping=plan,
        save_distributed=distributed,
        enable_consolidation=distributed and not split_merge,
    )
    planned = perf_counter()
    dcp.save(weights, storage_writer=writer)
    saved = perf_counter()
    if split_merge:
        from torch.distributed.checkpoint._consolidate_hf_safetensors import (
            consolidate_safetensors_files_on_every_rank,
        )

        consolidate_safetensors_files_on_every_rank(
            input_dir=str(storage), output_dir=str(hf_path), fqn_to_index_mapping=plan
        )
    merged = perf_counter()
    group.leader(lambda: _finish(adapter, source, hf_path, weights))
    finalized = perf_counter()
    group.agree(lambda: _verify_samples(hf_path, weights))
    logging.getLogger(__name__).info(
        "HF export rank=%d split_merge=%s convert_s=%.3f plan_s=%.3f save_s=%.3f "
        "merge_s=%.3f finalize_s=%.3f sample_s=%.3f",
        group.rank,
        split_merge,
        converted - start,
        planned - converted,
        saved - planned,
        merged - saved,
        finalized - merged,
        perf_counter() - finalized,
    )
