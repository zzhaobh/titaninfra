"""Logical DCP views of DeepSeek V4 original mixed FP4/FP8 safetensors.

The pinned PyTorch reader supports both numeric formats, but pairs different
names and asks safetensors.torch._getdtype about F8_E8M0, which older bindings
do not expose. Parse the indexed header before touching any destination, then
pass only intersecting blocks to the pinned DCP dequantizers.
"""

from __future__ import annotations

import json
import math
import os
import re
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO

import torch
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    Metadata,
    StorageMeta,
    TensorProperties,
    TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner, ReadItem
from torch.distributed.checkpoint.quantized_hf_storage import QuantizedHuggingFaceStorageReader
from torch.futures import Future

from ._released_weights import ReleasedWeights

_INDEX = "model.safetensors.index.json"
_QUANT = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "scale_fmt": "ue8m0",
    "weight_block_size": [128, 128],
}
_PLAIN = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I64": torch.int64}
_STORAGE = {**_PLAIN, "I8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.uint8}
_FP8 = re.compile(
    r"\.(?:attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b|indexer\.wq_b)|ffn\.shared_experts\.w[123]|[eh]_proj)\.weight$"
)
_MAX_JSON = 64 << 20
_MAX_ELEMENTS = 1 << 30  # Pro's [129280, 7168] embedding fits.
_TILE_ELEMENTS = 1 << 21  # Includes at least one 128-row block of the widest released projection.


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate V4 metadata key: {key}")
        result[key] = value
    return result


def _json(path: Path) -> dict:
    if path.stat().st_size > _MAX_JSON:
        raise ValueError(f"Excessive DeepSeek V4 metadata: {path.name}")
    data = json.loads(path.read_bytes(), object_pairs_hook=_object)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid DeepSeek V4 metadata: {path.name}")
    return data


def _index(root: Path) -> dict[str, str] | None:
    if not (root / _INDEX).is_file():
        return None
    mapping = _json(root / _INDEX).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Missing DeepSeek V4 weight_map")
    for name in mapping.values():
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Invalid DeepSeek V4 shard filename")
    return mapping


def logical_index(root: Path) -> dict[str, int] | None:
    """Discard scale-only shards and avoid gaps in the unquantized export numbering."""
    mapping = _index(root)
    if not mapping:
        return None
    weights = {key: name for key, name in mapping.items() if not key.endswith(".scale")}
    order = {name: i for i, name in enumerate(sorted(set(weights.values())), start=1)}
    return {key: order[name] for key, name in weights.items()}


def _declared_packed(config: dict) -> bool:
    quant = config.get("quantization_config")
    experts = config.get("expert_dtype")
    if quant is None and experts in (None, "bfloat16", "float16", "float32", "bf16"):
        return False
    if config.get("model_type") != "deepseek_v4" or quant != _QUANT or experts != "fp4":
        raise ValueError("Unsupported DeepSeek V4 quantization declaration")
    return True


@dataclass(frozen=True, slots=True)
class _Tensor:
    shard: Path
    dtype: str
    shape: tuple[int, ...]
    offset: int
    identity: tuple[int, ...]


def _identity(file: BinaryIO) -> tuple[int, ...]:
    st = os.fstat(file.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _headers(root: Path) -> dict[str, _Tensor]:
    """Read only headers. A release tensor must occupy one contiguous file range."""
    index = _index(root)
    files = {p.name for p in root.glob("*.safetensors")}
    if index is None and files != {"model.safetensors"}:
        raise ValueError("Expected one V4 safetensors file or a complete HF index")
    if index is not None and set(index.values()) != files:
        raise ValueError("Invalid or incomplete DeepSeek V4 shard index")
    tensors = {}
    for name in sorted(files):
        path = root / name
        with path.open("rb") as file:
            identity = _identity(file)
            size = int.from_bytes(file.read(8), "little")
            if not 0 < size <= min(_MAX_JSON, identity[2] - 8):
                raise ValueError(f"Invalid DeepSeek V4 header length for {name}")
            header = json.loads(file.read(size), object_pairs_hook=_object)
        if not isinstance(header, dict):
            raise ValueError(f"Invalid DeepSeek V4 header for {name}")
        header.pop("__metadata__", None)
        for key, entry in header.items():
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("shape"), list)
                or not isinstance(entry.get("dtype"), str)
                or not isinstance(entry.get("data_offsets"), list)
                or len(entry["data_offsets"]) != 2
                or any(type(n) is not int for n in entry["data_offsets"])
            ):
                raise ValueError(f"Malformed V4 tensor descriptor: {key}")
        end = 0
        for key, entry in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
            if key in tensors or (index is not None and index.get(key) != name):
                raise ValueError(f"Duplicate or misassigned DeepSeek V4 key: {key}")
            shape, dtype = tuple(entry["shape"]), entry["dtype"]
            start, stop = entry["data_offsets"]
            if dtype not in _STORAGE or not 1 <= len(shape) <= 2 or any(type(n) is not int or n <= 0 for n in shape):
                raise ValueError(f"Unsupported DeepSeek V4 dtype or shape: {key} {dtype} {shape}")
            count = math.prod(shape)
            if count > _MAX_ELEMENTS or start != end:
                raise ValueError(f"Invalid V4 size or offset: {key}")
            end = start + count * _STORAGE[dtype].itemsize
            if stop != end or 8 + size + end > identity[2]:
                raise ValueError(f"Invalid DeepSeek V4 byte range: {key}")
            tensors[key] = _Tensor(path, dtype, shape, 8 + size + start, identity)
        if 8 + size + end != identity[2]:
            raise ValueError(f"Trailing bytes in DeepSeek V4 shard: {name}")
    if index is not None and index.keys() != tensors.keys():
        raise ValueError("Missing DeepSeek V4 keys from indexed shards")
    return tensors


def _target_shapes(config, source: dict[str, _Tensor]) -> dict[str, torch.Size]:
    """Use the model's own mappings, including the predictor during initial discovery."""
    if not config.mtp_layers and any(k.startswith("mtp.") for k in source):
        from .config_registry import enable_mtp

        config = enable_mtp(config)
    with torch.device("meta"):
        native = config.build().state_dict()
        logical = ReleasedWeights(config, None).to_hf(native)
    return {name: tensor.shape for name, tensor in logical.items()}


def _layout(tensors: dict[str, _Tensor], shapes: dict[str, torch.Size], packed: bool) -> None:
    """Validate all roles, including unrequested layers, before DCP copies any rows."""
    consumed = set()
    for key, shape in shapes.items():
        entry = tensors.get(key)
        if entry is None:
            raise ValueError(f"Missing DeepSeek V4 weight: {key}")
        consumed.add(key)
        fp4 = ".ffn.experts." in key
        if packed and (fp4 or _FP8.search(key)):
            rows, cols = shape
            block = 32 if fp4 else 128
            if cols % block or (not fp4 and rows % 128) or cols > _TILE_ELEMENTS // 128:
                raise ValueError(f"Unsupported DeepSeek V4 block geometry: {key}")
            expected = (rows, cols // 2) if fp4 else (rows, cols)
            scale_key = key.removesuffix(".weight") + ".scale"
            scale = tensors.get(scale_key)
            scale_shape = (rows if fp4 else rows // 128, cols // block)
            if scale is None or scale.dtype != "F8_E8M0" or scale.shape != scale_shape:
                raise ValueError(f"Missing or incompatible V4 scale: {scale_key}")
            if entry.dtype != ("I8" if fp4 else "F8_E4M3") or entry.shape != expected:
                raise ValueError(f"Invalid packed V4 weight: {key}")
            consumed.add(scale_key)
        elif entry.dtype not in _PLAIN or (entry.dtype == "I64") != key.endswith(".tid2eid") or entry.shape != shape:
            raise ValueError(f"Wrong DeepSeek V4 dtype or shape: {key}")
    if unexpected := tensors.keys() - consumed:
        raise ValueError(f"Unexpected DeepSeek V4 tensor: {min(unexpected)}")


def _rows(file: BinaryIO, entry: _Tensor, start: int, end: int) -> torch.Tensor:
    dtype = _STORAGE[entry.dtype]
    stride = math.prod(entry.shape[1:])
    n = (end - start) * stride
    if not 0 <= start < end <= entry.shape[0] or n > _TILE_ELEMENTS:
        raise ValueError(f"DeepSeek V4 row read exceeds bounds for {entry.shard.name}")
    file.seek(entry.offset + start * stride * dtype.itemsize)
    raw = bytearray(n * dtype.itemsize)
    if file.readinto(raw) != len(raw):
        raise ValueError(f"Short DeepSeek V4 read: {entry.shard.name}")
    return torch.frombuffer(raw, dtype=torch.uint8).view(dtype).reshape(end - start, *entry.shape[1:])


class V4StorageReader(QuantizedHuggingFaceStorageReader):
    """Use DCP's native numerical decoders against validated 2-D release tiles."""

    def __init__(self, path: str, config, *, from_quantized: bool, thread_count: int | None):
        super().__init__(path=path, thread_count=thread_count or 1, target_dtype=torch.float32, block_size=128)
        self.config = config
        self.require_packed = from_quantized

    def read_metadata(self) -> Metadata:
        root = Path(self.path)
        tensors = _headers(root)
        packed = any(t.dtype not in _PLAIN for t in tensors.values())
        declared = _declared_packed(_json(root / "config.json")) if (root / "config.json").is_file() else False
        if packed != declared or (self.require_packed and not packed):
            raise ValueError("DeepSeek V4 storage disagrees with the declared quantization format")
        shapes = _target_shapes(self.config, tensors)
        _layout(tensors, shapes, packed)
        self._packed = packed
        if not packed:
            return HuggingFaceStorageReader.read_metadata(self)
        metadata = {}
        for key, shape in shapes.items():
            dtype = _PLAIN.get(tensors[key].dtype, torch.float32)
            metadata[key] = TensorStorageMetadata(
                properties=TensorProperties(dtype=dtype),
                size=shape,
                chunks=[ChunkStorageMetadata(offsets=torch.Size([0] * len(shape)), sizes=shape)],
            )
        return Metadata(
            state_dict_metadata=metadata, storage_data=tensors, storage_meta=StorageMeta(load_id=self.load_id)
        )

    def _decode(self, req: ReadItem, entry: _Tensor, packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        if (scales == 255).any():
            raise ValueError(f"Invalid E8M0 scale for {req.storage_index.fqn}")
        rows, width = packed.shape
        if entry.dtype == "I8":
            # Reinterpret the signed storage byte as two E2M1 nibbles, low first.
            # Torch's GPT-OSS decoder already handles unsigned E8M0 exponents.
            local = replace(req, storage_offsets=torch.Size([0, 0, 0]), lengths=torch.Size([1, rows, width * 2]))
            return self._dequantize_tensor_mxfp4(
                packed.reshape(1, rows, -1, 16),
                scales.unsqueeze(0),
                local,
                group_start=0,
                offset_in_first_group=0,
            ).squeeze(0)
        scale_values = torch.exp2(scales.float() - 127)
        return self._dequantize_tensor(
            weight=packed,
            scale_inv=scale_values,
            full_tensor_shape=packed.shape,
            slice_info=((0, rows // 128), (0, width // 128), slice(0, rows), slice(0, width)),
        )

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        if not self._packed:
            return HuggingFaceStorageReader.read_data(self, plan, planner)
        # Keep file handles, not tensors. Serialize tiles to cap temporary memory
        # independently of DCP's thread_count and the total number of experts.
        with ExitStack() as stack:
            handles = {}

            def source(entry):
                if entry.shard not in handles:
                    f = stack.enter_context(entry.shard.open("rb"))
                    if _identity(f) != entry.identity:
                        raise ValueError(f"DeepSeek V4 shard changed after planning: {entry.shard.name}")
                    handles[entry.shard] = f
                return handles[entry.shard]

            for req in plan.items:
                key = req.storage_index.fqn
                entry = self.storage_data.get(key)
                if entry is None or key.endswith(".scale") or req.dest_index.fqn != key:
                    raise ValueError(f"Invalid DeepSeek V4 read target: {key}")
                target = planner.resolve_tensor(req).detach()
                shape = entry.shape if entry.dtype != "I8" else (entry.shape[0], entry.shape[1] * 2)
                if (
                    len(shape) != len(req.storage_offsets)
                    or len(shape) != len(req.lengths)
                    or target.shape != req.lengths
                ):
                    raise ValueError(f"Invalid DeepSeek V4 request shape: {key}")
                for start, length, extent in zip(req.storage_offsets, req.lengths, shape, strict=True):
                    if start < 0 or length < 0 or start + length > extent:
                        raise ValueError(f"DeepSeek V4 read exceeds bounds: {key}")
                if target.dtype not in _PLAIN.values() or (target.dtype == torch.int64) != key.endswith(".tid2eid"):
                    raise ValueError(f"Invalid DeepSeek V4 target dtype: {key}")
                y = req.storage_offsets[0]
                stop = y + req.lengths[0]
                align = 128 if entry.dtype == "F8_E4M3" else 1
                tile = _TILE_ELEMENTS // math.prod(shape[1:]) // align * align
                for i in range(y // align * align, stop, tile):
                    j = min((stop + align - 1) // align * align, i + tile)
                    value = _rows(source(entry), entry, i, j)
                    if entry.dtype in ("F8_E4M3", "I8"):
                        scale = self.storage_data[key.removesuffix(".weight") + ".scale"]
                        scales = _rows(source(scale), scale, i // align, j // align)
                        value = self._decode(req, entry, value, scales)
                    top, bottom = max(y, i), min(stop, j)
                    value = value[top - i : bottom - i]
                    if len(shape) == 2:
                        x = req.storage_offsets[1]
                        value = value[:, x : x + req.lengths[1]]
                    value = value.to(dtype=target.dtype)
                    if value.is_floating_point() and not value.isfinite().all():
                        raise ValueError(f"Non-finite DeepSeek V4 values after conversion: {key}")
                    target[top - y : bottom - y].copy_(value)
                planner.commit_tensor(req, target)
        result = Future()
        result.set_result(None)
        return result


def finalize_export(root: Path, config, assets: str | None) -> None:
    """Validate the published dtype against actual data before clearing FP4/FP8 declarations."""
    path = root / "config.json"
    if not path.is_file():
        return
    data = _json(path)
    if not _declared_packed(data):
        return
    if not assets or path.is_symlink() or path.samefile(Path(assets) / "config.json"):
        raise ValueError("Refusing to change the DeepSeek V4 source configuration")
    source = Path(assets)
    if data != _json(source / "config.json"):
        raise ValueError("The staged DeepSeek V4 quantization declaration differs from the source")
    weights = _headers(root)
    shapes = _target_shapes(config, weights)
    _layout(weights, shapes, packed=False)
    if any(source.glob("*.safetensors")):
        _layout(_headers(source), shapes, packed=True)
    else:
        # Some DCP jobs keep only the original tokenizer, config and HF index.
        index = _index(source) or {}
        scales = {
            name.removesuffix(".weight") + ".scale" for name in shapes if ".ffn.experts." in name or _FP8.search(name)
        }
        if set(index) != shapes.keys() | scales:
            raise ValueError("DeepSeek V4 source index does not describe a mixed FP4/FP8 release")
    del data["quantization_config"], data["expert_dtype"]
    data["torch_dtype"] = str(_PLAIN[weights["embed.weight"].dtype]).removeprefix("torch.")
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
