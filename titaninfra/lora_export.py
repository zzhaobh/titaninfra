"""Offline LoRA checkpoint checks and export of complete, unsharded native state.

TorchTitan owns the model views, training checkpoint and optimizer restore.
A portable adapter is a separate safetensors file, bound to the original
native base. It never includes optimizer state or replaces a resume checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from titaninfra.config import LoRAConfig

State = Mapping[str, Tensor]
Aliases = Mapping[str, Iterable[str]] | Iterable[Iterable[str]]


def _check(name: str, tensor: Tensor) -> None:
    if (
        not isinstance(tensor, Tensor)
        or tensor.is_meta
        or tensor.layout != torch.strided
        or hasattr(tensor, "to_local")
        or tensor.is_quantized
    ):
        raise ValueError(f"{name}: expected a full unsharded tensor")
    if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor).all().item():
        raise ValueError(f"{name}: nonfinite tensor")


def _factors(state: State) -> dict[str, tuple[str, str]]:
    paths = set()
    for name in state:
        parts = name.split(".")
        if "lora_a" in parts or "lora_b" in parts:
            if parts[-1] != "weight" or parts[-2] not in ("lora_a", "lora_b"):
                raise ValueError(f"{name}: unsupported LoRA tensor")
            paths.add(".".join(parts[:-2]))
    if not paths:
        raise ValueError("No LoRA projections found")
    result = {}
    for path in sorted(paths):
        prefix = f"{path}." if path else ""
        a, b = prefix + "lora_a.weight", prefix + "lora_b.weight"
        if not {prefix + "weight", a, b} <= state.keys():
            raise ValueError(f"{path}: incomplete LoRA projection")
        result[path] = a, b
    return result


def _equal(name: str, left: Tensor, right: Tensor) -> None:
    if (
        left.shape != right.shape
        or left.dtype != right.dtype
        or not torch.equal(
            left.contiguous().reshape(-1).view(torch.uint8),
            right.to(left.device).contiguous().reshape(-1).view(torch.uint8),
        )
    ):
        raise ValueError(f"{name}: different tensor values, dtype or shape")


@torch.no_grad()
def verify_lora_base(state: State, base: State, *, trainable_paths: Iterable[str], buffers: Iterable[str]) -> str:
    """Check frozen values and digest every original tensor, including the mutable ones."""
    factors = {key for pair in _factors(state).values() for key in pair}
    trainable, persistent = set(trainable_paths), set(buffers)
    if not factors <= trainable <= state.keys() or not persistent <= base.keys() or trainable & persistent:
        raise ValueError("LoRA ownership does not match the state inventory")
    if base.keys() != state.keys() - factors:
        raise ValueError("LoRA base tensor inventory differs")
    sha = hashlib.sha256()
    for key in sorted(base):
        original, current = base[key], state[key]
        _check(key, original)
        _check(key, current)
        if current.shape != original.shape or current.dtype != original.dtype:
            raise ValueError(f"{key}: LoRA base shape or dtype differs")
        if key not in trainable and key not in persistent:
            _equal(f"frozen base {key}", current, original)
        sha.update(json.dumps([key, str(original.dtype), list(original.shape)]).encode())
        raw = original.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
        sha.update(memoryview(raw.numpy()))
    return sha.hexdigest()


def _alias_groups(state: State, aliases: Aliases) -> list[list[str]]:
    storage = {}
    for key, value in state.items():
        if value.numel() and not value.is_meta:
            storage.setdefault((value.device, value.data_ptr()), []).append(key)
    groups = [keys for keys in storage.values() if len(keys) > 1]
    if isinstance(aliases, Mapping):
        groups.extend([key, *other] for key, other in aliases.items())
    else:
        groups.extend(list(keys) for keys in aliases)
    for keys in groups:
        if len(keys) < 2 or not set(keys) <= state.keys():
            raise ValueError(f"Unknown LoRA aliases {keys}")
        for key in keys[1:]:
            _equal(f"alias {key}", state[key], state[keys[0]])
    return groups


def _projection(path: str, weight: Tensor, a: Tensor, b: Tensor, lora: LoRAConfig) -> tuple[Tensor, Tensor]:
    """Resolve TorchTitan Linear, packed Linear and grouped expert axes before matmul."""
    if weight.ndim not in (2, 3, 4) or not all(t.is_floating_point() for t in (weight, a, b)):
        raise ValueError(f"{path}: unsupported LoRA projection")
    rank = lora.rank
    # A dense multi-output linear and a shared-input grouped linear can both
    # have a 3-D base and a 2-D A. Their effective weight is identical.
    grouped = weight.ndim == 4 or a.ndim == 3
    a_shape = (rank, weight.size(-1))
    b_shape = (*weight.shape[:-1], rank)
    if grouped:
        if weight.ndim < 3 or rank % 8:
            raise ValueError(f"{path}: grouped LoRA needs an expert axis and rank divisible by 8")
        a_shape = (weight.size(0), *a_shape)
        if lora.expert_adapter_layout == "shared_outer":
            if path.split(".")[-1] == "w13":
                a_shape = a_shape[1:]
            elif path.split(".")[-1] == "w2":
                b_shape = b_shape[1:]
            else:
                raise ValueError(f"{path}: unsupported shared_outer projection")
    if a.shape != a_shape or b.shape != b_shape:
        raise ValueError(f"{path}: wrong LoRA rank or layout, expected A {a_shape} and B {b_shape}")
    if weight.ndim == 4 and a.ndim == 3:
        a = a.unsqueeze(1)
    return a, b


def _validate_paths(paths: set[str], lora: LoRAConfig, expected: Iterable[str]) -> None:
    if diff := paths ^ set(expected):
        raise ValueError(f"LoRA targets differ at {min(diff)!r}")
    if lora.target_modules is not None:
        seen = set()
        for path in paths:
            matched = {t for t in lora.target_modules if path == t or path.endswith("." + t)}
            if not matched:
                raise ValueError(f"Unexpected LoRA target {path}")
            seen.update(matched)
        if seen != set(lora.target_modules):
            raise ValueError("Missing explicit LoRA target")
    for path in paths:
        if any(path == root or path.startswith(root + ".") for root in lora.trainable_modules):
            raise ValueError(f"{path}: LoRA target is also a fully trainable module")


@torch.no_grad()
def merge_lora_state_dict(
    state: State,
    lora: LoRAConfig,
    *,
    expected_targets: Iterable[str],
    aliases: Aliases = (),
) -> dict[str, Tensor]:
    """Return a detached native snapshot. Pass the targets and aliases from the live ownership audit."""
    factors = _factors(state)
    _validate_paths(set(factors), lora, expected_targets)
    for key, value in state.items():
        _check(key, value)
    groups = _alias_groups(state, aliases)
    projections = {((path + ".") if path else "") + "weight": path for path in factors}
    adapter = {key for pair in factors.values() for key in pair}
    for group in groups:
        ownership = {(name in projections, name in adapter) for name in group}
        if len(ownership) != 1:
            raise ValueError(f"Cannot merge a partially adapted alias group {group}")
    result = {}
    for name, weight in state.items():
        if name in adapter:
            continue
        if name not in projections:
            result[name] = weight.detach().clone()
            continue
        path = projections[name]
        left, right = factors[path]
        a, b = _projection(path, weight, state[left], state[right], lora)
        dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=weight.device.type, enabled=False):
            update = b.to(device=weight.device, dtype=dtype) @ a.to(device=weight.device, dtype=dtype)
            result[name] = weight.to(dtype).add(update, alpha=lora.alpha / lora.rank).to(weight.dtype)
        _check(name, result[name])
    for group in groups:
        if group[0] in adapter:
            continue
        for key in group[1:]:
            _equal(f"merged alias {key}", result[key], result[group[0]])
            result[key] = result[group[0]]
    return result


def _binding(model: nn.Module, lora: LoRAConfig, base: State) -> tuple[dict, dict[str, Tensor]]:
    from titaninfra.lora import audit_lora_parameters

    report = audit_lora_parameters(model, lora)
    state = model.state_dict()
    trainable = set(report["trainable_paths"])
    buffers = state.keys() - dict(model.named_parameters(remove_duplicate=False)).keys()
    base_sha = verify_lora_base(state, base, trainable_paths=trainable, buffers=buffers)
    factors = _factors(state)
    _validate_paths(set(factors), lora, report["resolved_paths"])
    for path, (a, b) in factors.items():
        weight = state[f"{path}.weight" if path else "weight"]
        _projection(path, weight, state[a], state[b], lora)
    tensors = {name: state[name] for name in sorted(trainable | buffers)}
    for name, tensor in tensors.items():
        _check(name, tensor)
    binding = {
        "format": "titaninfra.lora.v1",
        "base_sha256": base_sha,
        "lora": lora.model_dump(mode="json"),
        "targets": sorted(factors),
        "aliases": report["aliases"],
        "trainable": sorted(trainable),
        "buffers": sorted(buffers),
    }
    return binding, tensors


def _encode(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def save_lora_adapter(path: Path, model: nn.Module, lora: LoRAConfig, *, base: State) -> str:
    """Create one immutable adapter and return the file SHA to keep in the run receipt."""
    from safetensors.torch import save_file

    from titaninfra.utils.checkpoint_hash import read_checkpoint_hash

    binding, delta = _binding(model, lora, base)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "adapter.safetensors"
        # A tied tensor may have several native names. Preserve all names and
        # bind the alias graph since safetensors cannot represent shared storage.
        save_file(
            {key: t.detach().to("cpu", copy=True).contiguous() for key, t in delta.items()},
            str(staged),
            metadata={"titaninfra": _encode(binding)},
        )
        _, sha = read_checkpoint_hash(staged, nonempty=True)
        os.link(staged, path)
    return sha


@torch.no_grad()
def load_lora_adapter(path: Path, model: nn.Module, lora: LoRAConfig, *, base: State, expected_sha256: str) -> None:
    """Validate the entire artifact against a fresh transformed model before writing any tensor."""
    from io import BytesIO

    from safetensors.torch import load

    from titaninfra.utils.checkpoint_hash import read_checkpoint_hash

    binding, destination = _binding(model, lora, base)
    if not expected_sha256:
        raise ValueError("The adapter SHA is required")
    sink = BytesIO()
    read_checkpoint_hash(Path(path), expected_sha256=expected_sha256, sink=sink)
    raw = sink.getvalue()
    source = load(raw)
    # Read metadata from the exact bytes already validated by safetensors.
    header_size = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + header_size])
    if header.get("__metadata__") != {"titaninfra": _encode(binding)}:
        raise ValueError("LoRA adapter does not match the original base, config or parameter ownership")
    if source.keys() != destination.keys():
        raise ValueError("Incomplete or unexpected LoRA adapter inventory")
    for key, tensor in source.items():
        _check(key, tensor)
        target = destination[key]
        if tensor.shape != target.shape or tensor.dtype != target.dtype:
            raise ValueError(f"{key}: LoRA adapter shape or dtype mismatch")
    _alias_groups(source, _alias_groups(destination, {k: v for k, v in binding["aliases"].items() if k in source}))
    live = {**dict(model.named_parameters(remove_duplicate=False)), **dict(model.named_buffers(remove_duplicate=False))}
    for key, target in destination.items():
        if key not in live or not target.is_set_to(live[key]):
            raise ValueError(f"{key}: adapter restore requires a direct state tensor")
    for key, tensor in source.items():
        destination[key].copy_(tensor)


def audit_lora_checkpoint(
    path: Path,
    model: nn.Module,
    lora: LoRAConfig,
    *,
    base: State,
    expected_sha256: str | None = None,
    identity_sha256: str | None = None,
) -> str:
    """Seal a trusted completed training DCP, or check its receipt before a resume.

    This is an offline check. Use the original base and an unsharded transformed
    model as the schema. For native two-source saves supply the manager's
    lora_binding.sha256. The separate digest binds every shard, base and recipe.
    """
    from torch.distributed.checkpoint import FileSystemReader, load

    from titaninfra.utils.checkpoint_hash import read_checkpoint_hash

    path = Path(path)
    binding, expected = _binding(model, lora, base)
    files = {p.name: read_checkpoint_hash(p) for p in [path / ".metadata", *sorted(path.glob("*.distcp"))]}
    sha = hashlib.sha256(_encode({"binding": binding, "files": files}).encode()).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError("LoRA checkpoint, base or configuration changed")
    metadata = FileSystemReader(path).read_metadata()
    keys = metadata.state_dict_metadata
    groups = {name.split(".", 1)[0] for name in keys if name not in expected}
    if identity_sha256 is not None or "titaninfra_lora" in groups:
        from titaninfra.checkpointing.lora import check_lora_identity

        check_lora_identity(keys, identity_sha256 or "")
        groups.remove("titaninfra_lora")
        if "grain" in groups:
            if {key for key in keys if key.startswith("grain.")} != {"grain.snapshot"}:
                raise ValueError("Unexpected Grain checkpoint metadata")
            groups.remove("grain")
    required = {"optimizer", "train_state", "lr_scheduler", "dataloader"}
    if not required <= groups or groups - required - {"rng"}:
        raise ValueError(f"Missing training state or unexpected frozen base in LoRA checkpoint: {groups}")
    for name, tensor in expected.items():
        field = keys.get(name)
        if getattr(field, "size", None) != tensor.shape or field.properties.dtype != tensor.dtype:
            raise ValueError(f"{name}: missing or incompatible LoRA checkpoint tensor")
    referenced = set()
    for storage in metadata.storage_data.values():
        name = storage.relative_path
        if name not in files or name == ".metadata" or storage.offset + storage.length > files[name][0]:
            raise ValueError(f"{name}: missing or truncated LoRA checkpoint shard")
        referenced.add(name)
    if referenced != files.keys() - {".metadata"}:
        raise ValueError("LoRA checkpoint shard inventory mismatch")
    if expected_sha256 is None:
        # At seal time a same-sized corrupt or stale shard can have valid
        # metadata. Compare the actual values to the committed adapter.
        actual = {key: torch.empty_like(tensor, device="cpu") for key, tensor in expected.items()}
        load(actual, checkpoint_id=path, no_dist=True)
        for name, tensor in expected.items():
            _equal(f"DCP readback {name}", tensor, actual[name])
    return sha


@torch.no_grad()
def save_merged_hf(
    directory: Path,
    model: nn.Module,
    lora: LoRAConfig,
    *,
    base: State,
    state_dict_adapter,
    hf_config: Mapping,
) -> None:
    """Write standalone HF model weights and config after a strict native reload check."""
    from safetensors.torch import load_file, save_file

    binding, _ = _binding(model, lora, base)
    native = merge_lora_state_dict(
        model.state_dict(), lora, expected_targets=binding["targets"], aliases=binding["aliases"]
    )
    hf = state_dict_adapter.to_hf(dict(native))
    directory = Path(directory)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        weights = stage / "model.safetensors"
        save_file(
            {k: v.detach().to("cpu", copy=True).contiguous() for k, v in hf.items()},
            str(weights),
            metadata={"format": "pt"},
        )
        restored = state_dict_adapter.from_hf(load_file(str(weights)))
        if restored.keys() != native.keys():
            raise ValueError("HF round trip changed the native tensor inventory")
        for name, original in native.items():
            _equal(f"HF reload {name}", original, restored[name])
        (stage / "config.json").write_text(_encode(dict(hf_config)), encoding="utf-8")
        stage.rename(directory)
