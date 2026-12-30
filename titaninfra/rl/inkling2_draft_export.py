"""Immutable, policy-paired BF16 exports of the standalone Mini DSpark decoder."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from titaninfra.speculative.checkpoint import (
    MINI_CONFIG_SHA256,
    MINI_DRAFT_SHA256,
    _canonical_json,
    _file_receipt,
    _fsync,
    _sha256,
    _stamp,
    inspect_inkling2_draft,
)
from titaninfra.speculative.checkpoint import (
    hash_target_snapshot as hash_target_snapshot,
)
from titaninfra.speculative.checkpoint import (
    target_model_sha256 as target_model_sha256,
)
from titaninfra.utils.checkpoint_hash import tensor_digest

_CONFIG = "config.json"
_WEIGHTS = "mtp.safetensors"
_MANIFEST = "manifest.json"
_FILES = (_CONFIG, _WEIGHTS, _MANIFEST)
_VERSION_NAME = re.compile(r"policy-(0|[1-9][0-9]*)-draft-(0|[1-9][0-9]*)")
_WITNESSES = ("fuse_weight", *(f"layers.{i}.input_layernorm.weight" for i in range(3)))
_MARKOV_FUSE = "markov_head.fuse_weight"


def _versions(receipt: Mapping) -> tuple[int, int]:
    if (
        set(receipt) != {"policy_version", "draft_version", "asset_sha256", "recipe_sha256"}
        or receipt["asset_sha256"] != MINI_DRAFT_SHA256
    ):
        raise ValueError("invalid committed Mini draft receipt or factory asset")
    policy, draft = receipt["policy_version"], receipt["draft_version"]
    if type(policy) is not int or type(draft) is not int or not 0 <= draft <= policy:
        raise ValueError("invalid policy or draft version")
    _sha256(receipt["recipe_sha256"])
    return policy, draft


def _witnesses(path: Path) -> dict[str, str]:
    with safe_open(path, framework="pt", device="cpu") as reader:
        return {name: tensor_digest(reader.get_tensor(name)) for name in _WITNESSES}


def _schema(tensors: Mapping) -> dict:
    return {name: {"dtype": dtype, "shape": list(shape)} for name, (dtype, shape) in tensors.items()}


def verify_draft_export(
    path: Path, *, expected_receipt: Mapping, model_sha256: str, expected_manifest_sha256: str
) -> dict:
    """Verify the exact publication named by a trusted policy/draft envelope."""
    policy, draft = _versions(expected_receipt)
    if (
        path.name != f"policy-{policy}-draft-{draft}"
        or path.is_symlink()
        or not path.is_dir()
        or {file.name for file in path.iterdir()} != set(_FILES)
    ):
        raise ValueError("export path, policy/draft versions or file inventory differs")
    stamps = {name: _stamp(path / name) for name in _FILES}
    data = (path / _MANIFEST).read_bytes()
    if hashlib.sha256(data).hexdigest() != _sha256(expected_manifest_sha256):
        raise ValueError("draft manifest SHA-256 differs from the expected publication")
    manifest = json.loads(data)
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"schema_version", "draft_receipt", "model_sha256", "files", "tensors", "witness_sha256"}
        or data != _canonical_json(manifest)
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
        or manifest["draft_receipt"] != dict(expected_receipt)
        or _versions(manifest["draft_receipt"]) != (policy, draft)
        or manifest["model_sha256"] != _sha256(model_sha256)
    ):
        raise ValueError("draft manifest model, recipe or version identity differs")
    config = _file_receipt(path / _CONFIG)
    files = manifest["files"]
    if (
        not isinstance(files, dict)
        or set(files) != {_CONFIG, _WEIGHTS}
        or config["sha256"] != MINI_CONFIG_SHA256
        or config != files[_CONFIG]
    ):
        raise ValueError("draft manifest does not bind the original config")
    weight = files[_WEIGHTS]
    if (
        not isinstance(weight, dict)
        or set(weight) != {"bytes", "sha256"}
        or type(weight["bytes"]) is not int
        or weight["bytes"] != stamps[_WEIGHTS][2]
    ):
        raise ValueError("draft weight receipt differs")
    assets = inspect_inkling2_draft(path, expected_sha256=_sha256(weight["sha256"]))
    if _schema(assets.tensors) != manifest["tensors"] or _witnesses(path / _WEIGHTS) != manifest["witness_sha256"]:
        raise ValueError("draft schema or BF16 tensor witnesses differ")
    if stamps != {name: _stamp(path / name) for name in _FILES}:
        raise ValueError("draft export changed during verification")
    return manifest | {"manifest_sha256": expected_manifest_sha256}


def _factory_layout(raw_dir: Path):
    config = (raw_dir / _CONFIG).read_bytes()
    if hashlib.sha256(config).hexdigest() != MINI_CONFIG_SHA256:
        raise ValueError("original DSpark config SHA-256 differs")
    source = inspect_inkling2_draft(raw_dir, expected_sha256=MINI_DRAFT_SHA256)
    if (raw_dir / _CONFIG).read_bytes() != config:
        raise ValueError("original DSpark config changed during inspection")
    return config, source.tensors


def _bf16_weights(state: Mapping[str, torch.Tensor], layout: Mapping) -> dict[str, torch.Tensor]:
    if set(state) != set(layout) | {_MARKOV_FUSE}:
        raise ValueError("decoder state has missing or unexpected original DSpark tensors")
    result = {}
    for name, (_, shape) in sorted(layout.items()):
        parts = [(name, shape)]
        if name == "fuse_weight":
            parts = [(name, (shape[0] - 1, shape[1])), (_MARKOV_FUSE, (shape[1],))]
        converted = []
        for key, size in parts:
            value = state[key]
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != size
                or value.layout != torch.strided
                or value.dtype not in (torch.float32, torch.bfloat16)
            ):
                raise ValueError(f"invalid decoder tensor shape, layout or precision: {key}")
            value = value.detach().to(device="cpu", dtype=torch.bfloat16, copy=True).contiguous()
            if not torch.isfinite(value).all():
                raise ValueError(f"non-finite exported BF16 draft tensor: {key}")
            converted.append(value)
        result[name] = torch.cat((converted[0], converted[1][None]), dim=0) if name == "fuse_weight" else converted[0]
    return result


def _latest_export(root: Path, receipt: Mapping, model_sha256: str):
    candidates = []
    for path in root.iterdir():
        if match := _VERSION_NAME.fullmatch(path.name):
            candidates.append((int(match[1]), int(match[2]), path))
    if not candidates:
        return None
    policy, draft, latest = max(candidates)
    if sum(candidate[0] == policy for candidate in candidates) != 1:
        raise ValueError("multiple draft publications bind the same current policy version")
    next_policy, next_draft = _versions(receipt)
    if next_policy < policy or next_draft < draft or (next_policy == policy and next_draft != draft):
        raise ValueError("stale or conflicting draft publication")
    if next_draft - draft > next_policy - policy:
        raise ValueError("draft version advanced more times than the target policy")
    previous = dict(receipt) | {"policy_version": policy, "draft_version": draft}
    if latest.is_symlink():
        raise ValueError("draft publication must not be a symlink")
    _stamp(latest / _MANIFEST)
    digest = hashlib.sha256((latest / _MANIFEST).read_bytes()).hexdigest()
    return verify_draft_export(
        latest, expected_receipt=previous, model_sha256=model_sha256, expected_manifest_sha256=digest
    )


def publish_draft(
    root: Path,
    raw_dir: Path,
    decoder_state: Mapping[str, torch.Tensor],
    *,
    draft_receipt: Mapping,
    model_sha256: str,
) -> tuple[Path, dict]:
    """Publish a committed decoder snapshot. Use a new root for a rollback attempt.

    The caller supplies a stable decoder state from the same committed policy
    barrier and a stable model identity from target_model_sha256. Same-version
    retries prove identical BF16 bytes. Unchanged draft versions may be
    published for newer target versions only with the same BF16 bytes.
    """
    policy, draft = _versions(draft_receipt)
    _sha256(model_sha256)
    raw_dir = raw_dir.resolve(strict=True)
    root = root.resolve()
    if root.is_relative_to(raw_dir) or raw_dir.is_relative_to(root):
        raise ValueError("draft publication root and original factory assets must be disjoint")
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"policy-{policy}-draft-{draft}"
    lock = os.open(root / ".draft.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = _latest_export(root, draft_receipt, model_sha256)
        config, layout = _factory_layout(raw_dir)
        with tempfile.TemporaryDirectory(prefix=".draft-stage-", dir=root) as temporary:
            stage = Path(temporary)
            (stage / _CONFIG).write_bytes(config)
            save_file(_bf16_weights(decoder_state, layout), stage / _WEIGHTS, metadata={"format": "pt"})
            files = {name: _file_receipt(stage / name) for name in (_CONFIG, _WEIGHTS)}
            if previous is not None and draft == previous["draft_receipt"]["draft_version"]:
                if files != previous["files"]:
                    raise ValueError("published BF16 draft bytes changed without advancing its version")
                if policy == previous["draft_receipt"]["policy_version"]:
                    return destination, previous
            manifest = {
                "schema_version": 1,
                "draft_receipt": dict(draft_receipt),
                "model_sha256": model_sha256,
                "files": files,
                "tensors": _schema(layout),
                "witness_sha256": _witnesses(stage / _WEIGHTS),
            }
            data = _canonical_json(manifest)
            (stage / _MANIFEST).write_bytes(data)
            for name in _FILES:
                _fsync(stage / name)
            _fsync(stage, directory=True)
            stage.rename(destination)
            _fsync(root, directory=True)
        return destination, manifest | {"manifest_sha256": hashlib.sha256(data).hexdigest()}
    finally:
        os.close(lock)
