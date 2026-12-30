"""Identity, raw assets and private state transfer for a detached Mini draft.

Raw DSpark weights and exported training state have separate inventories.
A private continuation restores the FP32 decoder and its own optimizer.
A stage change installs only decoder weights into a fresh runtime.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal

from titaninfra.utils.checkpoint_hash import tensor_digest

if TYPE_CHECKING:
    from titaninfra.config import AdamWConfig, DistMuonConfig, MTPConfig
    from titaninfra.engine.inkling2_mtp import SupervisedDraft
    from titaninfra.speculative.draft import DetachedDraft

_CONFIG = "config.json"
_RAW_WEIGHTS = "mtp.safetensors"
_HF_INDEX = "model.safetensors.index.json"
_HF_ASSETS = (_CONFIG, "tokenizer.json", "tokenizer_config.json", _HF_INDEX)
_HF_SHARD = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*\.safetensors")
INKLING2_TARGET_TAPS = (5, 23, 41, 48)
MINI_DRAFT_SHA256 = "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"
MINI_CONFIG_SHA256 = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
# _draft_shapes for the pinned Mini config, before vLLM packs projections.
# Export combines layer and Markov fusion weights and excludes shared target parameters.
MINI_DRAFT_TENSOR_COUNT = 3 * 15 + 9
_WEIGHTS = "training.safetensors"
_DECODER_WEIGHTS = "decoder.safetensors"
_MANIFEST = "manifest.json"
WARM_START_READBACK_NAME = "mtp-sft-warm-start-v0.json"
_SLOTS = {"step", "exp_avg", "exp_avg_sq"}
_FACTORY = {"mtp_sha256": MINI_DRAFT_SHA256, "config_sha256": MINI_CONFIG_SHA256}


def draft_recipe_sha256(config: MTPConfig, optimizer: AdamWConfig | DistMuonConfig | None = None) -> str:
    """Hash the resolved private recipe. Historical AdamW used only the MTP fields."""
    identity = {
        "schema": 1,
        "train": config.model_dump(mode="json", exclude={"raw_model_path", "warm_start_path"}),
        "assets": [MINI_DRAFT_SHA256, MINI_CONFIG_SHA256],
    }
    if optimizer is not None:
        from titaninfra.config.mtp import resolve_mtp_optimizer

        if resolve_mtp_optimizer(config, optimizer) != optimizer:
            raise ValueError("draft identity requires the resolved private optimizer")
        if optimizer.name == "DistMuon":
            identity.update(schema=2, optimizer=optimizer.model_dump(mode="json"))
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Inkling2DraftAssets:
    """Validated draft metadata and optional verified payload digest."""

    weight_path: Path
    weight_bytes: int
    weight_sha256: str | None
    mtp_config: dict
    tensors: dict[str, tuple[str, tuple[int, ...]]]
    text_config: dict


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate config.json key: {key}")
        result[key] = value
    return result


def _positive_int(config, key):
    value = config.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected positive integer for {key}")
    return value


def _draft_shapes(config):
    if not isinstance(config, dict) or config.get("model_type") != "inkling2_loop":
        raise ValueError("Expected Inkling2 Loop config.json")
    mtp, target = config.get("mtp_config"), config.get("text_config")
    if not isinstance(mtp, dict) or not isinstance(target, dict):
        raise ValueError("Expected raw mtp_config and text_config objects in config.json")
    for key, expected in {
        "num_hidden_layers": 3,
        "block_size": 8,
        "target_layer_ids": list(INKLING2_TARGET_TAPS),
        "local_layer_ids": [0, 2],
        "markov_head_type": "rnn_hidden",
        "torch_dtype": "bfloat16",
        "q_bias": False,
        "o_bias": False,
    }.items():
        value = mtp.get(key)
        integer_list = not isinstance(value, list) or all(type(item) is int for item in value)
        if type(value) is not type(expected) or value != expected or not integer_list:
            raise ValueError(f"Invalid mtp_config {key}: expected {expected!r}, got {value!r}")
    for key in ("max_position_embeddings", "sliding_window_size"):
        _positive_int(mtp, key)
    for key in ("rms_norm_eps", "rope_theta"):
        value = mtp.get(key)
        if type(value) not in (int, float) or not 0 < value < float("inf"):
            raise ValueError(f"Expected positive finite value for {key}")

    loop = target.get("loop_config")
    if loop != {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": False}:
        raise ValueError("Expected Inkling2 Mini loop_config for the DSpark feature taps")
    if _positive_int(target, "num_hidden_layers") != 24:
        raise ValueError("Expected 24 target num_hidden_layers for the DSpark feature taps")
    hidden = _positive_int(mtp, "hidden_size")
    if hidden != _positive_int(target, "hidden_size"):
        raise ValueError("Draft hidden_size must match the target hidden_size")
    vocab = _positive_int(target, "vocab_size")
    if vocab < _positive_int(target, "unpadded_vocab_size"):
        raise ValueError("Padded target vocab_size must cover unpadded_vocab_size")

    rank = _positive_int(mtp, "markov_rank")
    intermediate = _positive_int(mtp, "intermediate_size")
    head_dim = _positive_int(mtp, "head_dim")
    q_heads = _positive_int(mtp, "num_attention_heads")
    kv_heads = _positive_int(mtp, "num_key_value_heads")
    if q_heads % kv_heads:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    q, kv = q_heads * head_dim, kv_heads * head_dim

    per_layer = {
        "dflare_norm.weight": (hidden,),
        "input_layernorm.weight": (hidden,),
        "post_attention_layernorm.weight": (hidden,),
        "mlp.down_proj.weight": (hidden, intermediate),
        "mlp.gate_proj.weight": (intermediate, hidden),
        "mlp.up_proj.weight": (intermediate, hidden),
        "self_attn.k_norm.weight": (head_dim,),
        "self_attn.k_norm_ctx.weight": (head_dim,),
        "self_attn.k_proj.weight": (kv, hidden),
        "self_attn.k_proj_ctx.weight": (kv, hidden),
        "self_attn.o_proj.weight": (hidden, q),
        "self_attn.q_norm.weight": (head_dim,),
        "self_attn.q_proj.weight": (q, hidden),
        "self_attn.v_proj.weight": (kv, hidden),
        "self_attn.v_proj_ctx.weight": (kv, hidden),
    }
    layers = mtp["num_hidden_layers"]
    shapes = {
        **{f"layers.{i}.{key}": shape for i in range(layers) for key, shape in per_layer.items()},
        "fuse_weight": (layers + 1, len(mtp["target_layer_ids"])),
        "markov_head.dflare_norm.weight": (hidden,),
        "markov_head.hidden_out.bias": (hidden,),
        "markov_head.hidden_out.weight": (hidden, rank),
        "markov_head.markov_w1.weight": (vocab, rank),
        "markov_head.rnn_proj.bias": (3 * rank,),
        "markov_head.rnn_proj.weight": (3 * rank, 2 * rank + 2 * hidden),
        "mask_embed": (hidden,),
        "norm.weight": (hidden,),
    }
    return mtp, shapes


def inspect_inkling2_draft(raw_dir: str | Path, *, expected_sha256: str | None = None) -> Inkling2DraftAssets:
    """Validate the raw draft config and tensor inventory without allocating tensors.

    Supply the publisher's SHA-256 to also verify the payload against that release.
    The caller must keep the raw checkpoint stable throughout inspection.
    """
    from safetensors import SafetensorError, safe_open

    raw_dir = Path(raw_dir)
    config = json.loads((raw_dir / _CONFIG).read_bytes(), object_pairs_hook=_unique_keys)
    mtp, shapes = _draft_shapes(config)
    weights = raw_dir / _RAW_WEIGHTS
    weight_bytes = weights.stat().st_size
    digest = None
    if expected_sha256 is not None:
        expected_sha256 = expected_sha256.lower()
        if len(expected_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in expected_sha256):
            raise ValueError("Expected a 64-digit hexadecimal SHA-256")
        with weights.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"{weights}: SHA-256 mismatch, expected {expected_sha256}, got {digest}")

    tensors = {}
    try:
        with safe_open(weights, framework="pt") as storage:
            if different := shapes.keys() ^ set(storage.keys()):
                raise ValueError(f"Missing or unexpected DSpark tensor: {min(different)}")
            for key, shape in shapes.items():
                entry = storage.get_slice(key)
                actual = entry.get_dtype(), tuple(entry.get_shape())
                expected = "BF16", shape
                if actual != expected:
                    raise ValueError(f"Wrong dtype or shape for {key}: expected {expected}, got {actual}")
                tensors[key] = actual
    except SafetensorError as error:
        raise ValueError(f"Invalid DSpark safetensors file: {weights}") from error
    return Inkling2DraftAssets(weights, weight_bytes, digest, mtp, tensors, config["text_config"])


def _canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def _sha256(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def target_model_sha256(verified_target_files: Mapping[str, str]) -> str:
    """Bind the base target snapshot's verified files independently of mount and policy version.

    The caller supplies full byte digests from a trusted target HF inventory,
    including config.json, tokenizer.json and every target weight shard. Include
    other tokenizer/model assets and the weight index when present in the snapshot.
    """
    files = dict(verified_target_files)
    if (
        any(not isinstance(name, str) or not name or Path(name).name != name for name in files)
        or {_CONFIG, "tokenizer.json"} - files.keys()
        or _RAW_WEIGHTS in files
        or not any(name.endswith(".safetensors") for name in files)
    ):
        raise ValueError("target identity requires config, tokenizer and verified target weight files")
    return hashlib.sha256(
        _canonical_json({"schema_version": 1, "target_files": {name: _sha256(value) for name, value in files.items()}})
    ).hexdigest()


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _stamp(path: Path) -> tuple[int, ...]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
        raise ValueError(f"not a nonempty regular file: {path}")
    return _identity(info)


def _file_receipt(path: Path, *, expected_stamp: tuple[int, ...] | None = None) -> dict:
    if expected_stamp is None:
        expected_stamp = _stamp(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if _identity(os.fstat(stream.fileno())) != expected_stamp:
            raise ValueError(f"file changed before hashing: {path}")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _identity(os.fstat(stream.fileno())) != expected_stamp or _stamp(path) != expected_stamp:
            raise ValueError(f"file changed while hashing: {path}")
    return {"bytes": expected_stamp[2], "sha256": digest}


_LOCAL_ORIGIN = object()


@dataclass(frozen=True, slots=True)
class _LocalTarget:
    """A full read in this interpreter. Forked and deserialized copies cannot authorize reuse."""

    origin: object
    pid: int
    root: tuple[int, ...]
    files: tuple[tuple[str, str], ...]
    stamps: tuple[tuple[str, tuple[int, ...]], ...]


def hash_target_snapshot(converted: Path, *, capture: dict | None = None) -> str:
    """Hash the original Mini snapshot. Optionally retain its verified local inventory for this run."""
    return _target_snapshot(converted, check_storage=capture is not None, capture=capture)


def _verified_target_snapshot(
    converted: Path, *, verified_files: Mapping[str, str], verified_stamps: Mapping[str, Sequence[int]]
) -> str:
    """Reuse only a controller-authenticated inventory on the same physical files."""
    return _target_snapshot(converted, verified=(verified_files, verified_stamps))


def _target_snapshot(
    converted: Path,
    *,
    verified: tuple[Mapping[str, str], Mapping[str, Sequence[int]]] | None = None,
    check_storage: bool = False,
    capture: dict | None = None,
) -> str:
    if capture is not None and (type(capture) is not dict or capture or verified is not None or not check_storage):
        raise ValueError("target capture requires an empty dict and a full HF verification")
    converted = converted.resolve(strict=True)
    root = converted.lstat()
    if not stat.S_ISDIR(root.st_mode):
        raise ValueError("converted target snapshot must be a directory")
    fixed = {name: _stamp(converted / name) for name in _HF_ASSETS}
    index_path = converted / _HF_INDEX
    fd = os.open(index_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if _identity(os.fstat(stream.fileno())) != fixed[_HF_INDEX]:
            raise ValueError("target shard index changed before reading")
        index_bytes = stream.read()
        if _identity(os.fstat(stream.fileno())) != fixed[_HF_INDEX]:
            raise ValueError("target shard index changed while reading")
    index = json.loads(index_bytes, object_pairs_hook=_unique_keys)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if (
        not isinstance(weight_map, dict)
        or not weight_map
        or any(
            not name or not isinstance(shard, str) or not _HF_SHARD.fullmatch(shard) or shard == _RAW_WEIGHTS
            for name, shard in weight_map.items()
        )
    ):
        raise ValueError("target index must name local HF weight shard basenames")
    shards = set(weight_map.values())
    stamps = fixed | {name: _stamp(converted / name) for name in shards}
    if check_storage:
        from safetensors import safe_open

        # A complete manifest must bind the very shards the HF reader will open.
        if (converted / ".metadata").exists() or any(converted.rglob("*.distcp")):
            raise ValueError("SFT HF export must not include a training checkpoint")
        if shards & {_DECODER_WEIGHTS, _WEIGHTS} or {path.name for path in converted.glob("*.safetensors")} != shards:
            raise ValueError("HF shard inventory differs from the target index")
        for shard in shards:
            with safe_open(converted / shard, framework="pt", device="cpu") as reader:
                if set(reader.keys()) != {key for key, filename in weight_map.items() if filename == shard}:
                    raise ValueError(f"HF tensor inventory differs from the target index: {shard}")
    index_digest = hashlib.sha256(index_bytes).hexdigest()
    if verified is None:
        digests = {
            name: _file_receipt(converted / name, expected_stamp=stamp)["sha256"]
            for name, stamp in sorted(stamps.items())
            if name != _HF_INDEX
        }
        digests[_HF_INDEX] = index_digest
    else:
        files, witnessed = verified
        if (
            files.get(_HF_INDEX) != index_digest
            or {k for k in files if k.endswith(".safetensors")} != shards
            or not stamps.keys() <= files.keys()
            or any(tuple(witnessed.get(name, ())) != stamp for name, stamp in stamps.items())
        ):
            raise ValueError("target snapshot differs from the verified file inventory")
        digests = {name: files[name] for name in stamps}
    digest = target_model_sha256(digests)
    if _identity(converted.lstat()) != _identity(root) or stamps != {name: _stamp(converted / name) for name in stamps}:
        raise ValueError("target snapshot changed during hashing")
    if capture is not None:
        local = _LocalTarget(_LOCAL_ORIGIN, os.getpid(), _identity(root), tuple(digests.items()), tuple(stamps.items()))
        capture.update(files=digests, stamps=stamps, _local=local)
    return digest


def _fsync(path: Path, *, directory: bool = False) -> None:
    fd = os.open(path, os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def validate_draft_keys(keys, prefix: str = "inkling2_mtp.", *, preload: bool = False) -> Literal["AdamW", "DistMuon"]:
    """Recognize the private optimizer from the authenticated DCP inventory, never the main recipe."""
    from titaninfra.config._optimizer_manifest import MATRIX_DIST_MUON_KEY

    fields = {key[len(prefix) :] for key in keys if key.startswith(prefix)}
    if preload:
        if not {"rng.cpu", "rng_world_size"} <= fields:
            raise ValueError("missing Mini full-preload draft RNG ownership")
        fields -= {"rng.cpu", "rng.cuda", "rng_world_size"}
    if not {"identity", "versions"} <= fields or not any(k.startswith("decoder.") for k in fields):
        raise ValueError("Grain checkpoint missing Mini draft identity, versions or decoder")
    family = {k.split(".", 1)[0] for k in fields} - {"identity", "versions", "decoder"}
    if family == {"adamw"}:
        for part in ("adamw.state", "adamw.param_groups"):
            if not any(k.startswith(part + ".") for k in fields):
                raise ValueError(f"Grain checkpoint missing Mini draft {part}")
        return "AdamW"
    if (
        family != {"dist_muon", "optimizer_contract"}
        or not {"optimizer_contract", f"dist_muon.{MATRIX_DIST_MUON_KEY}"} <= fields
    ):
        raise ValueError("missing or mixed Mini draft optimizer checkpoint")
    slots: dict[str, set[str]] = {}
    rates = set()
    for key in fields:
        if key.startswith("dist_muon.state."):
            name, _, slot = key.removeprefix("dist_muon.state.").rpartition(".")
            slots.setdefault(name, set()).add(slot)
        elif key.startswith("dist_muon.param_groups.") and key.endswith(".lr"):
            rates.add(key.removeprefix("dist_muon.param_groups.").removesuffix(".lr"))
    if slots.keys() != rates or any(f"decoder.{name}" not in fields for name in slots):
        raise ValueError("Mini draft optimizer parameter names or learning rates differ")
    if {frozenset(values) for values in slots.values()} != {frozenset(_SLOTS), frozenset({"momentum_buffer"})}:
        raise ValueError("Mini draft optimizer has incomplete momentum or AdamW state")
    return "DistMuon"


def _matrix_groups(runtime: DetachedDraft) -> list[dict]:
    """Read role, FQN order and the LR that the native local update applies per matrix."""
    import torch
    from torchtitan.distributed.flex_shard.dist_muon import _adjust_muon_learning_rate

    from titaninfra.optimizers.dist_muon_container import MatrixDistMuonContainer
    from titaninfra.optimizers.dist_muon_core import LocalMatrixDistMuon

    optimizer = runtime.optimizer
    if not isinstance(optimizer, MatrixDistMuonContainer) or optimizer.dist_muon_layout != "matrix":
        raise ValueError("draft optimizer requires native whole-matrix DistMuon")
    remaining = {name: p for name, p in runtime.decoder.named_parameters() if p.requires_grad}
    groups = []
    for leaf in optimizer.optimizers:
        (group,) = leaf.param_groups
        matrix = isinstance(leaf, LocalMatrixDistMuon)
        if not matrix and not isinstance(leaf, torch.optim.AdamW):
            raise ValueError("unexpected private optimizer leaf")
        lr = group["lr"]
        if lr != (runtime.optimizer_config.muon_lr if matrix else runtime.optimizer_config.lr):
            raise ValueError("private optimizer learning rate differs from its recipe")
        names = tuple(group["param_names"])
        effective = []
        for name, param in zip(names, group["params"], strict=True):
            if remaining.pop(name, None) is not param:
                raise ValueError(f"private optimizer ownership differs for {name}")
            effective.append(_adjust_muon_learning_rate(lr, group["adjust_lr_fn"], param.shape) if matrix else lr)
        groups.append(
            {
                "kind": "muon" if matrix else "adamw",
                "names": names,
                "lr": lr,
                "effective_lr": effective,
                "options": {k: v for k, v in group.items() if k not in {"lr", "params", "param_names"}},
            }
        )
    if remaining or {g["kind"] for g in groups} != {"muon", "adamw"}:
        raise ValueError("incomplete Mini draft optimizer ownership")
    return groups


def initialize_draft_state(runtime: DetachedDraft) -> None:
    """Allocate DCP's exact state skeleton without stepping any private leaf."""
    import torch

    if runtime.optimizer_config.name == "DistMuon":
        runtime._optimizer_groups = _matrix_groups(runtime)
        leaves = runtime.optimizer.optimizers
    else:
        if not isinstance(runtime.optimizer, torch.optim.AdamW):
            raise ValueError("legacy draft optimizer must be AdamW")
        runtime._optimizer_groups = runtime.optimizer.state_dict()["param_groups"]
        leaves = (runtime.optimizer,)
    for leaf in leaves:
        for group in leaf.param_groups:
            for param in group["params"]:
                if leaf.state.get(param):
                    raise ValueError("draft optimizer must start with empty state")
                if isinstance(leaf, torch.optim.AdamW):
                    leaf.state[param] = {
                        "step": torch.zeros((), dtype=torch.float32, device="cpu"),
                        "exp_avg": torch.zeros_like(param),
                        "exp_avg_sq": torch.zeros_like(param),
                    }
                else:
                    leaf.state[param] = {"momentum_buffer": torch.zeros_like(param)}


def _matrix_contract(runtime: DetachedDraft, version: int) -> bytes:
    groups = _matrix_groups(runtime)
    if groups != runtime._optimizer_groups:
        raise ValueError("draft optimizer groups changed after binding")
    return _canonical_json(
        {
            "schema_version": 2,
            "family": "DistMuon",
            "recipe_sha256": runtime.identity,
            "groups": groups,
            "optimizer_step": version,
        }
    )


def _matrix_slots(runtime: DetachedDraft) -> dict:
    """Inspect existing slots before native DCP can allocate a missing momentum buffer."""
    import torch

    tensors = {}
    for leaf, group in zip(runtime.optimizer.optimizers, runtime._optimizer_groups, strict=True):
        keys = {"momentum_buffer"} if group["kind"] == "muon" else _SLOTS
        for name, param in zip(group["names"], leaf.param_groups[0]["params"], strict=True):
            state = leaf.state.get(param, {})
            if state.keys() != keys:
                raise ValueError(f"draft optimizer slots differ for {name}")
            for field, tensor in state.items():
                shape = () if field == "step" else param.shape
                if tensor.shape != shape or tensor.dtype != torch.float32 or tensor.layout != torch.strided:
                    raise ValueError(f"draft optimizer slot layout differs for {name}.{field}")
                tensors[f"state.{name}.{field}"] = tensor
    return tensors


def _check_restored_tensor(name, value, reference):
    import torch

    if (
        not isinstance(value, torch.Tensor)
        or value.shape != reference.shape
        or value.dtype != reference.dtype
        or value.layout != torch.strided
        or not torch.isfinite(value).all()
        or (name.endswith(".exp_avg_sq") and (value < 0).any())
    ):
        raise ValueError(f"invalid draft optimizer or decoder tensor: {name}")


def _check_adamw(runtime: DetachedDraft, saved: dict, version: int, *, restoring: bool = False) -> None:
    """Check schema 1 before PyTorch may coerce options or slot precision."""
    import torch

    if set(saved) != {"param_groups", "state"} or saved["param_groups"] != runtime._optimizer_groups:
        raise ValueError("draft optimizer options or parameter order differ from the recipe")
    ids = [index for group in runtime._optimizer_groups for index in group["params"]]
    if set(ids) != saved["state"].keys():
        raise ValueError("draft optimizer parameter inventory differs")
    parameters = [p for p in runtime.decoder.parameters() if p.requires_grad]
    owned = [p for group in runtime.optimizer.param_groups for p in group["params"]]
    if list(map(id, parameters)) != list(map(id, owned)):
        raise ValueError("draft optimizer parameter order differs")
    for index, param in zip(ids, parameters, strict=True):
        slot = saved["state"][index]
        if set(slot) != _SLOTS or any(
            not isinstance(t, torch.Tensor) or t.dtype != torch.float32 for t in slot.values()
        ):
            raise ValueError("draft optimizer tensor inventory or precision differs")
        if (
            slot["step"].ndim
            or slot["step"].item() != version
            or any(slot[key].shape != param.shape for key in ("exp_avg", "exp_avg_sq"))
        ):
            raise ValueError("draft optimizer does not match the committed version")
        if restoring:
            for field in ("exp_avg", "exp_avg_sq"):
                _check_restored_tensor(f"adamw.{index}.{field}", slot[field], param)


def _check_matrix_state(runtime: DetachedDraft, flat: dict, version: int) -> None:
    """Native restore checks group settings and shapes. This draft has no main LR scheduler."""
    import torch

    for group in runtime._optimizer_groups:
        for name in group["names"]:
            if flat.get(f"param_groups.{name}.lr") != group["lr"]:
                raise ValueError(f"draft optimizer learning rate differs for {name}")
            if group["kind"] == "adamw":
                step = flat.get(f"state.{name}.step")
                if (
                    not isinstance(step, torch.Tensor)
                    or step.dtype != torch.float32
                    or step.ndim
                    or step.item() != version
                ):
                    raise ValueError(f"draft optimizer step differs for {name}")


def _check_versions(runtime: DetachedDraft, policy: int, draft: int) -> None:
    """The recipe determines whether the policy advances. The cursor belongs to the outer trainer."""
    if type(policy) is not int or type(draft) is not int or draft < 0:
        raise ValueError("invalid draft checkpoint versions")
    if runtime.draft_only:
        if policy != 0:
            raise ValueError("draft_only checkpoint requires a fixed policy version of zero")
    elif draft > policy:
        raise ValueError("invalid draft checkpoint versions")


def draft_state_dict(runtime: DetachedDraft) -> dict[str, Any]:
    """Write the original AdamW DCP layout or the native flat, FQN-keyed matrix layout."""
    import torch

    _check_versions(runtime, runtime.policy_version, runtime.version)
    state = {
        "identity": torch.tensor(list(bytes.fromhex(runtime.identity)), dtype=torch.uint8, device="cpu"),
        "versions": torch.tensor([runtime.policy_version, runtime.version], dtype=torch.int64, device="cpu"),
        "decoder": runtime.decoder.state_dict(),
    }
    if runtime.optimizer_config.name == "DistMuon":
        state["optimizer_contract"] = _matrix_contract(runtime, runtime.version)
        _matrix_slots(runtime)
        flat = runtime.optimizer.state_dict()
        _check_matrix_state(runtime, flat, runtime.version)
        state["dist_muon"] = flat
    else:
        state["adamw"] = runtime.optimizer.state_dict()
        _check_adamw(runtime, state["adamw"], runtime.version)
    return state


def load_draft_state_dict(runtime: DetachedDraft, state: dict[str, Any]) -> tuple[int, int]:
    """Restore one committed pair into an already bound optimizer. Never switch families."""
    import torch

    identity = state.get("identity")
    if (
        not isinstance(identity, torch.Tensor)
        or identity.dtype != torch.uint8
        or identity.shape != (32,)
        or bytes(identity.tolist()).hex() != runtime.identity
    ):
        raise ValueError("draft checkpoint recipe or original asset digest differs")
    versions = state.get("versions")
    if not isinstance(versions, torch.Tensor) or versions.dtype != torch.int64 or versions.shape != (2,):
        raise ValueError("invalid draft checkpoint versions")
    policy, draft = versions.tolist()
    _check_versions(runtime, policy, draft)
    matrix = runtime.optimizer_config.name == "DistMuon"
    keys = {"dist_muon", "optimizer_contract"} if matrix else {"adamw"}
    if state.keys() != {"identity", "versions", "decoder"} | keys:
        raise ValueError("incompatible draft optimizer checkpoint family or inventory")
    decoder = runtime.decoder.state_dict()
    if state["decoder"].keys() != decoder.keys():
        raise ValueError("draft decoder inventory differs")
    for name, tensor in decoder.items():
        _check_restored_tensor(name, state["decoder"][name], tensor)
    if matrix:
        if state["optimizer_contract"] != _matrix_contract(runtime, draft):
            raise ValueError("draft optimizer type, groups, rates or step differ")
        _check_matrix_state(runtime, state["dist_muon"], draft)
        for name, tensor in _matrix_slots(runtime).items():
            _check_restored_tensor(name, state["dist_muon"].get(name), tensor)
        runtime.optimizer.load_state_dict(state["dist_muon"])
        _check_matrix_state(runtime, runtime.optimizer.state_dict(), draft)
    else:
        _check_adamw(runtime, state["adamw"], draft, restoring=True)
        runtime.optimizer.load_state_dict(state["adamw"])
        _check_adamw(runtime, runtime.optimizer.state_dict(), draft)
    runtime.decoder.load_state_dict(state["decoder"], strict=True)
    return policy, draft


def _layout(runtime):
    import torch

    if not isinstance(runtime.optimizer, torch.optim.AdamW):
        raise ValueError("schema-1 SFT optimizer continuation requires AdamW; use decoder-only transfer or native DCP")
    receipt = runtime.receipt(0)
    if receipt["draft_version"] != 0 or receipt["asset_sha256"] != MINI_DRAFT_SHA256:
        raise ValueError("offline draft artifact requires an independent Mini runtime at the factory policy version")
    recipe = _sha256(receipt["recipe_sha256"])
    decoder = runtime.decoder.state_dict()
    optimizer = runtime.optimizer.state_dict()
    slots = optimizer["state"]
    expected_ids = [index for group in optimizer["param_groups"] for index in group["params"]]
    if len(expected_ids) != len(set(expected_ids)) or set(slots) != set(expected_ids):
        raise ValueError("incomplete private AdamW state")
    tensors = {f"decoder.{name}": tensor for name, tensor in decoder.items()}
    for index, state in slots.items():
        if set(state) != _SLOTS:
            raise ValueError("unexpected private AdamW tensor slots")
        tensors.update({f"adamw.{index}.{name}": tensor for name, tensor in state.items()})
    if not tensors or any(t.dtype != torch.float32 or t.layout != torch.strided for t in tensors.values()):
        raise ValueError("offline SFT draft requires FP32 dense decoder and AdamW tensors")
    return decoder, optimizer, tensors, recipe


def _validated_tensor(name, tensor, reference, step):
    import torch

    if tensor.shape != reference.shape or tensor.dtype != reference.dtype or not torch.isfinite(tensor).all():
        raise ValueError(f"invalid SFT draft tensor layout or values: {name}")
    if name.startswith("adamw.") and name.endswith(".step") and (tensor.ndim or tensor.item() != step):
        raise ValueError(f"private AdamW step differs: {name}")
    if name.startswith("adamw.") and name.endswith(".exp_avg_sq") and (tensor < 0).any():
        raise ValueError(f"negative AdamW second moment: {name}")


def _decoder_tensors(decoder):
    import torch

    if not decoder or any(t.dtype != torch.float32 or t.layout != torch.strided for t in decoder.values()):
        raise ValueError("SFT draft transfer requires a dense FP32 decoder")
    return {f"decoder.{name}": value for name, value in decoder.items()}


def _check_transfer_source(source, policy, draft):
    if type(policy) is not int or type(draft) is not int or not 0 < draft <= policy:
        raise ValueError("SFT draft transfer requires a committed policy and a positive draft update count")
    if not isinstance(source, dict):
        raise ValueError("missing SFT draft transfer source")
    _sha256(source.get("target_snapshot_sha256"))


def _require_sft_artifact(runtime) -> None:
    # Version zero also identifies the historical standalone AdamW producer.
    # An independently stepped decoder must never enter that legacy branch.
    if getattr(runtime, "draft_only", False):
        raise ValueError("draft_only requires its own frozen target handoff and cannot use an SFT training artifact")


def _handoff_group():
    from titaninfra.data.grain_workers import Group
    from titaninfra.utils.distributed import worker_world_size

    group = Group()
    if (worker_world_size() or 1) != group.size:
        raise ValueError("distributed SFT export requires the active training process group")
    return group


def save_sft_draft_for_hf(path: Path, supervised: SupervisedDraft, *, hf_path: Path, step: int) -> dict[str, Any]:
    """Pair a replicated, committed decoder with a completed native HF export.

    All trainer ranks call this after the HF writer verifies the live model's
    key, shape and dtype coverage. Only the global leader reads and writes
    files. The caller publishes the two staged directories together.
    """
    group = _handoff_group()

    def committed() -> dict[str, int | str]:
        if type(step) is not int or step < 1:
            raise ValueError("SFT export requires a completed target step")
        _require_sft_artifact(supervised.draft)
        receipt = supervised.receipt(step)
        draft = receipt["draft_version"]
        if (
            receipt["policy_version"] != step
            or type(draft) is not int
            or not 0 < draft <= step
            or receipt["asset_sha256"] != MINI_DRAFT_SHA256
        ):
            raise ValueError("SFT export requires a committed draft with a positive update count")
        return receipt

    def write() -> dict[str, Any]:
        target = hf_path.resolve(strict=True)
        destination = path.resolve()
        if hf_path.is_symlink() or destination.parent != target.parent or destination == target:
            raise ValueError("SFT draft and HF target require separate sibling export directories")
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        start = perf_counter()
        digest = _target_snapshot(target, check_storage=True)
        verified = perf_counter()
        result = save_sft_draft(path, supervised.draft, source={"target_snapshot_sha256": digest}, step=step)
        logging.getLogger(__name__).info(
            "HF draft export target_snapshot_s=%.3f draft_write_s=%.3f", verified - start, perf_counter() - verified
        )
        return result

    group.agree(committed)
    return group.leader(write)


def save_sft_draft(path: Path, runtime, *, source: dict, step: int) -> dict:
    """Export a committed SFT decoder alongside its HF target.

    Pass the target step, including steps with no draft supervision. The
    standalone version-zero AdamW producer retains its original complete
    schema-1 artifact and uses its private optimizer step instead.
    """
    if type(step) is not int or step < 1 or not isinstance(source, dict) or not source:
        raise ValueError("expected a positive SFT step and nonempty source identity")
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    _require_sft_artifact(runtime)
    receipt = runtime.receipt(runtime.policy_version)
    if runtime.policy_version:
        # The target commit seals both versions. This path never touches
        # the optimizer or builds a training checkpoint.
        if receipt["policy_version"] != step or receipt["asset_sha256"] != MINI_DRAFT_SHA256:
            raise ValueError("SFT target step or factory asset differs from the committed decoder")
        _check_transfer_source(source, receipt["policy_version"], receipt["draft_version"])
        tensors = _decoder_tensors(runtime.decoder.state_dict())
        weights = _DECODER_WEIGHTS
        manifest = {
            "schema_version": 2,
            "artifact": "decoder_only",
            "policy_version": step,
            "draft_version": receipt["draft_version"],
            "recipe_sha256": _sha256(receipt["recipe_sha256"]),
        }
    else:
        _, optimizer, tensors, recipe = _layout(runtime)
        weights = _WEIGHTS
        manifest = {
            "schema_version": 1,
            "recipe_sha256": recipe,
            "optimizer_step": step,
            "adamw_param_groups": optimizer["param_groups"],
        }
    return _write_draft(path, tensors, weights, manifest | {"source": source})


def _check_offline_versions(policy, draft, consumed):
    if (
        type(policy) is not int
        or policy != 0
        or type(draft) is not int
        or type(consumed) is not int
        or not 0 < draft <= consumed
    ):
        raise ValueError("draft_only requires a fixed target and positive updates within the consumed steps")


def _offline_recipe(runtime: DetachedDraft) -> str:
    """Schema 3 changes the source decoder. The DCP identity keeps its exact source pin."""
    if not runtime.draft_only or runtime.identity != draft_recipe_sha256(runtime.config, runtime.optimizer_config):
        raise ValueError("draft_only requires the original frozen training recipe")
    config = runtime.config.model_copy(update={"warm_start_path": None, "warm_start_manifest_sha256": None})
    return draft_recipe_sha256(config, runtime.optimizer_config)


def verify_target_inventory(path: Path, *, target_inventory: dict | None, expected_sha256: str) -> None:
    """Recheck the frozen HF snapshot on the leader, falling back to full hashing outside its original process."""
    expected_sha256 = _sha256(expected_sha256)
    local = target_inventory.get("_local") if isinstance(target_inventory, dict) else None
    verified = None
    if isinstance(local, _LocalTarget) and local.origin is _LOCAL_ORIGIN and local.pid == os.getpid():
        files, stamps = dict(local.files), dict(local.stamps)
        if (
            target_inventory.get("files") != files
            or target_inventory.get("stamps") != stamps
            or _identity(path.resolve(strict=True).lstat()) != local.root
        ):
            raise ValueError("frozen target differs from the captured local inventory")
        verified = files, stamps
    if _target_snapshot(path, verified=verified, check_storage=True) != expected_sha256:
        raise ValueError("draft_only target differs from the frozen HF snapshot")


def save_draft_only_for_hf(
    path: Path,
    supervised: SupervisedDraft,
    *,
    hf_path: Path,
    target_snapshot_sha256: str,
    consumed_steps: int,
    target_inventory: dict | None = None,
) -> dict[str, Any]:
    """Publish only the committed decoder. The caller pins the original HF identity before training."""
    import torch

    group = _handoff_group()
    runtime = supervised.draft

    def committed():
        receipt = supervised.receipt(0)
        recipe = _offline_recipe(runtime)
        version = receipt["draft_version"]
        _check_offline_versions(receipt["policy_version"], version, consumed_steps)
        if receipt["asset_sha256"] != MINI_DRAFT_SHA256 or receipt["recipe_sha256"] != runtime.identity:
            raise ValueError("draft_only receipt does not match the bound decoder")
        # Both supported optimizers have an AdamW leaf. Read its CPU step
        # counters without gathering any momentum tensors or creating a DCP.
        leaves = getattr(runtime.optimizer, "optimizers", (runtime.optimizer,))
        steps = [
            leaf.state.get(p, {}).get("step")
            for leaf in leaves
            if isinstance(leaf, torch.optim.AdamW)
            for params in leaf.param_groups
            for p in params["params"]
        ]
        if not steps or any(not isinstance(s, torch.Tensor) or s.ndim or s.item() != version for s in steps):
            raise ValueError("draft_only optimizer does not match the committed updates")
        return runtime.identity, {
            "schema_version": 3,
            "artifact": "draft_only",
            "policy_version": 0,
            "draft_version": version,
            "consumed_steps": consumed_steps,
            "recipe_sha256": recipe,
            "source": {"target_snapshot_sha256": _sha256(target_snapshot_sha256)},
        }

    _, manifest = group.agree(committed)

    def write():
        if path.resolve().is_relative_to(hf_path.resolve(strict=True)):
            raise ValueError("draft_only output must be outside the frozen target")
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        tensors = _decoder_tensors(runtime.decoder.state_dict())
        return _write_draft(
            path, tensors, _DECODER_WEIGHTS, manifest, hf_path=hf_path, target_inventory=target_inventory
        )

    return group.leader(write)


def _write_draft(
    path, tensors, weights, manifest, *, hf_path: Path | None = None, target_inventory: dict | None = None
):
    from safetensors.torch import save_file

    values = {}
    for name, tensor in tensors.items():
        value = tensor.detach().to(device="cpu", copy=True).contiguous()
        _validated_tensor(name, value, tensor, manifest.get("optimizer_step"))
        values[name] = value
    if weights == _DECODER_WEIGHTS:
        manifest["tensors"] = {name: _tensor_witness(value) for name, value in values.items()}

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sft-draft-", dir=path.parent) as temporary:
        stage = Path(temporary) / "artifact"
        stage.mkdir()
        save_file(values, stage / weights)
        manifest.update(factory_assets=_FACTORY, weights=_file_receipt(stage / weights))
        data = _canonical_json(manifest)
        (stage / _MANIFEST).write_bytes(data)
        for name in (weights, _MANIFEST):
            _fsync(stage / name)
        _fsync(stage, directory=True)
        if hf_path is not None:
            verify_target_inventory(
                hf_path, target_inventory=target_inventory, expected_sha256=manifest["source"]["target_snapshot_sha256"]
            )
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        stage.rename(path)
        _fsync(path.parent, directory=True)
    return json.loads(data) | {"manifest_sha256": hashlib.sha256(data).hexdigest()}


def _verified_manifest(path, manifest_sha256, *, allow_transfer=False, draft_only=False):
    """Continuation and historical replay accept only the original file pair."""
    if path.is_symlink() or not path.is_dir():
        raise ValueError("unexpected SFT draft artifact inventory")
    names = {file.name for file in path.iterdir()}
    transfer = draft_only or (allow_transfer and _DECODER_WEIGHTS in names)
    weights = _DECODER_WEIGHTS if transfer else _WEIGHTS
    schema = 3 if draft_only else (2 if transfer else 1)
    if names != {weights, _MANIFEST}:
        raise ValueError("unexpected SFT draft artifact inventory")
    stamps = {name: _stamp(path / name) for name in (_MANIFEST, weights)}
    data = (path / _MANIFEST).read_bytes()
    if hashlib.sha256(data).hexdigest() != _sha256(manifest_sha256):
        raise ValueError("SFT draft manifest SHA-256 differs")
    manifest = json.loads(data)
    if (
        not isinstance(manifest, dict)
        or data != _canonical_json(manifest)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != schema
        or manifest.get("factory_assets") != _FACTORY
    ):
        raise ValueError("SFT draft schema or factory differs")
    if transfer:
        fields = {
            "schema_version",
            "artifact",
            "policy_version",
            "draft_version",
            "recipe_sha256",
            "factory_assets",
            "source",
            "weights",
            "tensors",
        }
        if manifest["schema_version"] == 3:
            if set(manifest) != fields | {"consumed_steps"} or manifest["artifact"] != "draft_only":
                raise ValueError("expected a draft_only transfer")
            _check_offline_versions(manifest["policy_version"], manifest["draft_version"], manifest["consumed_steps"])
        else:
            if set(manifest) != fields or manifest["artifact"] != "decoder_only":
                raise ValueError("expected a decoder-only SFT draft transfer")
            _check_transfer_source(manifest["source"], manifest["policy_version"], manifest["draft_version"])
    elif type(manifest.get("optimizer_step")) is not int or manifest["optimizer_step"] < 1:
        raise ValueError("invalid SFT draft optimizer step")
    _sha256(manifest.get("recipe_sha256"))
    if _file_receipt(path / weights, expected_stamp=stamps[weights]) != manifest.get("weights"):
        raise ValueError("SFT draft training weights SHA-256 differs")
    return manifest, stamps


def _validated_payload(path, manifest, stamps, expected, *, decoder_only=False):
    from safetensors import safe_open

    values = {}
    transfer = manifest["schema_version"] in (2, 3)
    weights = _DECODER_WEIGHTS if transfer else _WEIGHTS
    if transfer and (not isinstance(manifest["tensors"], dict) or manifest["tensors"].keys() != expected.keys()):
        raise ValueError("SFT transfer decoder tensor inventory differs")
    with safe_open(path / weights, framework="pt", device="cpu") as file:
        if set(file.keys()) != expected.keys():
            raise ValueError("SFT draft decoder or optimizer tensor inventory differs")
        for name, reference in expected.items():
            value = file.get_tensor(name)
            _validated_tensor(name, value, reference, manifest.get("optimizer_step"))
            if transfer and _tensor_witness(value) != manifest["tensors"][name]:
                raise ValueError(f"SFT decoder tensor digest or layout differs: {name}")
            if not decoder_only or name.startswith("decoder."):
                values[name] = value
        if any(_stamp(path / name) != stamp for name, stamp in stamps.items()):
            raise ValueError("SFT draft artifact changed during verification")
    return values


def restore_sft_draft(path: Path, runtime, *, source: dict, manifest_sha256: str) -> dict:
    """Verify and load a fresh isolated decoder and its private AdamW state."""
    _require_sft_artifact(runtime)
    path = Path(path)
    decoder, optimizer, expected, recipe = _layout(runtime)
    if any(state["step"].item() != 0 for state in optimizer["state"].values()):
        raise ValueError("SFT draft restore requires a fresh private AdamW")
    manifest, stamps = _verified_manifest(path, manifest_sha256)
    if (
        manifest["recipe_sha256"] != recipe
        or _canonical_json(manifest.get("source")) != _canonical_json(source)
        or _canonical_json(manifest.get("adamw_param_groups")) != _canonical_json(optimizer["param_groups"])
    ):
        raise ValueError("SFT draft source, recipe or optimizer differs")
    values = _validated_payload(path, manifest, stamps, expected)
    runtime.decoder.load_state_dict({name: values[f"decoder.{name}"] for name in decoder}, strict=True)
    runtime.optimizer.load_state_dict(
        {
            "param_groups": optimizer["param_groups"],
            "state": {
                index: {name: values[f"adamw.{index}.{name}"].clone() for name in _SLOTS}
                for index in optimizer["state"]
            },
        }
    )
    return manifest | {"manifest_sha256": manifest_sha256}


def _warm_start_source(source, target_snapshot_sha256):
    """Authenticate the legacy eight-rank SFT rollout record before its v0 handoff."""
    if not isinstance(source, dict) or source.get("target_snapshot_sha256") != _sha256(target_snapshot_sha256):
        raise ValueError("SFT draft target snapshot differs from the fresh RL target")
    ranks = source.get("target_rank_state_sha256")
    request = source.get("request_id")
    if (
        not isinstance(ranks, dict)
        or set(ranks) != {str(rank) for rank in range(8)}
        or not isinstance(request, str)
        or not request.strip()
    ):
        raise ValueError("SFT draft source lacks complete rank or request evidence")
    for value in (*ranks.values(), source.get("rollouts_sha256"), source.get("verified_sft_record_sha256")):
        _sha256(value)


def _legacy_warm_tensors(runtime, decoder, groups):
    """Verify the complete SFT AdamW layout independently of the new RL optimizer."""
    import torch

    if (
        not isinstance(groups, list)
        or not groups
        or any(not isinstance(group, dict) or not isinstance(group.get("params"), list) for group in groups)
    ):
        raise ValueError("missing SFT AdamW parameter inventory")
    saved_ids = [index for group in groups for index in group["params"]]
    parameters = tuple(runtime.decoder.parameters())
    if (
        len(saved_ids) != len(parameters)
        or any(type(index) is not int or index < 0 for index in saved_ids)
        or len(set(saved_ids)) != len(saved_ids)
    ):
        raise ValueError("invalid SFT AdamW parameter inventory")
    expected = _decoder_tensors(decoder)
    step = torch.empty((), dtype=torch.float32)
    for index, parameter in zip(saved_ids, parameters, strict=True):
        expected.update(
            {
                f"adamw.{index}.step": step,
                f"adamw.{index}.exp_avg": parameter,
                f"adamw.{index}.exp_avg_sq": parameter,
            }
        )
    return expected


def _tensor_witness(tensor):
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": tensor_digest(tensor)}


def _zero_digest(nbytes):
    digest = hashlib.sha256()
    block = bytes(min(nbytes, 8 << 20))
    remaining = nbytes
    while remaining:
        size = min(remaining, len(block))
        digest.update(block[:size])
        remaining -= size
    return digest.hexdigest()


def _warm_start_readback(runtime, expected, optimizer_before, *, manifest_sha256, target_snapshot_sha256):
    """Read the installed FP32 decoder and pristine private optimizer directly after load."""
    decoder_witness = {name: _tensor_witness(value) for name, value in runtime.decoder.state_dict().items()}
    if set(expected) != {f"decoder.{name}" for name in decoder_witness} or any(
        witness != _tensor_witness(expected[f"decoder.{name}"]) for name, witness in decoder_witness.items()
    ):
        raise ValueError("warm-start readback differs from the verified SFT decoder")

    if isinstance(optimizer_before, bytes):
        if optimizer_before != _matrix_contract(runtime, 0):
            raise ValueError("warm-start changed the private DistMuon optimizer groups")
        slots = _matrix_slots(runtime)
        witnesses = {key: _tensor_witness(value) for key, value in slots.items()}
        zero = {size: _zero_digest(size) for size in {tensor.nbytes for tensor in slots.values()}}
        for key, witness in witnesses.items():
            if witness["sha256"] != zero[slots[key].nbytes]:
                raise ValueError(f"warm-start optimizer slot is not bitwise zero at {key}")
        return {
            **json.loads(optimizer_before),
            "policy_version": 0,
            "draft_version": 0,
            "manifest_sha256": manifest_sha256,
            "target_snapshot_sha256": target_snapshot_sha256,
            "decoder": decoder_witness,
            "optimizer": witnesses,
        }

    _, optimizer, tensors, recipe = _layout(runtime)
    if _canonical_json(optimizer_before["param_groups"]) != _canonical_json(optimizer["param_groups"]):
        raise ValueError("warm-start changed the private RL AdamW parameter groups")
    parameters = {id(parameter): name for name, parameter in runtime.decoder.named_parameters()}
    optimizer_parameter_names = {}
    for live, saved in zip(runtime.optimizer.param_groups, optimizer["param_groups"], strict=True):
        for parameter, index in zip(live["params"], saved["params"], strict=True):
            if id(parameter) not in parameters or str(index) in optimizer_parameter_names:
                raise ValueError("warm-start AdamW parameter does not belong uniquely to the draft")
            optimizer_parameter_names[str(index)] = parameters[id(parameter)]
    if (
        len(optimizer_parameter_names) != len(parameters)
        or set(optimizer_parameter_names.values()) != set(parameters.values())
        or set(decoder_witness) != set(parameters.values())
    ):
        raise ValueError("warm-start AdamW parameter inventory differs from the decoder")

    optimizer_witness = {}
    zero_digests = {}
    for index, name in optimizer_parameter_names.items():
        for slot in sorted(_SLOTS):
            key = f"adamw.{index}.{slot}"
            tensor = tensors[key]
            expected_shape = [] if slot == "step" else decoder_witness[name]["shape"]
            if list(tensor.shape) != expected_shape:
                raise ValueError(f"warm-start AdamW slot layout differs at {key}")
            witness = _tensor_witness(tensor)
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes not in zero_digests:
                zero_digests[nbytes] = _zero_digest(nbytes)
            if witness["sha256"] != zero_digests[nbytes]:
                raise ValueError(f"warm-start AdamW slot is not bitwise zero at {key}")
            optimizer_witness[key] = witness
    return {
        "schema_version": 1,
        "policy_version": 0,
        "draft_version": 0,
        "manifest_sha256": manifest_sha256,
        "target_snapshot_sha256": target_snapshot_sha256,
        "recipe_sha256": recipe,
        "decoder": decoder_witness,
        "optimizer": optimizer_witness,
        "optimizer_step": 0,
        "adamw_param_groups": optimizer["param_groups"],
        "optimizer_parameter_names": optimizer_parameter_names,
    }


def write_warm_start_readback(readback, output, *, rank):
    """Bind a worker-local v0 readback to its actual fresh training attempt."""
    if type(rank) is not int or rank < 0 or readback is None:
        raise ValueError("SFT warm-start readback requires a valid trainer rank and v0 witness")
    state = getattr(output, "state", None)
    if state is not None and (state.get("role") != "trainer" or state.get("rank") != rank):
        raise ValueError("SFT warm-start readback worker identity differs from the trainer rank")
    identity = output.identity
    path = Path(output.directory) / WARM_START_READBACK_NAME
    payload = readback | {
        "rank": rank,
        "run_id": identity.run_id,
        "attempt": identity.attempt,
        "config_digest": identity.config_digest,
    }
    with path.open("xb") as stream:
        stream.write(_canonical_json(payload))
    _fsync(path)
    _fsync(path.parent, directory=True)


def _fresh_decoder(runtime):
    """Verify the decoder has not been handed off or stepped and its private slots are pristine."""
    import torch

    if getattr(runtime, "_sft_draft_warm_started", False):
        raise ValueError("SFT draft warm start already applied")
    if runtime.policy_version != 0 or runtime.version != 0:
        raise ValueError("SFT draft warm start requires fresh RL v0")
    if isinstance(runtime.optimizer, torch.optim.AdamW):
        decoder, optimizer, _, _ = _layout(runtime)
        if any(
            state["step"].item() != 0 or state["exp_avg"].any() or state["exp_avg_sq"].any()
            for state in optimizer["state"].values()
        ):
            raise ValueError("SFT draft warm start requires pristine private AdamW")
    else:
        runtime.receipt(0)
        decoder = runtime.decoder.state_dict()
        optimizer = _matrix_contract(runtime, 0)
        if any(tensor.any() for tensor in _matrix_slots(runtime).values()):
            raise ValueError("SFT draft warm start requires pristine private DistMuon")
    return decoder, optimizer


def warm_start_draft_only(
    path: Path,
    runtime: DetachedDraft,
    *,
    hf_path: Path,
    manifest_sha256: str,
    target_snapshot_sha256: str,
    target_inventory: dict | None = None,
) -> dict[str, Any]:
    """Install a pinned offline decoder on a fresh frozen target. Do not restore the source cursor or optimizer."""
    group = _handoff_group()
    result = {}

    def binding():
        recipe = _offline_recipe(runtime)
        config = runtime.config
        if (
            config.warm_start_manifest_sha256 != _sha256(manifest_sha256)
            or config.warm_start_path is None
            or Path(config.warm_start_path).resolve() != path.resolve()
        ):
            raise ValueError("draft_only handoff differs from the configured path or manifest pin")
        return recipe, manifest_sha256, _sha256(target_snapshot_sha256)

    def load():
        decoder, optimizer = _fresh_decoder(runtime)
        manifest, stamps = _verified_manifest(path, manifest_sha256, draft_only=True)
        if manifest["recipe_sha256"] != recipe or manifest["source"] != {
            "target_snapshot_sha256": target_snapshot_sha256
        }:
            raise ValueError("draft_only recipe or target snapshot differs")
        values = _validated_payload(path, manifest, stamps, _decoder_tensors(decoder), decoder_only=True)
        runtime.decoder.load_state_dict({name: values[f"decoder.{name}"] for name in decoder}, strict=True)
        _warm_start_readback(
            runtime, values, optimizer, manifest_sha256=manifest_sha256, target_snapshot_sha256=target_snapshot_sha256
        )
        result.update(manifest, manifest_sha256=manifest_sha256)
        return runtime.receipt(0)

    try:
        recipe, _, _ = group.agree(binding)
        group.leader(
            lambda: verify_target_inventory(
                hf_path, target_inventory=target_inventory, expected_sha256=target_snapshot_sha256
            )
        )
        group.agree(load)
    except BaseException:
        # Another replica may already have copied the decoder when a peer fails.
        runtime.failed = True
        raise
    runtime._sft_draft_warm_started = True
    return result


def warm_start_sft_draft(
    path: Path,
    runtime,
    *,
    manifest_sha256: str,
    target_snapshot_sha256: str,
    audit_readback: bool = False,
    require_transfer: bool = False,
) -> dict:
    """Load an authenticated decoder into a fresh, unmodified draft."""
    decoder, optimizer = _fresh_decoder(runtime)
    path = Path(path)
    manifest, stamps = _verified_manifest(path, manifest_sha256, allow_transfer=True)
    if require_transfer and manifest["schema_version"] != 2:
        raise ValueError("Grain draft warm start requires a schema-2 decoder-only export")
    if manifest["schema_version"] == 2:
        if manifest["source"]["target_snapshot_sha256"] != _sha256(target_snapshot_sha256):
            raise ValueError("SFT draft target snapshot differs from the fresh RL target")
        expected = _decoder_tensors(decoder)
    else:
        _warm_start_source(manifest.get("source"), target_snapshot_sha256)
        expected = _legacy_warm_tensors(runtime, decoder, manifest.get("adamw_param_groups"))
    values = _validated_payload(path, manifest, stamps, expected, decoder_only=True)
    runtime.decoder.load_state_dict({name: values[f"decoder.{name}"] for name in decoder}, strict=True)
    if audit_readback:
        runtime.sft_warm_start_readback = _warm_start_readback(
            runtime,
            values,
            optimizer,
            manifest_sha256=manifest_sha256,
            target_snapshot_sha256=target_snapshot_sha256,
        )
    runtime._sft_draft_warm_started = True
    return manifest | {"manifest_sha256": manifest_sha256}
