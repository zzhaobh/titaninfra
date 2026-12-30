"""Stream native Mini HF policy tensors into the NVIDIA vLLM layout."""

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from titaninfra.rl.weights.inkling import serving_tensors
from titaninfra.rl.weights.inkling_readback import _index, _sha_file
from titaninfra.utils.checkpoint_hash import tensor_digest as tensor_digest

CONFIG_ENV = "TITANINFRA_INKLING2_ACTION_SERVER_CONFIG"
SOURCE_ENV = "TITANINFRA_INKLING2_ACTION_SERVER_SOURCE"
ACTION_ID = 200007
ACTION_PARAMETERS = {
    "model.language_model.embed_tokens.weight": "model.embed_tokens.weight",
    "lm_head.weight": "lm_head.weight",
}

_VISION_PREFIXES = {
    "embeddings.": "backbone.embeddings.",
    "pre_layernorm.": "backbone.ln_pre.",
    "merger.linear_1.": "proj_in.",
    "merger.linear_2.": "proj_out.",
}
_VISION_LAYER = {
    "layernorm_before.": "ln_1.",
    "layernorm_after.": "ln_2.",
    "mlp.fc1.": "mlp.c_fc.",
    "mlp.fc2.": "mlp.c_proj.",
    "lambda_1": "ls_1.gamma",
    "lambda_2": "ls_2.gamma",
}


def vision_storage_name(name):
    """Invert the rename-only vision entries of Transformers' inkling2 conversion."""
    key = name.removeprefix("model.vision_tower.")
    if key == "embeddings.position_embedding.weight":
        raw = "backbone.embeddings.position_embedding"
    elif match := re.fullmatch(r"layers\.(\d+)\.(.+)", key):
        index, suffix = match.groups()
        for old, new in _VISION_LAYER.items():
            if suffix == old or (old.endswith(".") and suffix.startswith(old)):
                suffix = new + suffix[len(old) :]
                break
        raw = f"backbone.layers.{index}.{suffix}"
    else:
        raw = next(
            (new + key[len(old) :] for old, new in _VISION_PREFIXES.items() if key.startswith(old)),
            None,
        )
        if raw is None:
            raise ValueError(f"unknown native Inkling vision tensor: {name}")
    return "model.visual." + raw


def compact_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class VerifiedShardStream:
    """Yield the exact controller-verified local views once, without hashing all shards per TP1 replica."""

    def __init__(self, root: Path, tensors: dict[str, dict]):
        self.root = root
        self.tensors = tensors
        self.current = None

    def __iter__(self) -> Iterator[tuple[str, Any]]:
        from safetensors import safe_open

        index, _ = _index(self.root)
        if index.keys() != self.tensors.keys():
            raise ValueError("Mini Base stream and verified inventory disagree")
        groups = defaultdict(set)
        for name, shard in index.items():
            groups[shard].add(name)
        for shard, expected in sorted(groups.items()):
            with safe_open(self.root / shard, framework="pt", device="cpu") as file:
                if set(file.keys()) != expected:
                    raise ValueError(f"Unexpected Mini Base shard members in {shard}")
                for key in sorted(expected):
                    value = file.get_tensor(key)
                    self.current = (key, value)
                    try:
                        yield self.current
                    finally:
                        self.current = None

    def digest(self, name: str, value: Any) -> str:
        item = self.tensors[name]
        if (
            self.current is None
            or self.current[0] != name
            or self.current[1] is not value
            or str(value.dtype) != item["dtype"]
            or list(value.shape) != item["shape"]
        ):
            raise ValueError(f"Unexpected Mini Base stream tensor {name}")
        return item["sha256"]


class InputAudit:
    """Bind the actual yielded tensor stream to a complete on-disk HF index."""

    def __init__(self, path):
        self.stream = path if isinstance(path, VerifiedShardStream) else None
        self.index, self.index_sha256 = _index(self.stream.root if self.stream else path)
        self.tensors = {}

    def add(self, key, tensor):
        import torch

        if key not in self.index or key in self.tensors:
            raise ValueError(f"unexpected or duplicate native Inkling startup tensor: {key}")
        if tensor.dtype not in {torch.bfloat16, torch.float32, torch.float16}:
            raise ValueError(f"unexpected dtype for native Inkling startup tensor {key}: {tensor.dtype}")
        digest = self.stream.digest(key, tensor) if self.stream else tensor_digest(tensor)
        self.tensors[key] = [str(tensor.dtype), list(tensor.shape), digest]

    def finish(self):
        if missing := self.index.keys() - self.tensors.keys():
            raise ValueError(f"missing native Inkling startup tensor: {min(missing)}")
        return {
            "index_sha256": self.index_sha256,
            "input_sha256": compact_digest(self.tensors),
            "input_tensors": len(self.tensors),
        }


def adapt_startup(weights, audit):
    emitted = set()
    for key, tensor in weights:
        audit.add(key, tensor)
        if key.startswith("model.vision_tower."):
            mapped = {vision_storage_name(key): tensor}
        else:
            mapped = serving_tensors({key: tensor})
        if duplicate := emitted & mapped.keys():
            raise ValueError(f"duplicate mapped native Inkling startup tensor: {min(duplicate)}")
        emitted.update(mapped)
        yield from mapped.items()


def reference_audit(path):
    from safetensors import safe_open

    audit = InputAudit(path)
    by_shard = {}
    for key, shard in audit.index.items():
        by_shard.setdefault(shard, set()).add(key)
    rows = {}
    for name, expected in sorted(by_shard.items()):
        with safe_open(Path(path) / name, framework="pt", device="cpu") as shard:
            if set(shard.keys()) != expected:
                raise ValueError(f"Inkling startup shard inventory differs: {name}")
            for key in sorted(expected):
                tensor = shard.get_tensor(key)
                audit.add(key, tensor)
                if key in ACTION_PARAMETERS:
                    rows[key] = tensor[ACTION_ID].clone()
    if rows.keys() != ACTION_PARAMETERS.keys():
        raise ValueError("missing native Inkling action rows")
    return audit.finish(), rows


def source_identity(path):
    return {
        "source": str(path),
        "tokenizer_sha256": _sha_file(path / "tokenizer.json"),
        "vocab_override_sha256": _sha_file(path / "vocab_override.json"),
        "config_sha256": _sha_file(path / "config.json"),
    }
