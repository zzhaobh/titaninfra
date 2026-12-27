"""Validate a complete, unmodified Torch 2.16 CUDA FlexAttention selector file.

The caller checks the trusted manifest, digest and workload compatibility.
A system hash selects a native filename, not a substitute for those checks.
Keep the original keys so Inductor still checks the local system and all choices.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping

_SELECTOR = re.compile(r"inductor/cache/[0-9a-f]{64}")
_POLICY = re.compile(r"(?:eager|cudagraph_(?:auto|required):cudagraph_unroll=[1-9][0-9]*)(?:_[0-9]+)?")
_PRECISION = re.compile(r"cuda:(?:none|ieee|tf32),mkldnn:(?:none|ieee|tf32|bf16)")
_LAYOUT = re.compile(r"'cuda', 'torch\.(?:bfloat16|float16|float32|int32|int64|bool)'(?:, [0-9]+)+")
_CHOICES = {op: re.compile(rf"triton_{op}-c[a-z2-7]{{51}}") for op in ("flex_attention", "flex_attention_backward")}


def is_selector(relative: str) -> bool:
    return _SELECTOR.fullmatch(relative) is not None


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate selector field")
    return result


def _check_system(system: dict, relative: str, compatibility: Mapping[str, str]) -> None:
    # CacheBase.get_system uses SYSTEM_CACHE_KEY_STRATEGY.key_from_json with default separators.
    if not isinstance(system, dict) or system.keys() != {"version", "device", "hash"}:
        raise ValueError("invalid selector system")
    version = system["version"]
    if not isinstance(version, dict) or version.keys() != {"triton", "cuda"}:
        raise ValueError("invalid selector version")
    native = {"version": version, "device": system["device"]}
    digest = hashlib.sha256(json.dumps(native, sort_keys=True).encode()).hexdigest()
    if system["hash"] != digest or relative != f"inductor/cache/{digest}":
        raise ValueError("selector system hash mismatch")
    # Triton's triton_key concatenates its version directly with a list of source digests.
    triton = re.escape(compatibility["triton"])
    if (
        system["device"] != {"name": compatibility["gpu"]}
        or version["cuda"] != ".".join(compatibility["cuda"].split(".")[:2])
        or not isinstance(version["triton"], str)
        or not re.fullmatch(triton + r"[0-9a-f]{64}(?:-[0-9a-f]{64})*", version["triton"])
    ):
        raise ValueError("selector hardware or runtime mismatch")


def _check_layout(key: str) -> None:
    # AlgorithmSelectorCache.key_of emits (device, dtype, *sizes, *strides, offset).
    # Check the serialized shape without interpreting arbitrary Python expressions.
    layouts, _, policy = key.partition(":benchmark_policy=")
    if not _POLICY.fullmatch(policy) or not layouts.startswith("[(") or not layouts.endswith(")]"):
        raise ValueError("invalid selector inputs or benchmark policy")
    for row in layouts[2:-2].split("), ("):
        if not _LAYOUT.fullmatch(row) or row.count(", ") % 2:
            raise ValueError("invalid selector tensor layout")


def _entries(value: object) -> dict:
    if not isinstance(value, dict) or not value:
        raise ValueError("missing selector entries")
    return value


def validate_selector_payload(relative: str, data: bytes, compatibility: Mapping[str, str]) -> bytes:
    """Reject empty, mixed or incompatible tables without dropping or rewriting any entries."""
    if not is_selector(relative):
        raise ValueError("invalid selector path")
    try:
        table = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
        if not isinstance(table, dict) or table.keys() != {"system", "cache"}:
            raise ValueError("invalid selector table")
        _check_system(table["system"], relative, compatibility)
    except (KeyError, RecursionError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid selector payload or compatibility") from exc
    for op, inputs in _entries(table["cache"]).items():
        if op not in _CHOICES:
            raise ValueError("unsupported selector operation")
        for layout, precisions in _entries(inputs).items():
            _check_layout(layout)
            for precision, choices in _entries(precisions).items():
                if not _PRECISION.fullmatch(precision):
                    raise ValueError("invalid selector precision")
                for choice, elapsed in _entries(choices).items():
                    if not _CHOICES[op].fullmatch(choice):
                        raise ValueError("invalid selector candidate")
                    if type(elapsed) not in (float, int) or not 0 < elapsed < math.inf:
                        raise ValueError("invalid selector timing")
    return data
