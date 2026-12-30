"""Snapshot-local byte ranges for strict, read-only JSONL."""

import json
import math
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from struct import Struct

_OFFSET = Struct("<Q")
_MAX_LINE = 16 << 20


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _number(token):
    value = float(token)
    if not math.isfinite(value) or Decimal(str(value)) != Decimal(token):
        raise ValueError("non-finite or lossy number")
    return value


def decode(raw, path, line, offset):
    try:
        if len(raw) > _MAX_LINE:
            raise ValueError("line exceeds 16 MiB")
        row = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_float=_number, parse_constant=_number)
        if not isinstance(row, dict):
            raise ValueError("expected a JSON object")
        if b"\\u" in raw:
            json.dumps(row, ensure_ascii=False).encode("utf-8")
        return row
    except (ValueError, RecursionError, InvalidOperation) as exc:
        raise ValueError(f"{path}: line {line}, offset {offset}: {exc}") from exc


def _kinds(value):
    if isinstance(value, str):
        return {"text", "id", "messages", "system", "tools", "thinking_intent", "loss_config"}
    if value is None:
        return {"id", "system", "tools", "thinking_intent", "loss_config"}
    if type(value) is int:
        return {"id"}
    if isinstance(value, dict):
        return {"thinking_intent", "loss_config"}
    if isinstance(value, list) and all(isinstance(item, dict) for item in value):
        if all(isinstance(item.get("role"), str) for item in value):
            return {"messages", "tools"}
        return {"tools"}
    return set()


def index(handle, path, schema, *, on_row: Callable[[dict], None] | None = None):
    digest = sha256()
    offsets = bytearray(_OFFSET.pack(0))
    size = 0
    while raw := handle.readline(_MAX_LINE + 1):
        line = len(offsets) // _OFFSET.size
        row = decode(raw, path, line, size)
        if on_row is not None:
            on_row(row)
        for name, value in row.items():
            if name not in schema:
                if len(schema) >= 65536:
                    raise ValueError(f"{path}: line {line}, offset {size}: too many fields")
                schema[name] = _kinds(value)
            else:
                schema[name].intersection_update(_kinds(value))
        digest.update(raw)
        size += len(raw)
        offsets.extend(_OFFSET.pack(size))
    entry = dict(
        path=str(path),
        sha256=digest.hexdigest(),
        size=size,
        rows=len(offsets) // _OFFSET.size - 1,
        offsets_sha256=sha256(offsets).hexdigest(),
    )
    return bytes(offsets), entry


def bounds(offsets, index):
    return _OFFSET.unpack_from(offsets, index * 8)[0], _OFFSET.unpack_from(offsets, (index + 1) * 8)[0]
