"""Strict record normalization and verified RecordV1 publication for local recipes."""

import json
import re
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from titaninfra.data.grain_records import read, write


def read_jsonl(path, stream_id):
    try:
        return read(path, format="jsonl", stream_id=stream_id)
    except ValueError as exc:
        match = re.search(r": line (\d+), offset \d+: (.*)", str(exc))
        if not match:
            raise ValueError(f"{stream_id}: invalid JSONL source") from None
        reason = (
            match[2]
            if match[2]
            in ("line exceeds 16 MiB", "non-finite or lossy number", "expected a JSON object", "too many fields")
            else "invalid JSONL record"
        )
        raise ValueError(f"{stream_id} ordinal {int(match[1]) - 1}: {reason}") from None


def prepare_records(src, dst, stream_id, version, normalize, *, indexed=False):
    if not indexed and (not src.is_file() or src.suffix != ".jsonl"):
        raise ValueError("expected an input JSONL file")
    if dst.exists() or dst.is_symlink() or dst.suffix not in (".jsonl", ".parquet", ".lance"):
        raise ValueError("expected a new .jsonl, .parquet or .lance directory")
    if dst.resolve().is_relative_to(src.resolve()):
        raise ValueError("destination overlaps source")
    if not indexed or (src.is_file() and src.suffix == ".jsonl"):
        source = read_jsonl(src, stream_id)
    else:
        source = read(src)
    excluded = 0
    origin = sha256(version.encode() + b"\0" + source.source_id.encode()).hexdigest()
    counts = Counter()
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".normalize-") as tmp:
        path = Path(tmp) / "normalized.jsonl"
        with path.open("w", encoding="utf-8") as out:
            for row in source:
                try:
                    payload = normalize(row.payload, counts)
                except ValueError as exc:
                    raise ValueError(f"{stream_id} ordinal {row.ordinal}: {exc}") from None
                if isinstance(payload, tuple):
                    _, reason = payload
                    print(f"{stream_id} ordinal {row.ordinal}: {reason}", file=sys.stderr)
                    excluded += 1
                    continue
                try:
                    out.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
                except (ValueError, TypeError, OverflowError):
                    raise ValueError(f"{stream_id} ordinal {row.ordinal}: unsupported non-JSON field") from None
        if len(source) == excluded:
            raise ValueError(f"{stream_id}: no accepted records")
        normalized = read_jsonl(path, stream_id)
        manifest = write(replace(normalized, _origin=origin), dst)
    return dict(
        counts,
        count=len(source),
        excluded=excluded + manifest.excluded,
        pending=manifest.pending,
        stream_id=stream_id,
        accepted=manifest.accepted,
        written=manifest.written,
        read_back=manifest.read_back,
    )
