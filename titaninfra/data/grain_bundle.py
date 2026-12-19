"""Local RecordV1 bundle codecs and exclusive directory installation."""

import ctypes
import json
import os
import stat as stat_module
import sys
from base64 import b64decode, b64encode
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.parquet as pq

from titaninfra.data.grain_cache import Media
from titaninfra.data.grain_sources import IndexedSource, _canonical, _stamp

FORMATS = ("jsonl", "parquet", "lance")


@dataclass(frozen=True, slots=True)
class Manifest:
    format: str
    source_id: str
    split: str | None
    stream_id: str
    count: int
    digest: str
    content_digest: str
    physical_digest: str
    encoding: str
    data_path: Path
    accepted: int
    written: int
    read_back: int
    excluded: int = 0
    pending: int = 0
    name: str | None = None
    tokenization: dict[str, str] | None = None


def labels(name=None, tokenization=None):
    result = {}
    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("expected nonempty dataset name")
        result["name"] = name
    if tokenization is not None:
        if not (
            isinstance(tokenization, dict)
            and tokenization.keys() == {"name"}
            and isinstance(tokenization["name"], str)
            and tokenization["name"].strip()
        ):
            raise ValueError("expected tokenization with only a nonempty name")
        result["tokenization"] = dict(tokenization)
    return result


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate bundle manifest key")
    return obj


def fingerprint(source):
    manifest = source.manifest
    for key in ("root", "digest"):
        manifest.pop(key)
    for entry in manifest.get("files", []):
        entry["path"] = Path(entry["path"]).name
    return sha256(_canonical(manifest).encode()).hexdigest()


class Assets(Media):
    """Pin only referenced flat files. Keep bytes transient, including during copies."""

    def __init__(self, root):
        if not str(root).strip() or "://" in str(root) or Path(root).is_symlink():
            raise ValueError("unsafe media root")
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("expected media directory")
        self.hashes = {}
        self.stamps = {}

    def _stamp(self, name):
        stat = (self.root / name).lstat()
        if not stat_module.S_ISREG(stat.st_mode) or stat.st_nlink != 1:
            raise ValueError("unsafe media entry")
        return _stamp(stat)

    def pin(self, name):
        if not isinstance(name, str) or not name or name in (".", "..") or any(c in name for c in "/\\:\0"):
            raise ValueError("unsafe media reference")
        if name not in self.hashes:
            self.stamps[name] = self._stamp(name)
            self.hashes[name] = sha256(self._read(name)).hexdigest()

    def verify(self):
        for name, stamp in self.stamps.items():
            if self._stamp(name) != stamp:
                raise ValueError(f"media drift: {name}")

    def copy(self, dst):
        dst.mkdir()
        for name in self.hashes:
            with (dst / name).open("xb") as out:
                out.write(self.get(name))


def references(row, index):
    if "image_refs" not in row:
        return []
    refs, positions, segments = (row.get(k) for k in ("image_refs", "image_positions", "text_segments"))
    if (
        any(k in row for k in ("images", "media", "metadata"))
        or not all(isinstance(v, list) for v in (refs, positions, segments))
        or not all(isinstance(t, str) for t in segments)
        or len(refs) != len(positions)
        or any(type(i) is not int or not 0 <= i <= len(segments) for i in positions)
        or positions != sorted(positions)
    ):
        raise ValueError(f"ordinal {index}: invalid image_refs layout")
    return refs


def snapshot(root):
    return _stamp(root.stat()), _stamp((root / "manifest.json").stat())


def metadata(root, source, fmt, encoding, report, origin):
    obj = dict(
        version=1,
        format=fmt,
        encoding=encoding,
        physical_digest=fingerprint(source),
        source_id=origin.source_id,
        split=origin.split,
        stream_id=origin.stream_id,
        count=report.count,
        digest=report.digest,
        content_digest=report.content_digest,
    )
    if origin._assets is not None:
        obj["media"] = origin._assets.hashes
    obj["checksum"] = sha256(_canonical(obj).encode()).hexdigest()
    obj.update(labels(report.name, report.tokenization))
    (root / "manifest.json").write_text(_canonical(obj), encoding="utf-8")


def read_manifest(root):
    path = root / "manifest.json"
    if path.is_symlink() or path.stat().st_size > 1 << 20:
        raise ValueError("invalid bundle manifest")
    raw = path.read_text(encoding="utf-8")
    obj = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(obj, dict):
        raise ValueError("invalid bundle manifest")
    hints = labels(obj.pop("name", None), obj.pop("tokenization", None))
    if obj.pop("checksum", None) != sha256(_canonical(obj).encode()).hexdigest():
        raise ValueError("bundle manifest checksum mismatch")
    obj.update(hints)
    fmt = obj.get("format")
    if (
        fmt not in FORMATS
        or obj.pop("version", None) != 1
        or obj.get("encoding") not in ("native", "escaped", "columns")
    ):
        raise ValueError("unsupported bundle manifest")
    return obj


def load(root):
    stamp = snapshot(root)
    obj = read_manifest(root)
    data = root / "payload" / f"data.{obj['format']}"
    files = {root / "manifest.json", data.parent}
    assets = None
    if "media" in obj:
        files.add(root / "media")
        assets = Assets(root / "media")
        expected = obj.pop("media")
        if not isinstance(expected, dict) or {p.name for p in assets.root.iterdir()} != expected.keys():
            raise ValueError("bundle media files mismatch")
        for name in expected:
            assets.pin(name)
        assets.verify()
        if assets.hashes != expected:
            raise ValueError("bundle media checksum mismatch")
    if (
        set(root.iterdir()) != files
        or data.parent.is_symlink()
        or set(data.parent.iterdir()) != {data}
        or data.is_symlink()
    ):
        raise ValueError("invalid bundle files")
    source = IndexedSource(data, _record_refs=True)
    if fingerprint(source) != obj["physical_digest"] or len(source) != obj["count"] or snapshot(root) != stamp:
        raise ValueError("bundle physical snapshot or count mismatch")
    return source, obj, stamp, assets


def _map(value, decode=False):
    if isinstance(value, dict):
        return {k: _map(v, decode) for k, v in value.items()}
    if isinstance(value, list):
        return [_map(v, decode) for v in value]
    if isinstance(value, bytes):
        return "~b" + b64encode(value).decode("ascii")
    if isinstance(value, str) and value.startswith("~"):
        if not decode:
            return "~" + value
        if value.startswith("~b"):
            return b64decode(value[2:], validate=True)
        if not value.startswith("~~"):
            raise ValueError("invalid escaped value")
        return value[1:]
    return value


def decode(row, encoding):
    if encoding == "columns":
        row = dict(zip(row["keys"], [json.loads(s) for s in row["values"]], strict=True))
    return row if encoding == "native" else _map(row, True)


def _type(value):
    if isinstance(value, dict):
        if not value:
            raise ValueError("empty struct")
        return pa.struct([(k, _type(v)) for k, v in value.items()])
    if isinstance(value, list):
        if not value:
            raise ValueError("empty list")
        return pa.list_(_type(value[0]))
    if value is None:
        raise ValueError("null")
    return pa.scalar(value).type


def choose(batches, fmt, difference):
    schema = None
    encoding = "native"
    for batch in batches():
        for r in batch:
            if fmt == "jsonl":
                if _map(r.payload) != r.payload:
                    encoding = "escaped"
            elif encoding == "native":
                try:
                    if schema is None:
                        schema = pa.schema(_type(r.payload))
                    restored = pa.RecordBatch.from_pylist([r.payload], schema=schema).to_pylist()[0]
                    if difference(r.payload, restored):
                        encoding = "columns"
                except (ValueError, TypeError, OverflowError, pa.ArrowException):
                    encoding = "columns"
    if encoding == "columns":
        schema = pa.schema([("keys", pa.list_(pa.string())), ("values", pa.list_(pa.string()))])
    return encoding, schema


def _dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def emit(batches, path, fmt, encoding, schema):
    count = 0
    if fmt == "jsonl":
        with path.open("xb") as out:
            for batch in batches():
                for r in batch:
                    out.write((_dump(r.payload if encoding == "native" else _map(r.payload)) + "\n").encode())
                    count += 1
    else:

        def chunks():
            nonlocal count
            for batch in batches():
                rows = [r.payload for r in batch]
                if encoding == "columns":
                    rows = [dict(keys=list(row), values=[_dump(_map(v)) for v in row.values()]) for row in rows]
                count += len(rows)
                yield pa.RecordBatch.from_pylist(rows, schema=schema)

        if fmt == "parquet":
            with pq.ParquetWriter(path, schema) as writer:
                for chunk in chunks():
                    writer.write_batch(chunk)
        else:
            lance.write_dataset(pa.RecordBatchReader.from_batches(schema, chunks()), str(path))
    return count


def install(stage, dst):
    libc = ctypes.CDLL(None, use_errno=True)
    a, b = os.fsencode(stage), os.fsencode(dst)
    if sys.platform == "linux":
        status = libc.renameat2(-100, a, -100, b, 1)
    elif sys.platform == "darwin":
        status = libc.renamex_np(a, b, 4)
    else:
        raise NotImplementedError("exclusive directory rename requires Linux or macOS")
    if status:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), dst)
