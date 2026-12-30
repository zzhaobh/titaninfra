"""Typed RecordV1 fingerprints and ordered comparisons over local Grain snapshots."""

import json
import math
import re
import shutil
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import zip_longest
from pathlib import Path
from typing import TYPE_CHECKING

from titaninfra.data import grain_bundle as bundle
from titaninfra.data.budget import DEFAULT_RECORD_WINDOW_BYTES
from titaninfra.data.grain_bundle import Manifest
from titaninfra.data.grain_index import IndexSession
from titaninfra.data.grain_sources import MAX_WINDOW, IndexedSource, _local_path

if TYPE_CHECKING:
    from titaninfra.config import StreamConfig

_DEFAULT_BYTES = DEFAULT_RECORD_WINDOW_BYTES
_MAX_INDEX_DIGEST_BYTES = 1 << 20
_DIGEST_SIZE = sha256().digest_size


def _feed(h, value, path):
    kind = type(value)
    if value is None:
        h.update(b"n")
    elif kind is bool:
        h.update(b"t" if value else b"f")
    elif kind is float and math.isfinite(value):
        h.update(b"d" + struct.pack(">d", value))
    elif kind in (str, bytes, int):
        if kind is int:
            tag, raw = b"i", value.to_bytes(value.bit_length() // 8 + 1, "big", signed=True)
        elif kind is str:
            tag, raw = b"s", value.encode("utf-8")
        else:
            tag, raw = b"b", value
        h.update(tag + struct.pack(">Q", len(raw)))
        h.update(raw)
    elif kind in (list, dict):
        h.update((b"l" if kind is list else b"m") + struct.pack(">Q", len(value)))
        if kind is list:
            for i, item in enumerate(value):
                _feed(h, item, f"{path}[{i}]")
        else:
            for key, item in value.items():
                if type(key) is not str:
                    raise ValueError(f"{path}: expected string key")
                _feed(h, key, path)
                _feed(h, item, f"{path}[{key!r}]")
    else:
        raise ValueError(f"{path}: unsupported or nonfinite {kind.__name__}")


def _payload_hash(payload: dict, path: str) -> bytes:
    h = sha256(b"RecordV1/payload")
    _feed(h, payload, path)
    return h.digest()


def _record_hash(source_id: str, ordinal: int, split: str | None, stream_id: str, content_digest: str) -> bytes:
    h = sha256(b"RecordV1/record")
    _feed(h, [source_id, ordinal, split, stream_id, content_digest], "identity")
    return h.digest()


@dataclass(frozen=True, slots=True)
class RecordV1:
    source_id: str
    ordinal: int
    split: str | None
    stream_id: str
    payload: dict = field(repr=False)

    @property
    def content_digest(self) -> str:
        return _payload_hash(self.payload, f"{self.source_id} ordinal {self.ordinal} payload").hex()

    @property
    def digest(self) -> str:
        return _record_hash(self.source_id, self.ordinal, self.split, self.stream_id, self.content_digest).hex()


@dataclass(frozen=True, slots=True)
class Records:
    _source: IndexedSource
    format: str
    split: str | None
    stream_id: str

    _manifest: dict | None = None
    _stamp: tuple | None = None
    _assets: bundle.Assets | None = None
    _origin: str | None = None
    name: str | None = None
    tokenization: dict[str, str] | None = None

    @property
    def source_id(self):
        return self._origin or self._source.digest

    def _verify(self):
        if self._assets is not None:
            self._assets.verify()
        if self._manifest is not None and bundle.snapshot(Path(self._source._root).parent.parent) != self._stamp:
            raise ValueError("bundle manifest drift")

    def __len__(self):
        return len(self._source)

    def __getitem__(self, index) -> RecordV1:
        return self.take([index])[0]

    def take(self, indices, *, max_bytes=_DEFAULT_BYTES) -> list[RecordV1]:
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("expected a positive byte budget")
        rows = self._source.take(indices, max_bytes=max_bytes)
        records = []
        for row, index in zip(rows, indices, strict=True):
            if row.index != index or row.digest != self._source.digest:
                raise ValueError(f"{self.source_id} ordinal {index}: source identity mismatch")
            payload = row.data if self._manifest is None else bundle.decode(row.data, self._manifest["encoding"])
            if "image_refs" in payload:
                if self._assets is None:
                    raise ValueError(f"ordinal {index}: image_refs requires media_root")
                refs = bundle.references(payload, index)
                images = []
                for name in refs:
                    if not isinstance(name, str) or name not in self._assets.stamps:
                        raise ValueError(f"ordinal {index}: unpinned image_refs")
                    max_bytes -= self._assets.stamps[name][-1]
                    if max_bytes < 0:
                        raise ValueError(f"ordinal {index}: media budget exceeded")
                    images.append(self._assets.get(name))
                payload["images"] = images
            record = RecordV1(self.source_id, row.index, self.split, self.stream_id, payload)
            _ = record.content_digest
            records.append(record)
        self._verify()
        return records

    def batches(self, batch_size=32, *, max_bytes=_DEFAULT_BYTES):
        if type(batch_size) is not int or not 1 <= batch_size <= MAX_WINDOW:
            raise ValueError(f"expected batch_size in [1, {MAX_WINDOW}]")
        for start in range(0, len(self), batch_size):
            yield self.take(range(start, min(start + batch_size, len(self))), max_bytes=max_bytes)
        self._source._verify_snapshot()

    def __iter__(self):
        for batch in self.batches():
            yield from batch


def bundle_root(src: str | Path) -> Path | None:
    """Resolve a training source supplied as a bundle or its exact data path.

    The inspection API can still open the physical payload independently.
    Training always needs the logical identity and decoding from the manifest.
    The indexed reader checks the full snapshot when opening the bundle.
    """
    path = _local_path(src)
    root = path.parent.parent
    if path.parent.name != "payload" or not (root / "manifest.json").is_file():
        return path.resolve() if (path / "manifest.json").is_file() else None
    manifest = bundle.read_manifest(root)
    if path.name != f"data.{manifest['format']}" or path.is_symlink() or path.parent.is_symlink():
        raise ValueError("training payload path conflicts with bundle manifest")
    return root.resolve()


def read_bundle(root: Path, *, stream_id, split, format=None, hints=None, index: IndexSession | None = None) -> Records:
    """Open a bundle with the same manifest checks for inspection and indexed workers."""
    source, obj, stamp, assets = bundle.load(root, index=index)
    if any(
        x is not None and x != obj[k] for x, k in [(split, "split"), (stream_id, "stream_id"), (format, "format")]
    ):
        raise ValueError("format, split or stream_id conflicts with bundle")
    inherited = bundle.labels(obj.get("name"), obj.get("tokenization"))
    return Records(
        source,
        obj["format"],
        obj["split"],
        obj["stream_id"],
        obj,
        stamp,
        assets,
        obj["source_id"],
        **(inherited | (hints or {})),
    )


def read(src, format=None, *, split=None, stream_id=None, media_root=None, name=None, tokenization=None) -> Records:
    """Freeze the initial identity from the complete, unprojected local source."""
    hints = bundle.labels(name, tokenization)
    root = Path(src).resolve()
    if (root / "manifest.json").is_file():
        if media_root is not None:
            raise ValueError("bundle media_root is fixed")
        return read_bundle(root, stream_id=stream_id, split=split, format=format, hints=hints)
    if stream_id is None:
        stream_id = "default"
    if not isinstance(stream_id, str) or not stream_id.strip():
        raise ValueError("expected a nonempty stream_id")
    source = IndexedSource(src, split=split, _record_refs=True)
    actual = "jsonl" if source._json is not None else "lance" if source._version is not None else "parquet"
    if format is not None and format != actual:
        raise ValueError(f"expected format {format!r}, found {actual}")
    if "image_refs" not in source._fields:
        if media_root is not None:
            raise ValueError("media_root requires image_refs")
        return Records(source, actual, split, stream_id, **hints)
    if media_root is None:
        raise ValueError("image_refs requires explicit media_root")
    assets = bundle.Assets(media_root)
    for i in range(len(source)):
        for name in bundle.references(source.take([i], max_bytes=_DEFAULT_BYTES)[0].data, i):
            assets.pin(name)
    assets.verify()
    h = sha256(b"RecordV1/media")
    _feed(h, [source.digest, str(assets.root), assets.hashes], "media")
    return Records(source, actual, split, stream_id, _assets=assets, _origin=h.hexdigest(), **hints)


@dataclass(frozen=True, slots=True)
class Report:
    count: int
    content_digest: str
    digest: str
    baseline_count: int | None = None
    same_content: bool | None = None
    same_identity: bool | None = None
    ordinal: int | None = None
    field: str | None = None
    name: str | None = None
    tokenization: dict[str, str] | None = None
    stats: dict | None = None


def _message_images(value, stats):
    if isinstance(value, str):
        try:
            value = json.loads(value, object_pairs_hook=bundle._unique)
        except (ValueError, RecursionError):
            raise ValueError("invalid messages JSON") from None
    if not isinstance(value, list) or not value:
        raise ValueError("messages must be a nonempty list")
    images = 0
    for i, msg in enumerate(value):
        role = msg.get("role") if isinstance(msg, dict) else None
        if not isinstance(role, str) or role not in (
            "user",
            "assistant",
            "tool",
            "system",
            "developer",
            "reminder",
            "latest_reminder",
            "function",
        ):
            raise ValueError(f"messages[{i}] invalid role")
        stats["messages"] += 1
        stats["roles"][role] = stats["roles"].get(role, 0) + 1
        stats["user_turns"] += role == "user"
        parts = msg.get("blocks")
        if parts is not None and msg.get("content") is not None:
            raise ValueError(f"messages[{i}] ambiguous blocks/content")
        if parts is None:
            parts = msg.get("content")
            if isinstance(parts, str) or (parts is None and msg.get("tool_calls")):
                continue
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"messages[{i}] invalid blocks/content")
        for j, part in enumerate(parts):
            kind = part.get("type") if isinstance(part, dict) else None
            loc = f"messages[{i}] block[{j}]"
            if not isinstance(kind, str) or not kind:
                raise ValueError(f"{loc} missing type")
            if kind in ("text", "input_text", "action") and not isinstance(part.get("text"), str):
                raise ValueError(f"{loc} invalid text")
            if kind in ("image", "image_url", "input_image"):
                source = part.get("source") or part.get("image_url") or part.get("image")
                if isinstance(source, dict):
                    source = source.get("data") or source.get("url")
                if not isinstance(source, (bytes, str)) or not source:
                    raise ValueError(f"{loc} missing image source")
                images += 1
    return images


def _count_row(row, stats):
    data = row.payload
    text = data.get("text") is not None
    chat = data.get("messages") is not None
    images = data.get("images")
    try:
        if text and not isinstance(data["text"], str):
            raise ValueError("invalid text")
        count = _message_images(data["messages"], stats) if chat else 0
        if images is not None:
            if not isinstance(images, list) or any(not isinstance(x, (str, bytes)) or not x for x in images):
                raise ValueError("invalid images")
            if count:
                raise ValueError("ambiguous inline and top-level images")
            count = len(images)
        if data.get("image_positions") is not None or data.get("text_segments") is not None:
            pos, segments = data.get("image_positions"), data.get("text_segments")
            if (
                not isinstance(segments, list)
                or not all(isinstance(x, str) for x in segments)
                or not isinstance(pos, list)
                or len(pos) != count
                or images is None
                or any(type(x) is not int or not 0 <= x <= len(segments) for x in pos)
                or pos != sorted(pos)
            ):
                raise ValueError("invalid image_positions/text_segments")
    except ValueError as exc:
        raise ValueError(f"{row.stream_id} ordinal {row.ordinal}: {exc}") from None
    stats["message_rows"] += chat
    stats["text_rows"] += text and not chat and not count
    stats["other_rows"] += not text and not chat and not count
    stats["image_rows"] += bool(count)
    stats["images"] += count


def _difference(a, b, path="payload"):
    if type(a) is not type(b):
        return path
    if isinstance(a, dict):
        for x, y in zip_longest(a, b):
            if x != y:
                return f"{path}[{(y if y is not None else x)!r}]"
            if diff := _difference(a[x], b[y], f"{path}[{x!r}]"):
                return diff
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            if diff := _difference(x, y, f"{path}[{i}]"):
                return diff
        if len(a) != len(b):
            return f"{path}[{min(len(a), len(b))}]"
    elif a != b or (type(a) is float and a.hex() != b.hex()):
        return path
    return None


def _sequence_hash(view: Records):
    logical = sha256(b"RecordV1/sequence")
    _feed(logical, [view.source_id, view.split, view.stream_id], "origin")
    return logical


def _indexed_report(view: Records, hashes: bytearray) -> Report:
    """Bind the ordered payload hashes after the physical source ID becomes known."""
    content = sha256(b"RecordV1/contents")
    content.update(hashes)
    logical = _sequence_hash(view)
    for ordinal, (raw,) in enumerate(struct.iter_unpack(f"{_DIGEST_SIZE}s", hashes)):
        logical.update(_record_hash(view.source_id, ordinal, view.split, view.stream_id, raw.hex()))
    return Report(len(view), content.hexdigest(), logical.hexdigest())


def open_raw_source(config: "StreamConfig", *, index: IndexSession | None = None) -> IndexedSource:
    """Collect bounded, transient hashes only while building a cold JSONL index."""
    hashes = bytearray()

    def observe(row: dict) -> None:
        if len(hashes) + _DIGEST_SIZE <= _MAX_INDEX_DIGEST_BYTES:
            hashes.extend(_payload_hash(row, "JSONL payload"))

    capture = observe if index is not None and index.directory is not None else None
    source = IndexedSource.from_stream(config, index=index, _on_jsonl_row=capture)
    fmt = "jsonl" if source._json is not None else "lance" if source._version is not None else "parquet"
    view = Records(source, fmt, config.split, config.resolve_stream_id())
    # A cache hit, a partial audit, media references or a projection requires
    # ordinary RecordV1 decoding if the logical cache also misses.
    complete = (
        fmt == "jsonl" and len(view) > 0 and len(hashes) == len(view) * _DIGEST_SIZE
        and source._projection == source._fields and "image_refs" not in source._fields
    )
    if not complete:
        hashes.clear()
    source.logical = logical_digest(view, index=index, _indexed=hashes or None)
    return source


def logical_digest(view: Records, *, index: IndexSession | None = None, _indexed: bytearray | None = None) -> str:
    """Reuse a RecordV1 audit only after the underlying reader verified its physical snapshot."""
    if index is None or index.directory is None:
        return inspect(view).digest
    try:
        arrow_version = version("pyarrow")
        lance_version = version("pylance") if view.format == "lance" else None
    except PackageNotFoundError:
        return inspect(view).digest
    manifest = view._manifest
    source = view._source
    # The logical sequence depends on decoding and origin, but never on
    # packing, the tokenizer, or an experiment's draw order.
    identity = (
        source.digest,
        source._columns,
        view.format,
        view.source_id,
        view.split,
        view.stream_id,
        manifest["encoding"] if manifest is not None else None,
        view._assets.hashes if view._assets is not None else None,
        sys.version_info[:2],
        sys.get_int_max_str_digits(),
        arrow_version,
        lance_version,
        _DEFAULT_BYTES,
    )
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def audit():
        result = inspect(view) if _indexed is None else _indexed_report(view, _indexed)
        return dict(count=result.count, digest=result.digest, content_digest=result.content_digest)

    def valid(result):
        return (
            type(result.get("count")) is int
            and result["count"] == len(view)
            and all(
                isinstance(result.get(k), str) and re.fullmatch("[0-9a-f]{64}", result[k])
                for k in ("digest", "content_digest")
            )
        )

    result = index.cached_json("logical-v1", key, audit, valid=valid)
    if manifest is not None and any(result[k] != manifest[k] for k in ("digest", "content_digest")):
        raise ValueError("bundle logical digest mismatch")
    view._verify()
    source._verify_snapshot()
    return result["digest"]


def inspect(
    src,
    format=None,
    baseline=None,
    *,
    split=None,
    stream_id=None,
    name=None,
    tokenization=None,
    media_root=None,
    baseline_media_root=None,
    batch_size=32,
    max_bytes=_DEFAULT_BYTES,
    stats: bool = False,
) -> Report:
    """Compare in order. Payload/count differences take priority over origin differences."""
    if baseline_media_root is not None and (baseline is None or isinstance(baseline, Records)):
        raise ValueError("baseline_media_root requires raw baseline")
    if isinstance(src, Records):
        if media_root is not None:
            raise ValueError("view media_root is fixed")
        if (
            (format is not None and format != src.format)
            or (split is not None and split != src.split)
            or (stream_id is not None and stream_id != src.stream_id)
        ):
            raise ValueError("format, split or stream_id conflicts with view")
        view = src
    else:
        view = read(src, format, split=split, stream_id=stream_id, media_root=media_root)
    if baseline is not None and not isinstance(baseline, Records):
        baseline = read(baseline, split=split, stream_id=view.stream_id, media_root=baseline_media_root)
    content = sha256(b"RecordV1/contents")
    logical = _sequence_hash(view)
    origin = None
    mismatch = None
    if baseline is not None:
        origin = next(
            (k for k in ("source_id", "split", "stream_id") if getattr(view, k) != getattr(baseline, k)), None
        )

    summary = (
        dict(text_rows=0, message_rows=0, messages=0, roles={}, user_turns=0, image_rows=0, images=0, other_rows=0)
        if stats
        else None
    )

    def scan(records):
        if records is not None:
            for batch in records.batches(batch_size, max_bytes=max_bytes):
                yield from batch

    for i, (row, ref) in enumerate(zip_longest(scan(view), scan(baseline))):
        if row is not None:
            if summary is not None:
                _count_row(row, summary)
            content.update(bytes.fromhex(row.content_digest))
            logical.update(bytes.fromhex(row.digest))
        if baseline is not None and mismatch is None:
            if row is None or ref is None:
                mismatch = (i, "count")
            elif diff := _difference(row.payload, ref.payload):
                mismatch = (i, diff)
    result = len(view), content.hexdigest(), logical.hexdigest()
    if view._manifest and (result[1] != view._manifest["content_digest"] or result[2] != view._manifest["digest"]):
        raise ValueError("bundle logical digest mismatch")
    hints = bundle.labels(view.name, view.tokenization) | bundle.labels(name, tokenization)
    if summary is not None:
        hints["stats"] = summary
    if baseline is None:
        return Report(*result, **hints)
    ordinal, field_name = mismatch or ((0, origin) if origin else (None, None))
    return Report(
        *result, len(baseline), mismatch is None, mismatch is None and origin is None, ordinal, field_name, **hints
    )


def write(
    records, dst, format=None, *, name=None, tokenization=None, batch_size=32, max_bytes=_DEFAULT_BYTES
) -> Manifest:
    """Install a new local bundle after a full independent ordered read-back."""
    if type(records) is not Records:
        raise TypeError("expected complete Records from read()")
    if set(records._source._columns) != records._source._fields:
        raise ValueError("expected complete source columns")
    if "://" in str(dst):
        raise ValueError("expected local destination")
    target = Path(dst)
    if target.is_symlink() or target.exists():
        raise FileExistsError(target)
    target = target.resolve()
    suffix = target.suffix[1:]
    fmt = format if format is not None else suffix
    if fmt not in bundle.FORMATS or (suffix and suffix != fmt):
        raise ValueError("ambiguous or conflicting destination format")
    root = Path(records._source._root)
    if records._manifest:
        root = root.parent.parent
    if records._assets and target.is_relative_to(records._assets.root):
        raise ValueError("destination overlaps media root")
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError("destination overlaps source")
    if not len(records):
        raise ValueError("empty source")

    def batches():
        for batch in records.batches(batch_size, max_bytes=max_bytes):
            for row in batch:
                if "image_refs" in row.payload:
                    row.payload.pop("images")
            yield batch

    original = inspect(records, name=name, tokenization=tokenization, batch_size=batch_size, max_bytes=max_bytes)
    encoding, schema = bundle.choose(batches, fmt, _difference)
    stage = Path(tempfile.mkdtemp(prefix=".record-", dir=target.parent))
    try:
        (stage / "payload").mkdir()
        data = stage / "payload" / f"data.{fmt}"
        written = bundle.emit(batches, data, fmt, encoding, schema)
        if records._assets:
            records._assets.copy(stage / "media")
        physical = IndexedSource(data, _record_refs=True)
        bundle.metadata(stage, physical, fmt, encoding, original, records)
        restored = read(stage)
        report = inspect(restored, baseline=records, batch_size=batch_size, max_bytes=max_bytes)
        if not report.same_identity or report.digest != original.digest or not written == len(records) == report.count:
            raise ValueError(f"read-back mismatch at ordinal {report.ordinal}: {report.field}")
        records._source._verify_snapshot()
        records._verify()
        restored._verify()
        restored._source._verify_snapshot()
        result = Manifest(
            **restored._manifest,
            data_path=target / "payload" / data.name,
            accepted=len(records),
            written=written,
            read_back=report.count,
        )
        bundle.install(stage, target)
        stage = None
        return result
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)


def convert(
    src,
    dst,
    src_format=None,
    dst_format=None,
    *,
    split=None,
    stream_id=None,
    name=None,
    tokenization=None,
    media_root=None,
    batch_size=32,
    max_bytes=_DEFAULT_BYTES,
) -> Manifest:
    """Open the complete source and delegate to write."""
    return write(
        read(src, src_format, split=split, stream_id=stream_id, media_root=media_root),
        dst,
        dst_format,
        name=name,
        tokenization=tokenization,
        batch_size=batch_size,
        max_bytes=max_bytes,
    )
