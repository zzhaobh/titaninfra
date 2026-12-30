"""Read-only snapshot coordinates. Stream, epoch and occurrence belong to the planner."""

import errno
import json
import os
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
from functools import partial
from hashlib import file_digest, sha256
from numbers import Integral
from pathlib import Path
from stat import S_ISREG
from urllib.parse import unquote, urlsplit

import grain
import lance
import pyarrow as pa
import pyarrow.parquet as pq

from titaninfra.data import grain_jsonl
from titaninfra.data.budget import DEFAULT_RECORD_WINDOW_BYTES
from titaninfra.data.grain_cache import Media, Remote
from titaninfra.data.grain_index import IndexSession

MAX_WINDOW = 1024
JSONL_MEDIA_ERROR = (
    "JSONL supports plain text only; store multimodal rows in Parquet or Lance "
    "binary columns (images or media.media_bytes), not inline base64 images"
)
_MEDIA_BLOCK_TYPES = ("image", "image_url", "input_image", "video", "media")
_MEDIA_BLOCK_KEYS = ("image", "image_url", "media_bytes", "image_base64")
# These are media inputs. Provenance such as video_id and arbitrary nested
# metadata must not turn a text or image record into a video sample.
_VIDEO_COLUMNS = frozenset({
    "video", "videos", "video_bytes", "video_url", "video_path", "video_refs", "video_positions",
    "video_frames", "pixel_values_videos", "grid_thw_videos", "video_grid_thw",
})


def message_parts(messages):
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError:
            return
    if not isinstance(messages, list):
        return
    for message in messages:
        if not isinstance(message, dict):
            continue
        for key in ("blocks", "content"):
            parts = message.get(key)
            if not isinstance(parts, list):
                continue
            yield from (part for part in parts if isinstance(part, dict))


def _has_video_column(data: dict) -> bool:
    # A shared schema can have nulls or empty lists on image-only rows.
    return not _VIDEO_COLUMNS.isdisjoint(data) and any(
        data[k] is not None and data[k] != [] for k in _VIDEO_COLUMNS.intersection(data)
    )


def video_media(part) -> bool:
    if not isinstance(part, dict):
        return False
    for key in ("type", "media_type", "mime_type"):
        kind = part.get(key)
        if isinstance(kind, str) and (kind in ("video", "video_url", "input_video") or kind.startswith("video/")):
            return True
    return _has_video_column(part)


def reject_video(data: dict) -> None:
    """Never let an unsupported clip disappear into a text or image example."""
    if _has_video_column(data):
        raise ValueError("unsupported video column in Grain training input")
    media = data.get("media")
    if isinstance(media, list) and any(video_media(item) for item in media):
        raise ValueError("unsupported video in interleaved media")


def row_has_media(data: dict, config) -> bool:
    """Return whether a row carries image/video/media content."""
    messages_key = getattr(config, "messages_key", "messages")
    if getattr(config, "data_type", "text") == "messages":
        for part in message_parts(data.get(messages_key)):
            if (
                part.get("type") in _MEDIA_BLOCK_TYPES
                or any(part.get(k) is not None for k in _MEDIA_BLOCK_KEYS)
                or video_media(part)
                or video_media(part.get("source"))
            ):
                return True
    return _has_video_column(data) or any(data.get(key) for key in ("images", "media", "image_refs"))


@dataclass(frozen=True, slots=True)
class RawRow:
    digest: str
    index: int
    data: dict
    fields: frozenset[str] = frozenset()
    source_format: str | None = None


def _local_path(path: str | Path) -> Path:
    """Parse a local input before resolving symlinks or appending a physical split."""
    if not str(path).strip():
        raise ValueError("empty source path")
    uri = urlsplit(str(path))
    if uri.scheme:
        if uri.query or uri.fragment or "@" in uri.netloc:
            raise ValueError("use a plain source URI with ambient credentials")
        if uri.scheme == "file" and not uri.netloc:
            path = unquote(uri.path)
        else:
            raise ValueError("strict reads require local files or file URIs")
    return Path(path)


def _location(path: str | Path, split: str | None) -> str:
    root = str(_local_path(path).resolve())
    if split is None:
        return root
    if not split or "/" in split or split in (".", ".."):
        raise ValueError("expected a single split name")
    return root.rstrip("/") + "/" + split


def _stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size


def _verify(path: Path, expected: tuple[int, ...]) -> None:
    # Check type and identity on the same observation. Keep permission and
    # storage failures distinct from a missing or replaced snapshot.
    try:
        current = path.stat()
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EBADF):
            raise
        raise ValueError(f"source drift: {path}") from exc
    if not S_ISREG(current.st_mode) or _stamp(current) != expected:
        raise ValueError(f"source drift: {path}")


@contextmanager
def _bound(path, stamps):
    with path.open("rb") as handle:
        stamp = stamps.setdefault(path, _stamp(os.fstat(handle.fileno())))

        def check():
            _verify(path, stamp)
            if _stamp(os.fstat(handle.fileno())) != stamp:
                raise ValueError(f"handle drift: {path}")

        check()
        yield handle
        check()


def _layout(reader):
    return tuple(reader.metadata.row_group(i).num_rows for i in range(reader.num_row_groups))


def _version_manifest(root, version):
    manifests = [root / "_versions" / name for name in (f"{version}.manifest", f"{2**64 - 1 - version:020d}.manifest")]
    paths = {p for p in manifests if p.is_file()}
    if len(paths) != 1:
        raise ValueError("missing or ambiguous Lance version manifest")
    return paths.pop()


def _lance_files(root, ds):
    paths = {_version_manifest(root, ds.version)}
    for fragment in ds.get_fragments():
        meta = fragment.metadata.to_json()
        if meta.get("overlays") or (meta.get("deletion_file") or {}).get("base_id") is not None:
            raise ValueError("unsupported Lance overlay or external deletion")
        for file in meta["files"]:
            if file.get("base_id") is not None or Path(file["path"]).name != file["path"]:
                raise ValueError("expected local inline Lance data")
            paths.add(root / "data" / file["path"])
        deletion = fragment.deletion_file()
        if deletion:
            paths.add(root / deletion)
    return sorted(paths)


def _index(i, length):
    if isinstance(i, bool) or not isinstance(i, Integral):
        raise TypeError("expected an integer index")
    i = int(i)
    if not 0 <= i < length:
        raise IndexError(i)
    return i


class _StrictMap(grain.MapDataset):
    def __init__(self, source):
        super().__init__()
        self.source_data = source

    def __len__(self):
        return len(self.source_data)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.slice(index)
        return self.source_data[_index(index, len(self))]


def _matches(dtype, kind):
    t = pa.types
    text = t.is_string(dtype) or t.is_large_string(dtype)
    if kind in ("system", "tools", "thinking_intent", "loss_config"):
        if text or t.is_null(dtype):
            return True
        if kind == "tools":
            return (t.is_list(dtype) or t.is_large_list(dtype)) and (
                t.is_struct(dtype.value_type) or t.is_null(dtype.value_type)
            )
        return kind != "system" and t.is_struct(dtype)
    if kind == "id":
        return text or t.is_integer(dtype) or t.is_null(dtype)
    if kind == "metadata":
        return (
            t.is_struct(dtype)
            and dtype.get_field_index("mml_text") >= 0
            and _matches(dtype.field("mml_text").type, "text")
        )
    if kind == "text" or (kind == "messages" and text):
        return text
    if not (t.is_list(dtype) or t.is_large_list(dtype)):
        return False
    item = dtype.value_type
    if kind == "text_segments":
        return _matches(item, "text")
    if kind == "image_refs":
        return _matches(item, "text")
    if kind == "images":
        return t.is_binary(item) or t.is_large_binary(item)
    if kind == "image_positions":
        return t.is_integer(item)
    if kind == "image_sizes":
        if t.is_struct(item):
            return all(item.get_field_index(k) >= 0 and t.is_integer(item.field(k).type) for k in ("width", "height"))
        return (t.is_list(item) or t.is_large_list(item) or t.is_fixed_size_list(item)) and t.is_integer(
            item.value_type
        )
    if not t.is_struct(item):
        return False
    if kind == "messages":
        return item.get_field_index("role") >= 0 and _matches(item.field("role").type, "text")
    if kind == "media" and item.get_field_index("media_bytes") >= 0:
        binary = item.field("media_bytes").type
        return t.is_binary(binary) or t.is_large_binary(binary)
    return False


def _canonical(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class IndexedSource:
    """Index one Lance table, Parquet or local JSONL file, or homogeneous flat directory.

    POSIX storage or verified Arrow origin cache. Explicit construction/restore hashes
    all referenced files unless sharing live verification in an IndexSession.
    Workers reuse local identity stamps. Lance requires
    ordinary inline data, retained manifests and stable paths during native IO.
    Use project() to change top-level fields without repeating verification IO.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        split: str | None = None,
        columns: Sequence[str] | None = None,
        manifest: dict | None = None,
        kinds: dict[str, str] | None = None,
        media_root=None,
        _remote=None,
        _record_refs=False,
        index: IndexSession | None = None,
        _on_jsonl_row: Callable[[dict], None] | None = None,
    ) -> None:
        if _remote or media_root is not None:
            index = None
        self._remote = _remote
        self._media = Media(media_root) if media_root is not None else None
        root = _remote.identity if _remote else _location(path, split)
        if manifest is not None and not isinstance(manifest, dict):
            raise ValueError("invalid source manifest")
        snapshot = {"format_version": 2, "root": root, "split": split}
        self._root = root
        self._stamps = {}
        self._sizes = {}
        location = _remote.root if _remote else Path(root)
        if index is not None and index.directory is not None:
            source = location.resolve()
            if source.is_relative_to(index.directory) or index.directory.is_relative_to(source):
                raise ValueError("Grain index overlaps source")

        def file_hash(path, handle):
            if index is None:
                return file_digest(handle, "sha256").hexdigest()
            return index.file_hash(path, handle, self._stamps[path], file_digest)

        self._starts = []
        self._groups = []
        self._version = None
        self._directory = None
        self._json = None
        if root.endswith(".lance"):
            version = None if manifest is None else manifest.get("version")
            if manifest is not None and (type(version) is not int or version < 1):
                raise ValueError("invalid manifest version")
            with self._table() as location:
                ds = lance.dataset(str(location), version=version)
                self._version = ds.version
                hashes = {}
                for path in _lance_files(location, ds):
                    with _bound(path, self._stamps) as handle:
                        hashes[str(path.relative_to(location))] = file_hash(path, handle)
                ds = lance.dataset(str(location), version=self._version)
                if _lance_files(location, ds) != list(self._stamps):
                    raise ValueError("Lance manifest drift")
                self._schema = ds.schema
                self._length = ds.count_rows()
                self._verify_snapshot()
                snapshot.update(version=ds.version, rows=self._length, objects=hashes)
        else:
            if not _remote and location.is_dir():
                self._directory = _stamp(location.stat())
            paths = (
                sorted(_remote.entries) if _remote else sorted(location.iterdir()) if self._directory else [location]
            )
            if not _remote and paths and all(p.suffix == ".jsonl" and p.is_file() for p in paths):
                self._json = {}
            elif not paths or any(path.suffix != ".parquet" or (not _remote and path.is_dir()) for path in paths):
                raise ValueError(f"unknown or mixed input format: {root}")
            self._length = 0
            files = []
            for path in paths:
                with self._open(path) as handle:
                    if self._json is not None:
                        if index is None:
                            offsets, entry = grain_jsonl.index(handle, path, self._json)
                        else:
                            # A single cold file can supply the entire logical audit.
                            # The whole file must fit even one Records.take byte budget.
                            stamp = self._stamps[path]
                            small = len(paths) == 1 and stamp[-1] <= DEFAULT_RECORD_WINDOW_BYTES
                            offsets, entry = index.jsonl(
                                path, handle, stamp, self._json, file_digest, on_row=_on_jsonl_row if small else None,
                            )
                        files.append(entry)
                        self._starts.append(self._length)
                        self._groups.append((path, offsets))
                        self._length += entry["rows"]
                        continue
                    digest = file_hash(path, handle)
                    handle.seek(0)
                    reader = pq.ParquetFile(handle)
                    if not files:
                        self._schema = reader.schema_arrow
                    elif not self._schema.equals(reader.schema_arrow):
                        raise ValueError(f"Parquet schema mismatch: {path}")
                    sizes = _layout(reader)
                files.append(dict(path=str(path), sha256=digest, sizes=sizes))
                self._sizes[path] = sizes
                for i, size in enumerate(sizes):
                    self._starts.append(self._length)
                    self._groups.append((path, i))
                    self._length += size
            if not _remote and len({stamp[:2] for stamp in self._stamps.values()}) != len(files):
                fmt = "JSONL" if self._json is not None else "Parquet"
                raise ValueError(f"ambiguous duplicate {fmt} file")
            self._verify_snapshot()
            snapshot.update(files=files)
        self._fields = frozenset(self._json if self._json is not None else self._schema.names)
        if not _record_refs and self._json is None and "image_refs" in self._fields:
            if not self._media or "images" in self._fields:
                raise ValueError("missing media_root or ambiguous image references")
            snapshot["media"] = {"root": str(self._media.root), "objects": self._media.hashes}
        self._set_columns(columns, kinds)
        if self._json is None:
            snapshot["schema"] = sha256(self._schema.serialize()).hexdigest()
        else:
            snapshot["format"] = "jsonl-v1"
        self._digest = sha256(_canonical(snapshot).encode()).hexdigest()
        self._manifest = _canonical(dict(snapshot, digest=self._digest))
        if manifest is not None and self._manifest != _canonical(manifest):
            raise ValueError(f"source manifest mismatch: {root}")

    def _open(self, path):
        return self._remote.open(path) if self._remote else _bound(path, self._stamps)

    def _table(self):
        return self._remote.table() if self._remote else nullcontext(Path(self._root))

    @classmethod
    def from_stream(
        cls, config, *, manifest: dict | None = None, media_root=None, index: IndexSession | None = None,
        _on_jsonl_row: Callable[[dict], None] | None = None,
    ) -> "IndexedSource":
        """Bind the configured origin and semantic schema before admission."""
        path = config.local if config.remote is None else config.remote
        if config.remote is not None and urlsplit(str(path)).path.rstrip("/").endswith(".jsonl"):
            raise ValueError("JSONL requires local input")
        if config.remote is not None and media_root is not None:
            local, media = Path(config.local).resolve(), Path(media_root).resolve()
            if local.is_relative_to(media) or media.is_relative_to(local):
                raise ValueError("cache overlaps media")
        source = cls(
            path,
            split=config.split,
            manifest=manifest,
            media_root=media_root,
            index=index,
            _on_jsonl_row=_on_jsonl_row,
            _remote=Remote(config, manifest) if config.remote is not None else None,
        )
        if source._json is not None and config.resolution_policy is not None:
            if config.data_type != "messages":
                raise ValueError(JSONL_MEDIA_ERROR)
            probe = min(len(source), MAX_WINDOW)
            if probe and any(row_has_media(row.data, config) for row in source.take(list(range(probe)))):
                raise ValueError(JSONL_MEDIA_ERROR)
        if config.data_type == "messages":
            kinds = {config.messages_key: "messages"}
            if config.family == "qwen3" and "rl_replay" in source._fields:
                kinds["rl_replay"] = "tools"
            kinds.update({k: k for k in source._fields & {"system", "tools", "thinking_intent", "loss_config"}})
        elif config.resolution_policy is None:
            kinds = {config.text_key: "text"}
        else:
            kinds = source._vision_kinds()
        for name in ("id", "sample_id"):
            if name in source._columns:
                kinds.setdefault(name, "id")
        return source.project(source._columns, kinds=kinds)

    def _vision_kinds(self):
        names = set(self._columns)
        structured = {"image_refs" if "image_refs" in names else "images", "image_positions", "text_segments"}
        if names & structured:
            if names & {"media", "metadata"} or not structured <= names:
                raise ValueError("ambiguous or incomplete image schema")
            return {key: key for key in structured | (names & {"image_sizes"})}
        if not {"metadata", "image_sizes"} <= names:
            raise ValueError("missing image schema")
        return {key: key for key in ("media", "metadata", "image_sizes")}

    def _verify_snapshot(self):
        if self._remote:
            self._remote.verify()
            return
        root = Path(self._root)
        if self._version is not None and _version_manifest(root, self._version) not in self._stamps:
            raise ValueError("Lance manifest drift")
        if self._directory and (_stamp(root.stat()) != self._directory or set(root.iterdir()) != self._stamps.keys()):
            raise ValueError(f"directory drift: {root}")
        for path, stamp in self._stamps.items():
            _verify(path, stamp)

    def _set_columns(self, columns, kinds):
        if isinstance(columns, str):
            raise TypeError("expected a sequence of column names")
        self._video_columns = _VIDEO_COLUMNS & self._fields
        if self._json is not None:
            self._columns = tuple(self._json if columns is None else columns)
            selected = frozenset(self._columns)
            if columns is not None and (not selected or len(selected) != len(self._columns)):
                raise ValueError("expected distinct nonempty columns")
            if not selected <= self._fields:
                raise ValueError(f"missing schema fields: {selected - self._fields}")
            for name, kind in (kinds or {}).items():
                if name not in selected or kind not in self._json[name]:
                    raise ValueError(f"expected {kind} schema for projected field {name}")
            self._projection = selected
            return
        self._columns = tuple(self._schema.names if columns is None else columns)
        if not self._columns or len(set(self._columns)) != len(self._columns):
            raise ValueError("expected distinct nonempty columns")
        for name in self._columns:
            if not isinstance(name, str) or not name or self._schema.get_field_index(name) < 0:
                raise ValueError(f"missing or ambiguous schema field: {name!r}")
        for name, kind in (kinds or {}).items():
            if name not in self._columns or not _matches(self._schema.field(name).type, kind):
                raise ValueError(f"expected {kind} schema for projected field {name}")
        # Read any omitted video columns within the same window and byte
        # budget. A projection may discard empty slots, never a clip.
        self._hidden = tuple(sorted(self._video_columns.difference(self._columns)))
        self._projection = pa.schema([self._schema.field(name) for name in self._columns + self._hidden])

    def project(self, columns: Sequence[str], *, kinds: dict[str, str] | None = None) -> "IndexedSource":
        """Share the verified index. Optional kinds: text, messages (JSON or structs), media (structs with bytes)."""
        view = copy(self)
        view._set_columns(columns, kinds)
        return view

    def _checked(self, table, count):
        if table.num_rows != count:
            raise ValueError("source row count mismatch")
        if len(table.column_names) != len(self._projection) or set(table.column_names) != set(self._projection.names):
            raise ValueError("source schema mismatch")
        ordered = table.select(self._projection.names)
        if not ordered.schema.equals(self._projection):
            raise ValueError("source schema mismatch")
        return ordered

    @property
    def manifest(self) -> dict:
        return json.loads(self._manifest)

    @property
    def digest(self) -> str:
        return self._digest

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> RawRow:
        return self.take([index])[0]

    def dataset(self) -> grain.MapDataset:
        return _StrictMap(self)

    def windows(self, requests: Sequence[Sequence[int]], *, max_bytes: int | None = None) -> grain.MapDataset:
        """Map each immutable planner window to one ordered bulk lookup with a per-window byte limit."""
        windows = grain.MapDataset.source(tuple(map(tuple, requests)))
        return _StrictMap(windows.map(partial(self.take, max_bytes=max_bytes)))

    def _take_jsonl(self, indices, max_bytes):
        requests = defaultdict(list)
        for pos, i in enumerate(indices):
            group = bisect_right(self._starts, i) - 1
            path, offsets = self._groups[group]
            line = i - self._starts[group]
            start, end = grain_jsonl.bounds(offsets, line)
            if max_bytes is not None:
                max_bytes -= end - start
                if max_bytes < 0:
                    raise ValueError(f"{path}: line {line + 1}, offset {start}: raw JSONL bytes budget")
            requests[path].append((pos, line + 1, start, end))
        rows = [None] * len(indices)
        for path, ranges in requests.items():
            with self._open(path) as handle:
                for pos, line, start, end in ranges:
                    handle.seek(start)
                    raw = handle.read(end - start)
                    if len(raw) != end - start:
                        raise ValueError(f"{path}: line {line}, offset {start}: short JSONL read")
                    row = grain_jsonl.decode(raw, path, line, start)
                    if self._video_columns:
                        reject_video(row)
                    data = {k: v for k, v in row.items() if k in self._projection}
                    rows[pos] = RawRow(self.digest, indices[pos], data, frozenset(row), "jsonl")
        self._verify_snapshot()
        return rows

    def take(self, indices: Sequence[int], *, max_bytes: int | None = None) -> list[RawRow]:
        """Read at most MAX_WINDOW rows, using bounded JSONL ranges, Parquet groups or Lance chunks."""
        if len(indices) > MAX_WINDOW:
            raise ValueError(f"window exceeds {MAX_WINDOW} rows")
        indices = [_index(i, len(self)) for i in indices]
        if self._json is not None and max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
            raise ValueError("invalid JSONL bytes budget")
        if not indices:
            return []
        if self._json is not None:
            self._verify_snapshot()
            return self._take_jsonl(indices, max_bytes)
        columns = self._projection.names

        def unpack(table):
            nonlocal max_bytes
            if max_bytes is not None:
                max_bytes -= table.nbytes
                if max_bytes < 0:
                    raise ValueError("raw projected bytes budget")
            records = table.to_pylist()
            if self._video_columns:
                for row in records:
                    reject_video(row)
                    for name in self._hidden:
                        del row[name]
            return records

        self._verify_snapshot()
        if self._version is not None:
            with self._table() as location:
                ds = lance.dataset(str(location), version=self._version)
                if ds.version != self._version or not ds.schema.equals(self._schema) or ds.count_rows() != len(self):
                    raise ValueError("Lance schema or version drift")
                if max_bytes is None:
                    records = unpack(self._checked(ds.take(indices, columns=columns), len(indices)))
                else:
                    records = []
                    # Lance exposes projected bytes only after take. Limit each native
                    # allocation to a small slice and charge duplicates before conversion.
                    start = 0
                    while start < len(indices):
                        if max_bytes <= 0:
                            raise ValueError("raw projected bytes budget")
                        width = min(8, max(1, max_bytes // (1 << 20)))
                        chunk = indices[start : start + width]
                        table = self._checked(ds.take(chunk, columns=columns), len(chunk))
                        records.extend(unpack(table))
                        del table
                        start += len(chunk)
        else:
            selections = defaultdict(lambda: defaultdict(list))
            for pos, i in enumerate(indices):
                group = bisect_right(self._starts, i) - 1
                path, number = self._groups[group]
                selections[path][number].append((pos, i - self._starts[group]))
            records = [None] * len(indices)
            for path, groups in selections.items():
                with self._open(path) as handle:
                    reader = pq.ParquetFile(handle)
                    if not self._schema.equals(reader.schema_arrow) or _layout(reader) != self._sizes[path]:
                        raise ValueError(f"Parquet schema or layout drift: {path}")
                    for number, selection in groups.items():
                        positions, offsets = zip(*selection, strict=True)
                        if max_bytes is not None:
                            group = reader.metadata.row_group(number)
                            projected = sum(
                                group.column(i).total_uncompressed_size
                                for i in range(group.num_columns)
                                if group.column(i).path_in_schema.split(".")[0] in columns
                            )
                            if projected > max_bytes:
                                raise ValueError("raw Parquet group budget")
                        table = self._checked(
                            reader.read_row_group(number, columns=columns, use_threads=False), self._sizes[path][number]
                        )
                        rows = unpack(table.take(list(offsets)))
                        del table
                        for pos, row in zip(positions, rows, strict=True):
                            records[pos] = row
        self._verify_snapshot()
        if self._media and "image_refs" in columns and "text_segments" in columns:
            payloads = {}
            for row in records:
                refs = row["image_refs"]
                if refs is not None:
                    for name in refs:
                        if name not in payloads:
                            payloads[name] = self._media.get(name)
                row["images"] = None if refs is None else [payloads[name] for name in refs]
        source_format = "lance" if self._version is not None else "parquet"
        return [
            RawRow(self.digest, i, data, self._fields, source_format)
            for i, data in zip(indices, records, strict=True)
        ]
