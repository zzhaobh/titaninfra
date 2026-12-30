"""Immutable, ordinal-indexed shards of optional prepared Grain inputs."""

from __future__ import annotations

import fcntl
import os
import re
import stat
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from operator import attrgetter
from pathlib import Path
from tempfile import TemporaryDirectory

import msgspec

from titaninfra.data.grain_sources import MAX_WINDOW, _index

_SHARD_BYTES = 1 << 20
_MAX_BYTES = 16 << 20
_MAX_SHARDS = 1 << 17


class WindowTooLarge(ValueError):
    """The requested records exceed the worker's encoded input budget."""


class _Shard(msgspec.Struct, frozen=True):
    stop: int
    size: int
    sha256: str


class _Manifest(msgspec.Struct, frozen=True):
    version: int
    key: str
    count: int
    layout: str | None
    shards: tuple[_Shard, ...]
    sha256: str


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _validate(key: str, count: int, layout: str | None) -> None:
    if not _digest(key) or (layout is not None and not _digest(layout)) or type(count) is not int or count < 0:
        raise ValueError("invalid prepared key, layout or count")


def _directory(path: Path) -> bool:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(mode) or path.resolve() != path:
        raise ValueError(f"unsafe prepared directory: {path}")
    return True


def _read(path: Path, limit: int) -> bytes:
    # Derive all paths locally. The manifest never supplies a filename.
    what = "manifest" if path.name == "manifest.json" else "shard"
    try:
        if not _directory(path.parent):
            raise FileNotFoundError(path.parent)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= limit:
                raise ValueError(f"invalid prepared {what} size or type: {path}")
            raw = handle.read(info.st_size + 1)
            if len(raw) != info.st_size:
                raise ValueError(f"prepared {what} changed: {path}")
            return raw
    except OSError as exc:
        raise ValueError(f"cannot read prepared {what}: {path}") from exc


@dataclass(frozen=True)
class Store:
    directory: Path
    manifest: _Manifest
    allow_rows: bool = True

    @property
    def layout(self) -> str | None:
        """The stored layout. Use only tokens when the requested layout differs."""
        return self.manifest.layout if self.allow_rows else None

    def _shard(self, number: int) -> list[bytes]:
        desc = self.manifest.shards[number]
        path = self.directory / f"part-{number:08d}.msgpack"
        data = _read(path, desc.size)
        if len(data) != desc.size or sha256(data).hexdigest() != desc.sha256:
            raise ValueError(f"prepared shard checksum mismatch: {path}")
        # Keep documents encoded until requested. No unrequested token lists
        # or packed tensors are expanded into Python objects.
        try:
            records = msgspec.msgpack.decode(data, type=list[bytes])
        except msgspec.DecodeError as exc:
            raise ValueError(f"invalid prepared shard: {path}") from exc
        start = self.manifest.shards[number - 1].stop if number else 0
        if len(records) != desc.stop - start:
            raise ValueError(f"invalid prepared shard coverage: {path}")
        return records

    def take(self, indices: Iterable[int], *, max_bytes: int = 64 << 20) -> list[dict]:
        """Read each touched shard once. Count repeated outputs against the same window budget."""
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("invalid prepared window byte budget")
        requests = list(islice(indices, MAX_WINDOW + 1))
        if len(requests) > MAX_WINDOW:
            raise ValueError(f"prepared window exceeds {MAX_WINDOW} records")
        groups = defaultdict(list)
        for output, index in enumerate(requests):
            index = _index(index, self.manifest.count)
            number = bisect_right(self.manifest.shards, index, key=attrgetter("stop"))
            groups[number].append((output, index))
        result = {}
        for number, positions in groups.items():
            records = self._shard(number)
            start = self.manifest.shards[number].stop - len(records)
            for output, index in positions:
                payload = records[index - start]
                max_bytes -= len(payload)
                if max_bytes < 0:
                    raise WindowTooLarge("prepared record window exceeds worker budget")
                try:
                    result[output] = msgspec.msgpack.decode(payload, type=dict)
                except msgspec.DecodeError as exc:
                    raise ValueError(f"invalid prepared shard record at ordinal {index}") from exc
        return [result[i] for i in range(len(requests))]


def _encode(key: str, count: int, layout: str | None, shards: Iterable[_Shard]) -> bytes:
    fields = dict(version=1, key=key, count=count, layout=layout, shards=tuple(shards))
    return msgspec.json.encode(dict(fields, sha256=sha256(msgspec.json.encode(fields)).hexdigest()))


def _open(directory: Path, key: str, count: int) -> Store:
    raw = _read(directory / "manifest.json", _MAX_BYTES)
    try:
        manifest = msgspec.json.decode(raw, type=_Manifest)
    except msgspec.DecodeError as exc:
        raise ValueError("invalid prepared manifest") from exc
    _validate(key, count, manifest.layout)
    # Also reject unrecognized fields, duplicate keys and a manifest copied
    # from another source. No shard I/O is needed to establish coverage.
    if len(manifest.shards) > _MAX_SHARDS or raw != _encode(key, count, manifest.layout, manifest.shards):
        raise ValueError("prepared manifest checksum or identity mismatch")
    end = 0
    for shard in manifest.shards:
        if not (0 < shard.stop - end <= MAX_WINDOW and 0 < shard.size <= _MAX_BYTES and _digest(shard.sha256)):
            raise ValueError("invalid prepared manifest shard index")
        end = shard.stop
    if end != count:
        raise ValueError("incomplete prepared manifest")
    return Store(directory, manifest)


def discover(root: Path, key: str, count: int, *, layout: str | None = None) -> Store | None:
    """An absent key is optional. A visible publication must be intact."""
    _validate(key, count, layout)
    if root.is_symlink():
        raise ValueError("unsafe prepared root")
    directory = root.resolve() / key
    if not _directory(directory):
        return None
    # Every publication includes the tokens. The first one also serves as
    # the layout-independent fallback without a mutable catalog or a scan.
    base = _open(directory, key, count)
    if base.layout == layout:
        return base
    for requested in ((layout, None) if layout is not None else (None,)):
        extra = directory / (requested or "tokens")
        if _directory(extra):
            match = _open(extra, key, count)
            if match.layout != requested:
                raise ValueError("prepared manifest layout mismatch")
            return match
    return base


def _stage(directory: Path, key: str, count: int, layout: str | None, records: Iterable[dict]) -> Store:
    from titaninfra.data.grain_metadata import _publish

    shards: list[_Shard] = []
    batch: list[bytes] = []
    size = 0
    seen = 0

    def flush() -> None:
        if len(shards) >= _MAX_SHARDS:
            raise ValueError("prepared manifest exceeds shard limit")
        data = msgspec.msgpack.encode(batch)
        if len(data) > _MAX_BYTES:
            raise ValueError("prepared record exceeds shard limit")
        with _publish(directory / f"part-{len(shards):08d}.msgpack") as handle:
            handle.write(data)
        shards.append(_Shard(seen, len(data), sha256(data).hexdigest()))
        batch.clear()

    for record in records:
        if seen >= count or not isinstance(record, dict):
            raise ValueError("unexpected prepared record count or type")
        payload = msgspec.msgpack.encode(record)
        if len(payload) > _MAX_BYTES:
            raise ValueError("prepared record exceeds shard limit")
        if batch and (len(batch) == MAX_WINDOW or size + len(payload) > _SHARD_BYTES):
            flush()
            size = 0
        batch.append(payload)
        size += len(payload)
        seen += 1
    if seen != count:
        raise ValueError("incomplete prepared record count")
    if batch:
        flush()
    with _publish(directory / "manifest.json") as handle:
        handle.write(_encode(key, count, layout, shards))
    return _open(directory, key, count)


def publish(root: Path, key: str, count: int, records: Iterable[dict], *, layout: str | None = None) -> dict:
    """Verify private output before atomic publication. Never replace an existing generation."""
    _validate(key, count, layout)
    if root.is_symlink():
        raise ValueError("unsafe prepared root")
    root = root.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".preparing-") as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir(mode=0o700)
        candidate = _stage(stage, key, count, layout, records)
        manifest = candidate.manifest
        for i in range(len(manifest.shards)):
            candidate._shard(i)
        lock = os.open(root / f".{key}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            existing = discover(root, key, count, layout=layout)
            if existing is not None and existing.layout == layout:
                if existing.manifest != manifest:
                    raise FileExistsError("different prepared data already published for the same key and layout")
                for i in range(len(manifest.shards)):
                    existing._shard(i)
                destination = existing.directory
            else:
                destination = root / key if existing is None else root / key / (layout or "tokens")
                stage.rename(destination)
        finally:
            os.close(lock)
    path = destination / "manifest.json"
    return dict(
        key=key, layout=layout, count=count, shards=len(manifest.shards), manifest=str(path), sha256=manifest.sha256,
        bytes=path.stat().st_size + sum(shard.size for shard in manifest.shards),
    )
