"""Local Grain indexes. Only live, trusted reader groups exchange verification references.

The private cache stores derived data, never permission to skip source hashing
on a new run. Checksums detect corruption. The current UID is trusted to own
the cache and the launch channel, including all transmitted references.
"""

from __future__ import annotations

import os
import re
import stat
import sys
from collections.abc import Callable
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from struct import iter_unpack
from uuid import uuid4

import msgspec

from titaninfra.data import grain_jsonl

_HEADER = 16 << 20
_MAX_OFFSETS = 256 << 20
_HEX = re.compile("[0-9a-f]{64}")


def storage_scope() -> str | None:
    """Identify a Linux boot and mount namespace, or decline cross-process reuse."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        namespace = Path("/proc/self/ns/mnt").stat()
    except OSError:
        return None
    if not re.fullmatch("[0-9a-f-]{36}", boot):
        return None
    return _key("storage", f"{boot}:{os.geteuid()}:{namespace.st_dev}:{namespace.st_ino}")


def _key(namespace, key):
    return sha256(msgspec.json.encode([namespace, key])).hexdigest()


@dataclass(frozen=True, slots=True)
class IndexRef:
    scope: str
    key: str
    digest: str
    stamp: tuple[int, int, int, int, int] | None = None


def _directory(directory):
    if directory is None:
        return None
    root = Path(directory).absolute()
    try:
        s = root.lstat()
        if (
            s.st_uid == os.geteuid()
            and stat.S_ISDIR(s.st_mode)
            and stat.S_IMODE(s.st_mode) == 0o700
            and root.resolve(strict=True) == root
        ):
            return root, s
    except (OSError, RuntimeError):
        pass
    return None


def _checksum(key, data, tail):
    result = sha256(key.encode())
    result.update(data)
    result.update(tail)
    return result.hexdigest()


class IndexSession:
    """Own a launch-local set of immutable file and derived-index pins."""

    def __init__(self, directory, refs: tuple[IndexRef, ...] = ()):
        self.directory, self._owner = _directory(directory) or (None, None)
        self._scope = storage_scope()
        self._pins = {r.key: r for r in refs if self.directory and self._scope and r.scope == self._scope}

    @property
    def refs(self) -> tuple[IndexRef, ...]:
        return tuple(self._pins.values()) if self._scope else ()

    def export(self) -> str:
        return msgspec.json.encode(self.refs).decode()

    @staticmethod
    def decode(raw: str) -> tuple[IndexRef, ...]:
        refs = msgspec.json.decode(raw, type=tuple[IndexRef, ...])
        if len({r.key for r in refs}) != len(refs) or not all(
            _HEX.fullmatch(value) for r in refs for value in (r.scope, r.key, r.digest)
        ):
            raise ValueError("invalid Grain index references")
        return refs

    def _remember(self, key, digest, stamp=None):
        ref = IndexRef(self._scope or "", key, digest, stamp)
        previous = self._pins.get(key)
        if previous is not None and previous.digest != digest:
            raise ValueError("Grain source or index drift during startup")
        self._pins[key] = ref

    def file_hash(self, path, handle, stamp, hash_file):
        key = _key("file", str(path))
        pinned = self._pins.get(key)
        if pinned is not None and pinned.stamp == stamp:
            return pinned.digest
        value = hash_file(handle, "sha256").hexdigest()
        self._remember(key, value, stamp)
        return value

    @contextmanager
    def _root(self):
        fd = os.open(self.directory, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
        try:
            s = os.fstat(fd)
            if not os.path.samestat(self._owner, s) or s.st_uid != os.geteuid() or stat.S_IMODE(s.st_mode) != 0o700:
                raise OSError("index directory changed")
            yield fd
        finally:
            os.close(fd)

    def _read(self, key, max_tail=0):
        """Bounded JSON header plus optional packed little-endian offsets."""
        if self.directory is None:
            return None
        try:
            max_tail = min(max_tail, _MAX_OFFSETS)
            with self._root() as root:
                fd = os.open(key, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
            with os.fdopen(fd, "rb") as f:
                s = os.fstat(fd)
                if (
                    not stat.S_ISREG(s.st_mode)
                    or s.st_uid != os.geteuid()
                    or s.st_mode & 0o077
                    or s.st_nlink != 1
                    or s.st_size > _HEADER + max_tail + 64
                ):
                    return None
                signature, data = f.read(64), f.readline(_HEADER)
                if not data.endswith(b"\n") or not 0 <= s.st_size - f.tell() <= max_tail:
                    return None
                tail = f.read(s.st_size - f.tell())
                if f.tell() != s.st_size or f.read(1):
                    return None
                digest = _checksum(key, data, tail)
                pinned = self._pins.get(key)
                if signature != digest.encode() or (pinned is not None and pinned.digest != digest):
                    return None
                obj = msgspec.json.decode(data, type=dict)
                return obj, tail, digest
        except (OSError, ValueError, msgspec.DecodeError, RecursionError):
            return None

    def _publish(self, key, obj, tail=b""):
        if self.directory is None:
            return
        data = msgspec.json.encode(obj) + b"\n"
        if len(data) > _HEADER or len(tail) > _MAX_OFFSETS:
            return
        digest = _checksum(key, data, tail)
        self._remember(key, digest)
        name = ".new-" + uuid4().hex
        with suppress(OSError), self._root() as root:
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=root)
            try:
                with os.fdopen(fd, "wb") as tmp:
                    tmp.write(digest.encode())
                    tmp.write(data)
                    tmp.write(tail)
                os.replace(name, key, src_dir_fd=root, dst_dir_fd=root)
            except BaseException:
                with suppress(OSError):
                    os.unlink(name, dir_fd=root)
                raise

    def cached_json(
        self,
        namespace: str,
        key: str,
        build: Callable[[], dict],
        *,
        valid: Callable[[dict], bool] | None = None,
    ) -> dict:
        address = _key("logical", [namespace, key])
        cached = self._read(address)
        if cached is not None and (valid is None or valid(cached[0])):
            result, _, digest = cached
            self._remember(address, digest)
            return result
        result = build()
        self._publish(address, result)
        return result

    def jsonl(self, path, handle, stamp, schema, hash_file, *, on_row: Callable[[dict], None] | None = None):
        # File-local schema summaries compose in physical file order. A
        # different selection, tokenizer or seed does not change the index.
        key = _key("jsonl-v1", [str(path), sys.version_info[:2], sys.get_int_max_str_digits()])
        cached = self._read(key, 8 * (stamp[-1] + 1))
        if cached is not None:
            header, offsets, digest = cached
            entry = header.get("entry")
            # Followers verify all bytes against the producer's live pin.
            # Avoid a second Python loop over every record on every worker.
            if key in self._pins or _valid(header, offsets, path, stamp[-1]):
                raw = self.file_hash(path, handle, stamp, hash_file)
                if raw == entry["sha256"]:
                    self._remember(key, digest)
                    _merge(schema, header["fields"])
                    return offsets, entry
                handle.seek(0)

        fields = {}
        offsets, entry = grain_jsonl.index(handle, path, fields, on_row=on_row)
        self._remember(_key("file", str(path)), entry["sha256"], stamp)
        _merge(schema, fields)
        self._publish(key, {"entry": entry, "fields": {k: sorted(v) for k, v in fields.items()}}, offsets)
        return offsets, entry


def _merge(schema, fields):
    for name, kinds in fields.items():
        if name in schema:
            schema[name].intersection_update(kinds)
        else:
            schema[name] = set(kinds)
    if len(schema) > 65536:
        raise ValueError("too many fields")


def _valid(header, offsets, path, size):
    entry, fields = header.get("entry"), header.get("fields")
    if (
        set(header) != {"entry", "fields"}
        or not isinstance(entry, dict)
        or type(entry.get("rows")) is not int
        or type(entry.get("size")) is not int
        or not isinstance(fields, dict)
        or len(fields) > 65536
        or not all(
            isinstance(v, list)
            and len(v) <= 7
            and all(k in ("text", "id", "messages", "system", "tools", "thinking_intent", "loss_config") for k in v)
            for v in fields.values()
        )
        or not isinstance(entry.get("sha256"), str)
        or not _HEX.fullmatch(entry["sha256"])
        or len(offsets) < 8
        or len(offsets) % 8
        or offsets[:8] != bytes(8)
    ):
        return False
    end = 0
    for (offset,) in iter_unpack("<Q", memoryview(offsets)[8:]):
        if not 0 < offset - end <= grain_jsonl._MAX_LINE:
            return False
        end = offset
    return end == size and entry == dict(
        path=str(path),
        size=size,
        rows=len(offsets) // 8 - 1,
        sha256=entry["sha256"],
        offsets_sha256=sha256(offsets).hexdigest(),
    )
