"""Read-only Arrow origins and process-shared, content-verified local files."""

import fcntl
import os
import re
import stat
from contextlib import contextmanager
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from pyarrow import fs


def cache_root() -> Path | None:
    """Resolve the per-user location without opening or creating a cache."""
    base = Path(os.getenv("XDG_CACHE_HOME") or "/var/tmp")
    return base.resolve() / f"titaninfra-grain-{os.geteuid()}" if base.is_absolute() else None


def cache_directory(layer: str, configs, *, create: bool = True) -> Path | None:
    """Open an optional, per-user preparation cache outside all dataset trees."""
    from titaninfra.data.grain_metadata import check_directory

    if layer not in ("index-v1", "admission-v1", "prepared-v1"):
        raise ValueError("unknown Grain cache layer")
    try:
        root = cache_root()
        if root is None:
            return None
        uid = os.geteuid()
        if not create and not (root / layer).exists():
            return None
        check_directory(root, configs)
        for path in (root, root / layer):
            if create:
                path.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = path.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700:
                return None
        return root / layer
    except (OSError, ValueError, RuntimeError):
        # Includes overlap, read-only homes and symlink loops. Never chmod
        # an existing directory or relax source checks to enable reuse.
        return None


def _filesystem(uri):
    return fs.FileSystem.from_uri(uri)


def _limit(value):
    if value is None:
        return 1 << 30
    match = re.fullmatch(r"(\d+)\s*([kmgt]?)i?b?", str(value).lower())
    if not match or not int(match[1]):
        raise ValueError("invalid cache_limit")
    return int(match[1]) * 1024 ** (" kmgt".index(match[2] or " "))


def _safe(path):
    if path.resolve() != path:
        raise ValueError(f"unsafe symlink: {path}")


def _hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class Remote:
    def __init__(self, config, manifest=None):
        uri = urlsplit(config.remote)
        if uri.scheme not in ("", "file", "s3", "gs", "gcs", "hdfs", "abfs", "abfss"):
            raise ValueError(f"unsupported remote scheme: {uri.scheme}")
        if not config.remote.strip() or uri.query or uri.fragment or "@" in uri.netloc or ".." in Path(uri.path).parts:
            raise ValueError("invalid remote origin")
        if not config.local.strip() or urlsplit(config.local).scheme:
            raise ValueError("expected local cache directory")
        split = config.split
        if split is not None and (not split or split in (".", "..") or "/" in split or "\\" in split):
            raise ValueError("invalid split")
        self.limit = _limit(config.cache_limit)
        self.local = uri.scheme in ("", "file")
        self.fs, base = _filesystem(str(Path(config.remote).resolve()) if not uri.scheme else config.remote)
        cache = Path(config.local).resolve()
        if self.local:
            origin = Path(base).resolve()
            if origin.is_relative_to(cache) or cache.is_relative_to(origin):
                raise ValueError("cache overlaps origin")
            base = str(origin)
        self.root = Path(base) / (split or "")
        self.identity = str(self.root) if self.local else config.remote.rstrip("/") + ("/" + split if split else "")
        name = sha256(repr((config.resolve_stream_id(), split)).encode()).hexdigest()
        self.cache = cache / (".grain-" + name)
        _safe(self.cache)
        self.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lance = self.root.suffix == ".lance"
        self.pinned = None
        self.version_paths = set()
        if self.lance and manifest is not None:
            objects = manifest.get("objects") if isinstance(manifest, dict) else None
            if (
                not isinstance(objects, dict)
                or not objects
                or any(
                    not re.fullmatch(r"(?:_versions/\d+\.manifest|(?:data|_deletions)/[a-zA-Z0-9_.-]+)", key)
                    or Path(key).name == ".."
                    for key in objects
                )
            ):
                raise ValueError("invalid Lance manifest objects")
            version = manifest.get("version")
            if type(version) is not int or version < 1:
                raise ValueError("invalid manifest version")
            self.version_paths = {
                self.root / "_versions" / name
                for name in (f"{version}.manifest", f"{2**64 - 1 - version:020d}.manifest")
            }
            self.pinned = {self.root / key for key in objects}
        self.entries = self._list()
        self.hashes = {}
        if not self.entries or (self.lance and sum(v[0] for v in self.entries.values()) > self.limit):
            raise ValueError("empty or oversized snapshot for cache_limit")

    def _list(self):
        if self.local:
            _safe(self.root)
        info = self.fs.get_file_info(str(self.root))
        if info.type == fs.FileType.NotFound:
            raise FileNotFoundError(self.identity)
        infos = (
            self.fs.get_file_info(fs.FileSelector(str(self.root), recursive=self.lance))
            if info.type == fs.FileType.Directory
            else [info]
        )
        if self.pinned and len(self.version_paths.intersection(Path(item.path) for item in infos)) != 1:
            raise ValueError("missing or ambiguous Lance version manifest")
        entries = {}
        seen = set()
        for item in infos:
            path = Path(item.path)
            if not path.is_relative_to(self.root) or ".." in path.parts:
                raise ValueError("origin escape")
            if self.pinned and path not in self.pinned:
                continue
            if self.local:
                _safe(path)
                stat = path.stat()
                identity = (stat.st_dev, stat.st_ino)
                if identity in seen:
                    raise ValueError("ambiguous remote alias")
                seen.add(identity)
            if self.lance and item.type == fs.FileType.Directory:
                continue
            if not item.is_file or (not self.lance and path.suffix != ".parquet"):
                raise ValueError("mixed remote format")
            if item.size is None or item.size > self.limit:
                raise ValueError("object exceeds cache_limit")
            entries[path] = (item.size, item.mtime_ns, (identity, stat.st_ctime_ns) if self.local else None)
        if self.pinned and self.pinned != entries.keys():
            raise ValueError("missing pinned manifest object")
        return entries

    def verify(self):
        if self.entries != self._list():
            raise ValueError("remote snapshot drift")

    @contextmanager
    def locked(self):
        _safe(self.cache)
        fd = os.open(self.cache, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _fill(self, path, target, keep):
        expected = self.hashes.get(path)
        size = self.entries[path][0]
        _safe(target)
        if target.exists():
            if target.stat().st_nlink != 1:
                raise ValueError("cache alias")
            if expected and target.stat().st_size == size and _hash(target) == expected:
                with self.fs.open_input_file(str(path)) as src:
                    if not self.local:
                        digest = sha256()
                        for chunk in iter(lambda: src.read(1 << 20), b""):
                            digest.update(chunk)
                        if digest.hexdigest() != expected:
                            raise ValueError("remote digest drift")
                target.touch()
                return
            target.unlink()
        files = []
        for f in self.cache.rglob("*"):
            _safe(f)
            if f.is_file():
                files.append(f)
        total = sum(f.stat().st_size for f in files)
        for f in sorted(files, key=lambda f: f.stat().st_mtime_ns):
            if total + size <= self.limit:
                break
            if f not in keep:
                total -= f.stat().st_size
                f.unlink()
        if total + size > self.limit:
            raise ValueError("cache_limit exceeded")
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.cache, delete=False) as tmp:
            temp = Path(tmp.name)
            try:
                with self.fs.open_input_file(str(path)) as src:
                    remaining = size
                    while remaining:
                        chunk = src.read(min(remaining, 1 << 20))
                        if not chunk:
                            raise OSError("short remote read")
                        tmp.write(chunk)
                        remaining -= len(chunk)
                    if src.read(1):
                        raise ValueError("remote size drift")
                tmp.flush()
                digest = _hash(temp)
                if expected and digest != expected:
                    raise ValueError("remote digest drift")
                self.verify()
                os.replace(temp, target)
                self.hashes[path] = digest
            finally:
                temp.unlink(missing_ok=True)

    @contextmanager
    def open(self, path):
        with self.locked():
            key = sha256(str((self.identity, path, self.entries[path])).encode()).hexdigest()
            target = self.cache / key
            self._fill(path, target, set())
            with os.fdopen(os.open(target, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
                stamp = _stamp(target)
                for phase in ("before", "after"):
                    handle.seek(0)
                    fstat = os.fstat(handle.fileno())
                    if (
                        file_digest(handle, "sha256").hexdigest() != self.hashes[path]
                        or (fstat.st_dev, fstat.st_ino, fstat.st_size, fstat.st_mtime_ns, fstat.st_ctime_ns) != stamp
                        or _stamp(target) != stamp
                    ):
                        raise ValueError("cached Parquet drift")
                    if phase == "before":
                        handle.seek(0)
                        yield handle

    @contextmanager
    def table(self):
        with self.locked():
            key = sha256(repr((self.identity, sorted(self.entries.items()))).encode()).hexdigest()
            folder = self.cache / (key + ".lance")
            keep = set()
            for path in self.entries:
                target = folder / path.relative_to(self.root)
                self._fill(path, target, keep)
                keep.add(target)
            if {f for f in folder.rglob("*") if f.is_file()} != keep:
                raise ValueError("ambiguous cached table")
            stamps = {f: _stamp(f) for f in keep}
            for phase in ("before", "after"):
                for target, stamp in stamps.items():
                    _safe(target)
                    path = self.root / target.relative_to(folder)
                    if _stamp(target) != stamp or _hash(target) != self.hashes[path]:
                        raise ValueError("cached Lance drift")
                if phase == "before":
                    yield folder


class Media:
    """Flat, explicitly trusted local media directory. Row keys are lookup-only."""

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.hashes = {}
        for path in sorted(self.root.iterdir()):
            if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError("unsafe media entry")
            self.hashes[path.name] = sha256(self._read(path.name)).hexdigest()

    def _read(self, name):
        fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb") as handle:
                data = handle.read((64 << 20) + 1)
                if len(data) > 64 << 20:
                    raise ValueError("oversized media")
                return data
        finally:
            os.close(fd)

    def get(self, name):
        if not isinstance(name, str) or name not in self.hashes:
            if isinstance(name, str) and name and Path(name).name == name and name != "..":
                raise FileNotFoundError(name)
            raise ValueError("unsafe media reference")
        data = self._read(name)
        if sha256(data).hexdigest() != self.hashes[name]:
            raise ValueError("media drift")
        return data
