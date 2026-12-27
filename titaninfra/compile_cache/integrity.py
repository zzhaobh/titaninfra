"""Metadata change detection for a stopped, trusted local compiler workspace.

This is a cheap restart check. Shared artifacts still require independent
content digests and compatibility verification before staging.
"""

import hashlib
import json
import os
import stat
from contextlib import ExitStack
from pathlib import Path

_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FLASHINFER_EXPORTS = {
    ("batched_gemm", "trtllmGen_bmm_export"),
    ("gemm", "trtllmGen_gemm_export"),
}


def _include_target(parent_fd: int, relative: Path) -> str:
    """Allow only FlashInfer's generated TensorRT-LLM header links."""
    parts = relative.parts
    if (
        len(parts) != 10
        or parts[:3] != ("flashinfer", ".cache", "flashinfer")
        or parts[5:8] != ("generated", "flashinfer", "trtllm")
        or parts[-2:] not in _FLASHINFER_EXPORTS
    ):
        raise ValueError(f"Unexpected compiler cache symlink: {relative}")
    text = os.readlink(relative.name, dir_fd=parent_fd)
    target = Path(text)
    if not target.is_absolute() or ".." in target.parts or target.parts[-2:] != ("include", relative.name):
        raise ValueError(f"Unexpected FlashInfer include target: {relative}")
    return text


def snapshot_local_cache(runtime: Path, *, verify_contents: bool = False) -> str:
    """Fingerprint a stopped workspace. Require file bytes before publishing or reusing it."""
    if not runtime.is_absolute() or ".." in runtime.parts:
        raise ValueError(f"Expected absolute local cache path without traversal: {runtime}")

    digest = hashlib.sha256(b"titaninfra-local-stat-v1\0")
    owner = os.geteuid()

    def record(path: Path, info: os.stat_result, target: str | None = None) -> None:
        if info.st_uid != owner or (target is None and info.st_mode & 0o022):
            raise ValueError(f"Untrusted local cache entry: {path}")
        row = (
            path.as_posix(),
            info.st_dev,
            info.st_ino,
            info.st_mode,
            info.st_uid,
            info.st_gid,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
            target,
        )
        digest.update(json.dumps(row, separators=(",", ":")).encode("ascii"))

    def visit(directory_fd: int, directory: Path) -> None:
        record(directory, os.fstat(directory_fd))
        with os.scandir(directory_fd) as entries:
            for entry in sorted(entries, key=lambda item: item.name):
                path = directory / entry.name
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    child_fd = os.open(entry.name, _DIRECTORY, dir_fd=directory_fd)
                    try:
                        visit(child_fd, path)
                    finally:
                        os.close(child_fd)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    record(path, info)
                    if verify_contents:
                        # tmpfs can assign the same timestamps to two equal-length writes.
                        fd = os.open(entry.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
                        with os.fdopen(fd, "rb") as stream:
                            if not os.path.samestat(info, os.fstat(fd)):
                                raise ValueError(f"Compiler cache entry changed during validation: {path}")
                            digest.update(hashlib.file_digest(stream, "sha256").digest())
                elif stat.S_ISLNK(info.st_mode) and info.st_nlink == 1:
                    record(path, info, _include_target(directory_fd, path))
                else:
                    raise ValueError(f"Unexpected local cache entry: {path}")

    # Open each component separately so an ancestor cannot redirect the scan.
    with ExitStack() as stack:
        fd = None
        for part in runtime.parts:
            try:
                fd = os.open(part, _DIRECTORY, dir_fd=fd)
            except NotADirectoryError as exc:
                raise ValueError(f"Expected a local directory without symlinks: {runtime}") from exc
            stack.callback(os.close, fd)
        if fd is None or os.fstat(fd).st_mode & 0o077:
            raise ValueError(f"Expected a private local cache directory: {runtime}")
        visit(fd, Path("."))
    return digest.hexdigest()
