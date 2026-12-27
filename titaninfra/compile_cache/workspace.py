"""Exclusive node-local compiler workspaces, acquired before importing torch."""

import fcntl
import logging
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .artifacts import _absolute


@dataclass(slots=True)
class Workspace:
    path: Path
    reused: bool
    reason: str
    reusable: bool = True


def _check_private(path: Path, info: os.stat_result, *, directory: bool) -> None:
    expected = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    if not expected or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError(f"Expected a private, user-owned cache {'directory' if directory else 'file'} at {path}")


def _prepare_directory(root: Path, key: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Cache key must be a lowercase SHA-256 digest")
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError(f"Cache root must be absolute and free of symlinks and traversal: {root}")
    root = _absolute(root)
    directory = root / key
    for path in (root, directory):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        _check_private(path, path.lstat(), directory=True)
    return directory


def _fresh(directory: Path, reason: str) -> Workspace:
    path = directory / f"build-{uuid4().hex}"
    path.mkdir(mode=0o700)
    return Workspace(path, reused=False, reason=reason)


def _claim(marker: Path) -> Workspace:
    try:
        info = marker.lstat()
    except FileNotFoundError:
        return _fresh(marker.parent, "fresh")
    _check_private(marker, info, directory=False)
    with marker.open("rb") as stream:
        name = stream.read(64)
    # A torn marker cannot identify an old build. Keep it in place until
    # the exclusive owner's successful replacement is published atomically.
    if info.st_size == len(name) and (b"build-".startswith(name) or re.fullmatch(rb"build-[a-f0-9]{1,31}", name)):
        return _fresh(marker.parent, "truncated")
    if not re.fullmatch(rb"build-[a-f0-9]{32}", name):
        raise ValueError(f"Invalid cache workspace marker at {marker}")
    path = marker.parent / name.decode("ascii")
    try:
        build_info = path.lstat()
    except FileNotFoundError:
        # Local eviction can leave a valid marker behind. A dangling symlink
        # still has an lstat result and must pass the directory check below.
        marker.unlink()
        return _fresh(marker.parent, "evicted")
    _check_private(path, build_info, directory=True)
    # Consume the previous success before any native code can mutate this build.
    marker.unlink()
    return Workspace(path, reused=True, reason="reused")


@contextmanager
def acquire_workspace(root: Path, *, key: str, persistent: bool) -> Iterator[Workspace]:
    """Lease a private directory. Only a successful exclusive owner can publish it.

    The key directory itself is the lock, so a crash releases ownership without
    leaving a stale lock file. Incomplete builds remain available for inspection.
    """
    directory = _prepare_directory(root, key)
    if not persistent:
        yield _fresh(directory, "private")
        return

    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield _fresh(directory, "busy")
            return

        marker = directory / "ready"
        workspace = _claim(marker)
        yield workspace
        if not workspace.reusable:
            return
        try:
            _check_private(workspace.path, workspace.path.lstat(), directory=True)
            with NamedTemporaryFile(dir=directory, prefix=".ready-", delete=False) as pending:
                pending.write(workspace.path.name.encode("ascii"))
            os.replace(pending.name, marker)
        except (ValueError, OSError) as error:
            # Cache publication is optional. Never intercept failures from the body above.
            workspace.reusable = False
            logging.getLogger(__name__).warning("Could not publish compiler cache at %s: %s", marker, error)
    finally:
        os.close(fd)
