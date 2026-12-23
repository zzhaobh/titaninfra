"""Race-checked SHA-256 reads for checkpoint files."""

import hashlib
import os
import stat
from pathlib import Path


class CheckpointHashError(ValueError):
    """A checkpoint file could not be read consistently."""


def _fingerprint(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def read_checkpoint_hash(
    path: Path, *, expected_size: int | None = None, expected_sha256: str | None = None, nonempty: bool = False
) -> tuple[int, str]:
    """Hash a regular file and reject replacement or modification during the read."""
    digest = hashlib.sha256()
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise CheckpointHashError(f"checkpoint file {path} must be regular")
            if nonempty and info.st_size == 0:
                raise CheckpointHashError(f"checkpoint {path} is empty")
            if expected_size is not None and info.st_size != expected_size:
                raise CheckpointHashError(f"checkpoint file {path} has a size mismatch")
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
            signature = _fingerprint(info)
            if signature != _fingerprint(os.fstat(stream.fileno())) or signature != _fingerprint(path.lstat()):
                raise CheckpointHashError(f"checkpoint file {path} changed while being read")
    except OSError as exc:
        raise CheckpointHashError(f"cannot read checkpoint file {path}: {exc}") from exc
    sha256 = digest.hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise CheckpointHashError(f"checkpoint file {path} has a checksum mismatch")
    return info.st_size, sha256
