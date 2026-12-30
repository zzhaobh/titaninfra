"""SHA-256 of logical tensor contents and race-checked checkpoint files."""

import hashlib
import os
import stat
from collections import deque
from collections.abc import Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from torch import Tensor

_PREFETCH_CHUNK_BYTES = 8 * 1024 * 1024


def tensor_digest(tensor: "Tensor") -> str:
    """Hash dense values in logical order without converting the source dtype."""
    import torch

    flat = tensor.detach().contiguous().view(-1).view(torch.uint8)
    digest = hashlib.sha256()
    for chunk in flat.split(_PREFETCH_CHUNK_BYTES):
        digest.update(chunk.cpu().numpy())
    return digest.hexdigest()


class CheckpointHashError(ValueError):
    """A checkpoint file could not be read consistently."""


def _fingerprint(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def validate_prefetch_depth(value: int) -> None:
    if type(value) is not int or not 0 <= value <= 4:
        raise ValueError("prefetch_depth must be an integer between 0 and 4")


def _pread_exact(fd: int, offset: int, size: int) -> bytes:
    chunk = os.pread(fd, size, offset)
    if len(chunk) != size:
        raise OSError(f"short read at offset {offset}: expected {size} bytes, got {len(chunk)}")
    return chunk


def _checkpoint_chunks(stream: BinaryIO, size: int, prefetch_depth: int) -> Generator[bytes, None, None]:
    if not prefetch_depth:
        yield from iter(partial(stream.read, 1024 * 1024), b"")
        return
    if not size:
        return

    fd = stream.fileno()
    offsets = iter(range(0, size, _PREFETCH_CHUNK_BYTES))
    with ThreadPoolExecutor(max_workers=prefetch_depth) as pool:

        def submit(offset: int) -> Future[bytes]:
            length = min(_PREFETCH_CHUNK_BYTES, size - offset)
            return pool.submit(_pread_exact, fd, offset, length)

        pending = deque(submit(offset) for offset in islice(offsets, prefetch_depth))
        try:
            while pending:
                # Consume in file order, refilling only after the caller releases the chunk.
                yield pending.popleft().result()
                if (offset := next(offsets, None)) is not None:
                    pending.append(submit(offset))
        finally:
            for future in pending:
                future.cancel()
            # The executor joins running reads before the caller closes the file.


def read_checkpoint_hash(
    path: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    nonempty: bool = False,
    sink: BinaryIO | None = None,
    prefetch_depth: int = 0,
) -> tuple[int, str]:
    """Hash a stable regular file, optionally reading ahead in 8 MiB chunks.

    Discard any streamed copy if verification fails.
    """
    validate_prefetch_depth(prefetch_depth)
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
            with closing(_checkpoint_chunks(stream, info.st_size, prefetch_depth)) as chunks:
                for chunk in chunks:
                    digest.update(chunk)
                    if sink is not None and sink.write(chunk) != len(chunk):
                        raise CheckpointHashError(f"short write while copying checkpoint file {path}")
                    del chunk
            signature = _fingerprint(info)
            if signature != _fingerprint(os.fstat(stream.fileno())) or signature != _fingerprint(path.lstat()):
                raise CheckpointHashError(f"checkpoint file {path} changed while being read")
    except OSError as exc:
        raise CheckpointHashError(f"cannot read checkpoint file {path}: {exc}") from exc
    sha256 = digest.hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise CheckpointHashError(f"checkpoint file {path} has a checksum mismatch")
    return info.st_size, sha256
