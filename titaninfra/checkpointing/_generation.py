"""Grain writer authority for one output root, independent of DCP file contents.

The caller holds the root publication lock across admission or the entire
check-and-publish operation. Only the leader accesses this control record.
"""

import hashlib
import json
import os
import re
import stat
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Self

_RECORD = ".grain-writer.json"


@dataclass(frozen=True, slots=True)
class WriterGeneration:
    """Membership and approved training slot. Serialize these fields in the FULL header."""

    owner: str
    epoch: str
    generation: int
    plan_sha256: str
    slot: int = 0

    def __post_init__(self) -> None:
        for value in (self.owner, self.epoch, self.plan_sha256):
            if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError("Grain writer requires verified owner, epoch and plan digests")
        if self.owner == self.epoch:
            raise ValueError("Grain writer owner and epoch must differ")
        for value in (self.generation, self.slot):
            if type(value) is not int or value < 0:
                raise ValueError("Grain writer generation and slot must be nonnegative integers")

    @classmethod
    def from_header(cls, raw: object) -> Self:
        """Require the exact serialized fields, even if a constructor default exists."""
        if not isinstance(raw, dict) or raw.keys() != {field.name for field in fields(cls)}:
            raise ValueError("Incomplete or unexpected Grain writer fields")
        return cls(**raw)

    def follows(self, raw: object) -> bool:
        if raw is None:
            return False
        previous = self.from_header(raw)
        return (
            self.owner == previous.owner
            and self.epoch != previous.epoch
            and self.generation > previous.generation
            and self.plan_sha256 == previous.plan_sha256
            and self.slot == previous.slot
        )


def _encode(writer: WriterGeneration) -> bytes:
    fields = asdict(writer)
    checksum = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    return (json.dumps({"version": 1, "writer": fields, "sha256": checksum}, sort_keys=True) + "\n").encode()


def _read(root: Path) -> WriterGeneration | None:
    try:
        fd = os.open(root / _RECORD, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Unsafe Grain writer record")
        raw = stream.read()
    try:
        writer = WriterGeneration.from_header(json.loads(raw)["writer"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid Grain writer record") from exc
    if raw != _encode(writer):
        raise ValueError("Invalid Grain writer record version, schema or checksum")
    return writer


def _store(root: Path, writer: WriterGeneration) -> None:
    fd, name = tempfile.mkstemp(dir=root, prefix=".grain-writer-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_encode(writer))
            stream.flush()
            os.fsync(fd)
        os.replace(name, root / _RECORD)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def admit_writer(
    root: Path,
    current: WriterGeneration | None,
    *,
    replace: WriterGeneration | None = None,
) -> None:
    """Admit once after verifying the destination head under its publication lock.

    Only an explicitly approved exact restore may supply the previous token
    from the sealed destination parent. Never infer it from the live record.
    An external source does not grant replacement rights in another root.
    """
    previous = _read(root)
    if current is None:
        if previous is not None or replace is not None:
            raise ValueError("A protected Grain root requires a verified writer")
        return
    if previous is None:
        if replace is not None:
            raise ValueError("Missing Grain writer record for the approved parent")
    elif previous != current:
        if previous.owner == current.owner:
            if current.plan_sha256 != previous.plan_sha256 or current.slot != previous.slot:
                raise ValueError("Grain writer plan or training slot changed")
            if current.generation <= previous.generation:
                raise ValueError("Stale or conflicting Grain writer generation")
        elif replace != previous or current.generation != 0:
            raise ValueError("Grain writer takeover requires an exact approved parent and a fresh owner")
        if current.epoch == previous.epoch:
            raise ValueError("Grain writer epoch was reused")
    if previous != current:
        _store(root, current)
    # A prior attempt may have installed the new owner and failed to sync.
    # Retrying the same token must finish that operation without rewriting it.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_writer(root: Path, current: WriterGeneration | None) -> None:
    """Validate the admitted token under the lock immediately before mutating the destination."""
    if _read(root) != current:
        raise ValueError("Stale or unadmitted Grain writer at publication")
