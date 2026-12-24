"""Serial state transitions inside the caller's publication lock, without a process group."""

import os
import stat
from dataclasses import asdict, replace

import pytest

from titaninfra.checkpointing._generation import WriterGeneration, admit_writer, check_writer

FIRST = WriterGeneration("a" * 64, "b" * 64, 0, "c" * 64, 3)
NEXT = replace(FIRST, epoch="d" * 64, generation=1)
MANUAL = WriterGeneration("e" * 64, "f" * 64, 0, "0" * 64, 3)


def test_legacy_access_never_claims_or_bypasses_a_writer(tmp_path):
    root = tmp_path / "unused"
    admit_writer(root, None)
    check_writer(root, None)
    assert not root.exists()
    with pytest.raises(ValueError, match="unadmitted"):
        check_writer(tmp_path, FIRST)
    with pytest.raises(ValueError, match="Missing"):
        admit_writer(tmp_path, MANUAL, replace=FIRST)
    assert not list(tmp_path.iterdir())
    admit_writer(tmp_path, FIRST)
    with pytest.raises(ValueError, match="protected"):
        admit_writer(tmp_path, None)
    with pytest.raises(ValueError, match="Stale"):
        check_writer(tmp_path, None)
    check_writer(tmp_path, FIRST)


def test_new_membership_fences_the_previous_leader_before_another_step(tmp_path):
    admit_writer(tmp_path, FIRST)
    admit_writer(tmp_path, NEXT)
    # No DCP or new parent was published between the two admissions.
    with pytest.raises(ValueError, match="Stale"):
        check_writer(tmp_path, FIRST)
    for invalid in (
        FIRST,
        replace(NEXT, epoch="1" * 64),
        replace(NEXT, generation=2),
        replace(NEXT, generation=2, epoch="2" * 64, slot=4),
        replace(NEXT, generation=2, epoch="2" * 64, plan_sha256="3" * 64),
    ):
        with pytest.raises(ValueError, match="Grain writer"):
            admit_writer(tmp_path, invalid, replace=NEXT)
        check_writer(tmp_path, NEXT)
    # An intervening rendezvous can fail before any writer reaches admission.
    admit_writer(tmp_path, replace(NEXT, generation=3, epoch="4" * 64))


def test_manual_restore_requires_the_exact_approved_writer_and_a_new_owner(tmp_path):
    admit_writer(tmp_path, NEXT)
    approved = WriterGeneration.from_header(asdict(NEXT))
    for previous in (None, FIRST, replace(NEXT, slot=2), replace(NEXT, plan_sha256="0" * 64)):
        with pytest.raises(ValueError, match="exact"):
            admit_writer(tmp_path, MANUAL, replace=previous)
    with pytest.raises(ValueError, match="fresh"):
        admit_writer(tmp_path, replace(MANUAL, generation=1), replace=approved)
    admit_writer(tmp_path, MANUAL, replace=approved)
    admit_writer(tmp_path, MANUAL, replace=approved)
    check_writer(tmp_path, MANUAL)
    with pytest.raises(ValueError, match="Stale"):
        check_writer(tmp_path, NEXT)

    # A newly admitted leader can die before writing a successor FULL seal.
    # A third owner has only the previous approved parent, so it must use a fresh root.
    third = replace(MANUAL, owner="5" * 64, epoch="6" * 64)
    with pytest.raises(ValueError, match="exact"):
        admit_writer(tmp_path, third, replace=approved)
    other = tmp_path / "isolated"
    other.mkdir()
    admit_writer(other, third)
    check_writer(other, third)
    check_writer(tmp_path, MANUAL)


def test_grain_writer_header_requires_complete_typed_identity():
    raw = asdict(FIRST)
    assert WriterGeneration.from_header(raw) == FIRST
    for bad in (
        None,
        {k: v for k, v in raw.items() if k != "slot"},
        dict(raw, extra=0),
        dict(raw, generation=False),
        dict(raw, generation=-1),
        dict(raw, slot=True),
        dict(raw, slot=-1),
        dict(raw, owner=FIRST.epoch),
        dict(raw, epoch="bad"),
        dict(raw, plan_sha256=None),
    ):
        with pytest.raises(ValueError, match="Grain writer"):
            WriterGeneration.from_header(bad)


def test_failed_install_preserves_the_old_writer_and_cleans_its_private_file(tmp_path, monkeypatch):
    admit_writer(tmp_path, FIRST)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    def fail(*args):
        raise OSError("failed install")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="failed install"):
        admit_writer(tmp_path, NEXT)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    check_writer(tmp_path, FIRST)


def test_failed_directory_sync_never_restores_the_stale_writer(tmp_path, monkeypatch):
    admit_writer(tmp_path, FIRST)
    fsync = os.fsync
    synced = []

    def sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            synced.append(fd)
            if len(synced) == 1:
                raise OSError("ambiguous durability")
        fsync(fd)

    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(OSError, match="ambiguous durability"):
        admit_writer(tmp_path, NEXT)
    with pytest.raises(ValueError, match="Stale"):
        check_writer(tmp_path, FIRST)
    (path,) = tmp_path.iterdir()
    inode = path.stat().st_ino
    admit_writer(tmp_path, NEXT)
    assert len(synced) == 2 and path.stat().st_ino == inode
    check_writer(tmp_path, NEXT)


def test_invalid_writer_record_never_becomes_a_fresh_grant(tmp_path):
    admit_writer(tmp_path, FIRST)
    (path,) = tmp_path.iterdir()
    original = path.read_bytes()
    path.write_bytes(original.replace(FIRST.epoch.encode(), NEXT.epoch.encode()))
    with pytest.raises(ValueError, match="checksum"):
        admit_writer(tmp_path, NEXT)
    with pytest.raises(ValueError, match="checksum"):
        check_writer(tmp_path, None)
    target = path.rename(tmp_path / "saved")
    target.write_bytes(original)
    path.symlink_to(target)
    with pytest.raises(OSError):
        admit_writer(tmp_path, NEXT)
    assert path.is_symlink() and target.read_bytes() == original
