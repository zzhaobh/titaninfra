"""A just-renamed EFC metadata file may report the rename time until the client refreshes."""

import os
from io import BytesIO
from pathlib import Path

import pytest

from titaninfra.rl import checkpoint_integrity as integrity


@pytest.mark.parametrize("mount,matches", [("fuse.aliyun-alinas-efc", True), ("tmpfs", False)])
def test_match_efc_by_device_not_location(tmp_path, monkeypatch, mount, matches):
    dev = tmp_path.stat().st_dev
    number = f"{os.major(dev)}:{os.minor(dev)}"
    table = (
        f"44 1 777:888 / /other rw - fuse.aliyun-alinas-efc unrelated rw\n"
        f"45 1 {number} / /some/bind rw - {mount} volume rw\n"
    )
    monkeypatch.setattr(Path, "open", lambda *_: BytesIO(table.encode()))
    assert integrity._on_efc(tmp_path) is matches


@pytest.fixture()
def published(tmp_path, monkeypatch):
    for name in (".metadata", "__0_0.distcp"):
        (tmp_path / name).write_bytes(b"original")
    monkeypatch.setattr(integrity, "_on_efc", lambda _: False)
    expected = integrity.build_checkpoint_integrity(tmp_path)
    monkeypatch.setattr(integrity, "_on_efc", lambda _: True)
    return tmp_path, expected


def _simulate(monkeypatch, *, change=None, initial_offset=83_142_337, late=False):
    read = integrity._file_receipt
    stamps = integrity._file_stamps
    reads, sleeps = [], []

    def sample(path, names):
        current = stamps(path, names)
        key = ".metadata"
        if key in current:
            dev, ino, size, mtime, _ = current[key]
            when = mtime + (0 if sleeps else initial_offset)
            if late and "__0_0.distcp" in reads:
                when -= 1
            current[key] = dev, ino, size, mtime, when
        return current

    def record(path, *args, **kwargs):
        reads.append(path.name)
        return read(path, *args, **kwargs)

    def pause(seconds):
        sleeps.append(seconds)
        if change and len(sleeps) == 1:
            change()

    monkeypatch.setattr(integrity, "_file_stamps", sample)
    monkeypatch.setattr(integrity, "_file_receipt", record)
    monkeypatch.setattr(integrity, "_settle_sleep", pause)
    return reads, sleeps


def test_fresh_efc_write_binds_the_same_metadata_before_and_during_scan(published, monkeypatch):
    root, expected = published
    reads, sleeps = _simulate(monkeypatch)
    assert integrity.build_checkpoint_integrity(root, hash_workers=1) == expected
    assert sleeps and reads == [".metadata", ".metadata", "__0_0.distcp"]
    reads.clear()
    sleeps.clear()
    integrity.verify_checkpoint_integrity(root, expected)
    assert reads == [".metadata", "__0_0.distcp"] and not sleeps


@pytest.mark.parametrize("efc", [True, False])
def test_no_wait_on_settled_or_local_files(published, monkeypatch, efc):
    root, expected = published
    monkeypatch.setattr(integrity, "_on_efc", lambda _: efc)
    reads, sleeps = _simulate(monkeypatch, initial_offset=0 if efc else 1)
    assert integrity.build_checkpoint_integrity(root) == expected
    assert not sleeps and reads == [".metadata", "__0_0.distcp"]


@pytest.mark.parametrize("damage", ["metadata_bytes", "metadata_inode", "shard_inode", "inventory"])
def test_changed_identity_before_scan_is_fatal(published, monkeypatch, damage):
    root, _ = published

    def mutate():
        if damage == "metadata_bytes":
            meta = root / ".metadata"
            before = meta.stat()
            meta.write_bytes(b"modified")
            os.utime(meta, ns=(before.st_atime_ns, before.st_mtime_ns))
        elif damage == "inventory":
            (root / "__1_0.distcp").write_bytes(b"original")
        else:
            replacement = root / "new"
            replacement.write_bytes(b"original")
            replacement.replace(root / (".metadata" if damage == "metadata_inode" else "__0_0.distcp"))

    reads, _ = _simulate(monkeypatch, change=mutate)
    with pytest.raises(integrity.CheckpointIntegrityError):
        integrity.build_checkpoint_integrity(root)
    assert "__0_0.distcp" not in reads
    assert not (root / integrity.SIDECAR_NAME).exists()


def test_efc_scan_rejects_further_ctime_drift_without_retry(published, monkeypatch):
    root, _ = published
    reads, _ = _simulate(monkeypatch, late=True)
    with pytest.raises(integrity.CheckpointIntegrityError, match="st_ctime_ns"):
        integrity.build_checkpoint_integrity(root)
    assert reads.count("__0_0.distcp") == 1
    assert not (root / integrity.SIDECAR_NAME).exists()


def test_stable_rename_has_a_bounded_wait(published, monkeypatch):
    root, expected = published
    sample = integrity._file_stamps
    pauses = []

    def stable(path, names):
        stamps = sample(path, names)
        meta = stamps[".metadata"]
        stamps[".metadata"] = (*meta[:4], meta[3] + 1)
        return stamps

    monkeypatch.setattr(integrity, "_file_stamps", stable)
    monkeypatch.setattr(integrity, "_settle_sleep", pauses.append)
    assert integrity.build_checkpoint_integrity(root) == expected
    assert 0 < sum(pauses) <= 45
