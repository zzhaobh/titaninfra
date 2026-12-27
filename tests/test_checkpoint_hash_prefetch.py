"""Verify the byte order, bounds and failure behavior of checkpoint prefetch."""

import hashlib
import io
import os
from threading import Event

import pytest

from titaninfra.utils import checkpoint_hash
from titaninfra.utils.checkpoint_hash import CheckpointHashError, read_checkpoint_hash


@pytest.mark.parametrize("depth", [True, -1, 5, "3", 3.0, None])
def test_invalid_depth_fails_before_open(tmp_path, depth):
    with pytest.raises(ValueError, match="prefetch_depth"):
        read_checkpoint_hash(tmp_path / "missing.distcp", prefetch_depth=depth)


@pytest.mark.parametrize("depth", [0, 1, 3, 4])
def test_complete_read_and_copy_match_reference(tmp_path, depth):
    data = bytes(range(251)) * 70_000
    path = tmp_path / "checkpoint.distcp"
    path.write_bytes(data)
    checksum = hashlib.sha256(data).hexdigest()
    sink = io.BytesIO()

    assert read_checkpoint_hash(
        path, expected_size=len(data), expected_sha256=checksum, sink=sink, prefetch_depth=depth
    ) == (len(data), checksum)
    assert sink.getvalue() == data


def test_prefetch_bounds_out_of_order_reads(tmp_path, monkeypatch):
    data = b"abcdefghijklmnopq"
    path = tmp_path / "checkpoint.distcp"
    path.write_bytes(data)
    monkeypatch.setattr(checkpoint_hash, "_PREFETCH_CHUNK_BYTES", 4, raising=False)
    pread = os.pread
    later_completed = Event()
    first_copied = Event()
    offsets = []

    def controlled_read(fd, size, offset):
        if offset >= 8:
            assert first_copied.is_set(), "read outside the current prefetch window"
        if offset == 0:
            assert later_completed.wait(5), "reads did not run concurrently"
        chunk = pread(fd, size, offset)
        offsets.append(offset)
        if offset == 4:
            later_completed.set()
        return chunk

    class RecordingSink(io.BytesIO):
        def write(self, chunk):
            if self.tell() == 0:
                assert offsets == [4, 0]
                first_copied.set()
            return super().write(chunk)

    monkeypatch.setattr(os, "pread", controlled_read)
    sink = RecordingSink()

    assert read_checkpoint_hash(path, sink=sink, prefetch_depth=2) == (
        len(data),
        hashlib.sha256(data).hexdigest(),
    )
    assert sink.getvalue() == data
    assert sorted(offsets) == [0, 4, 8, 12, 16]


@pytest.mark.parametrize("fault", ["short", "io"])
def test_prefetch_fails_on_incomplete_read(tmp_path, monkeypatch, fault):
    path = tmp_path / "checkpoint.distcp"
    path.write_bytes(b"abcdef")
    monkeypatch.setattr(checkpoint_hash, "_PREFETCH_CHUNK_BYTES", 4, raising=False)
    pread = os.pread

    def fail_tail(fd, size, offset):
        if offset and fault == "io":
            raise OSError("storage read failed")
        return pread(fd, size - 1 if offset else size, offset)

    monkeypatch.setattr(os, "pread", fail_tail)
    message = "short read" if fault == "short" else "storage read failed"
    with pytest.raises(CheckpointHashError, match=message):
        read_checkpoint_hash(path, prefetch_depth=3)


def test_sink_failure_waits_for_running_reads_before_closing_file(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.distcp"
    path.write_bytes(b"abcdef")
    monkeypatch.setattr(checkpoint_hash, "_PREFETCH_CHUNK_BYTES", 4, raising=False)
    pread = os.pread
    tail_started = Event()
    sink_failed = Event()
    finished = []

    def observe_tail(fd, size, offset):
        if offset == 0:
            return pread(fd, size, offset)
        tail_started.set()
        assert sink_failed.wait(5)
        finished.append(pread(fd, size, offset))
        return finished[-1]

    class ShortSink(io.BytesIO):
        def write(self, chunk):
            assert tail_started.wait(5)
            sink_failed.set()
            return len(chunk) - 1

    monkeypatch.setattr(os, "pread", observe_tail)
    with pytest.raises(CheckpointHashError, match="short write"):
        read_checkpoint_hash(path, sink=ShortSink(), prefetch_depth=3)
    assert finished == [b"ef"]


@pytest.mark.parametrize("change", ["replace", "resize"])
def test_prefetch_rejects_file_changes_during_copy(tmp_path, change):
    path = tmp_path / "checkpoint.distcp"
    path.write_bytes(b"original")

    class ChangeFileSink(io.BytesIO):
        def write(self, data):
            if change == "replace":
                replacement = path.with_suffix(".replacement")
                replacement.write_bytes(data)
                replacement.replace(path)
            else:
                with path.open("ab") as handle:
                    handle.write(b"extra")
            return super().write(data)

    with pytest.raises(CheckpointHashError, match="changed while being read"):
        read_checkpoint_hash(path, sink=ChangeFileSink(), prefetch_depth=3)


def test_prefetch_preserves_empty_and_checksum_checks(tmp_path):
    path = tmp_path / "checkpoint.distcp"
    path.touch()
    assert read_checkpoint_hash(path, prefetch_depth=3) == (0, hashlib.sha256(b"").hexdigest())
    with pytest.raises(CheckpointHashError, match="is empty"):
        read_checkpoint_hash(path, nonempty=True, prefetch_depth=3)
    with pytest.raises(CheckpointHashError, match="checksum mismatch"):
        read_checkpoint_hash(path, expected_sha256=hashlib.sha256(b"hello").hexdigest(), prefetch_depth=3)
