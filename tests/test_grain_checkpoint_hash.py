import json
from dataclasses import replace

import pytest

from tests.grain_train_support import recipe
from titaninfra.checkpointing import grain
from titaninfra.utils import checkpoint_hash


def _checkpoint(path):
    (path / ".metadata").write_bytes(b"metadata")
    (path / "steps.jsonl").write_bytes(b"history")
    for rank in (2, 0, 1):
        (path / f"__{rank}_0.distcp").write_bytes(bytes([rank]) * 10)
    return path


@pytest.mark.parametrize(("workers", "pool_sizes"), [(1, []), (2, [2, 2]), (8, [3, 3])])
def test_ready_bytes_are_compatible_across_hash_worker_counts(tmp_path, monkeypatch, workers, pool_sizes, caplog):
    caplog.set_level("INFO", logger=grain.__name__)
    path = _checkpoint(tmp_path)
    previous = {file.name: grain.checksum(file) for file in path.iterdir()}
    used = []
    pool = grain.ThreadPoolExecutor

    def track(*, max_workers):
        used.append(max_workers)
        return pool(max_workers=max_workers)

    monkeypatch.setattr(grain, "ThreadPoolExecutor", track)
    grain._write_ready(path, hash_workers=workers)
    assert (path / "READY").read_text() == json.dumps(previous)
    assert grain.verify(path) == grain.digest(previous)
    assert grain.verify(path, full=True, hash_workers=workers) == grain.digest(previous)
    assert used == pool_sizes
    # One seal and one full read. The fast header check does not scan shards.
    scans = [msg for msg in caplog.messages if msg.startswith("Grain checkpoint hash ")]
    assert len(scans) == 2
    for operation, line in zip(("seal", "verify"), scans, strict=True):
        assert f"operation={operation} shards=3 readers={min(workers, 3)} bytes=30 " in line
        assert "seconds=" in line


@pytest.mark.parametrize("fault", ["overwrite", "missing", "extra"])
def test_full_verification_checks_each_shard_and_its_inventory(tmp_path, fault):
    path = _checkpoint(tmp_path)
    grain._write_ready(path, hash_workers=4)
    shard = path / "__1_0.distcp"
    if fault == "overwrite":
        shard.write_bytes(b"x" * 10)
        assert grain.verify(path)
    elif fault == "missing":
        shard.unlink()
    else:
        (path / "__9_0.distcp").write_bytes(b"extra")
    with pytest.raises(ValueError, match="inconsistent Grain"):
        grain.verify(path, full=True, hash_workers=4)


def test_reader_rejects_replacement_after_read(tmp_path, monkeypatch):
    path = tmp_path / "shard"
    path.write_bytes(b"original")
    old_fingerprint = checkpoint_hash._fingerprint
    replaced = False

    def replace_after_read(info):
        nonlocal replaced
        if not replaced:
            replacement = path.with_suffix(".replacement")
            replacement.write_bytes(b"modified")
            replacement.replace(path)
            replaced = True
        return old_fingerprint(info)

    monkeypatch.setattr(checkpoint_hash, "_fingerprint", replace_after_read)
    with pytest.raises(checkpoint_hash.CheckpointHashError, match="changed while being read"):
        checkpoint_hash.read_checkpoint_hash(path)


def test_parallel_hash_failure_leaves_checkpoint_unpublished(tmp_path, monkeypatch):
    target = tmp_path / "step-1"
    reader = grain.read_checkpoint_hash

    def fail(path):
        if path.name == "__0_0.distcp":
            raise ValueError("broken shard")
        return reader(path)

    def write(staging):
        _checkpoint(staging)
        grain._write_ready(staging, hash_workers=4)

    monkeypatch.setattr(grain, "read_checkpoint_hash", fail)
    with pytest.raises(ValueError, match="broken shard"):
        grain.publish(target, write)
    assert not target.exists()
    assert not list(tmp_path.glob(".grain-*/READY"))


@pytest.mark.parametrize("invalid", [0, 9, False, "4"])
def test_grain_hash_worker_count_is_bounded(invalid, tmp_path):
    with pytest.raises(ValueError, match="grain_checkpoint_hash_workers"):
        recipe(grain_checkpoint_hash_workers=invalid)
    with pytest.raises(ValueError, match="hash_workers"):
        grain.verify(tmp_path / "unused", full=True, hash_workers=invalid)


def test_selection_keeps_hash_workers_out_of_the_receipt(tmp_path):
    assert "grain_checkpoint_hash_workers" not in recipe().model_dump()
    path = _checkpoint(tmp_path)
    grain._write_ready(path, hash_workers=4)
    receipt = grain.verify(path)
    selection = grain.Selection(path, receipt=receipt, info={"step": 1})
    selection.verify(path)
    replace(selection, hash_workers=1).verify(path)
    assert grain.verify(path) == receipt


@pytest.mark.parametrize("operation", ["seal", "verify"])
def test_batch_detects_replacement_after_a_shard_was_read(tmp_path, monkeypatch, operation):
    path = _checkpoint(tmp_path)
    if operation == "verify":
        grain._write_ready(path, hash_workers=1)
    replaced = []
    reader = grain.read_checkpoint_hash

    def replace_read_file(first):
        result = reader(first)
        if first.name == "__0_0.distcp":
            replacement = tmp_path / "replacement"
            replacement.write_bytes(first.read_bytes())
            replacement.replace(first)
            replaced.append(first.name)
        return result

    monkeypatch.setattr(grain, "read_checkpoint_hash", replace_read_file)
    with pytest.raises(ValueError, match="changed while"):
        if operation == "seal":
            grain._write_ready(path, hash_workers=2)
        else:
            grain.verify(path, full=True, hash_workers=2)
    assert replaced
    assert (path / "READY").exists() == (operation == "verify")
