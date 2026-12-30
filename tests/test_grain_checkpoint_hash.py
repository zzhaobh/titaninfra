import json
import os
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp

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
    with pytest.raises(ValueError, match=r"changed while .*READY.*__0_0\.distcp.*st_ino"):
        if operation == "seal":
            grain._write_ready(path, hash_workers=2)
        else:
            grain.verify(path, full=True, hash_workers=2)
    assert replaced
    assert (path / "READY").exists() == (operation == "verify")


@pytest.mark.parametrize("mutation", ["added", "removed", "size"])
def test_ready_rejection_identifies_inventory_or_stat_change(tmp_path, monkeypatch, mutation):
    path = _checkpoint(tmp_path)
    original = grain._hash_checkpoint_files

    def mutate(*args, **kwargs):
        receipt = original(*args, **kwargs)
        if mutation == "added":
            (path / "unexpected").write_bytes(b"late")
        elif mutation == "removed":
            (path / ".metadata").unlink()
        else:
            (path / "steps.jsonl").write_bytes(b"longer history")
        return receipt

    monkeypatch.setattr(grain, "_hash_checkpoint_files", mutate)
    expected = {"added": "added.*unexpected", "removed": r"removed.*\.metadata", "size": r"steps\.jsonl.*st_size"}
    with pytest.raises(ValueError, match="changed while sealing READY.*" + expected[mutation]):
        grain._write_ready(path, hash_workers=2)
    assert not (path / "READY").exists()


@pytest.mark.parametrize("matched", [True, False])
def test_efc_mount_matches_the_actual_device(tmp_path, monkeypatch, matched):
    device = tmp_path.stat().st_dev
    number = f"{os.major(device)}:{os.minor(device)}"
    mount = "fuse.aliyun-alinas-efc" if matched else "tmpfs"
    table = (
        f"44 1 777:888 / /other rw - fuse.aliyun-alinas-efc unrelated rw\n"
        f"45 1 {number} / /bind rw - {mount} volume rw\n"
    )
    monkeypatch.setattr(Path, "open", lambda *_: BytesIO(table.encode()))
    assert grain._on_efc(tmp_path) is matched


def _observe(monkeypatch, *, initial=83_142_337, refresh=0, change=None, efc=True):
    """Give only metadata a deterministic rename time. Inspect every other field on disk."""
    sample = grain._file_stamps
    read = grain.read_checkpoint_hash
    pauses, reads = [], []

    def stamps(path, names):
        result = sample(path, names)
        if ".metadata" in result:
            meta = result[".metadata"]
            delta = refresh if pauses else initial
            result[".metadata"] = (*meta[:4], meta[3] + delta)
        return result

    def pause(seconds):
        pauses.append(seconds)
        if change and len(pauses) == 1:
            change()

    def reader(path, **kwargs):
        reads.append(path.name)
        return read(path, **kwargs)

    monkeypatch.setattr(grain, "_file_stamps", stamps)
    monkeypatch.setattr(grain, "_settle_sleep", pause)
    monkeypatch.setattr(grain, "_on_efc", lambda _: efc)
    monkeypatch.setattr(grain, "read_checkpoint_hash", reader)
    return pauses, reads


@pytest.mark.parametrize(
    "efc,initial,refresh,wait",
    [(True, 83_142_337, 0, 1), (True, 1, 1, 45), (True, 0, 0, 0), (False, 1, 0, 0)],
)
def test_only_fresh_efc_metadata_waits_before_a_single_scan(tmp_path, monkeypatch, efc, initial, refresh, wait):
    path = _checkpoint(tmp_path)
    original = {file.name: grain.checksum(file) for file in path.iterdir()}
    pauses, reads = _observe(monkeypatch, initial=initial, refresh=refresh, efc=efc)
    grain._write_ready(path, hash_workers=1)
    assert sum(pauses) == wait
    assert reads.count(".metadata") == (2 if wait else 1)
    assert sorted(n for n in reads if n != ".metadata") == sorted(original.keys() - {".metadata"})
    assert (path / "READY").read_text() == json.dumps(original)
    pauses.clear()
    assert grain.verify(path, full=True, hash_workers=1) == grain.digest(original)
    assert not pauses


@pytest.mark.parametrize(
    "damage,pattern",
    [
        ("bytes", "SHA-256 mismatch"),
        ("metadata_inode", r"\.metadata.*st_ino"),
        ("shard_inode", r"__0_0\.distcp.*st_ino"),
        ("history", r"steps\.jsonl.*st_size"),
        ("inventory", "added.*late"),
        ("ctime", r"\.metadata.*st_ctime_ns"),
    ],
)
def test_efc_write_rejects_other_changes_before_shard_readers(tmp_path, monkeypatch, damage, pattern):
    path = _checkpoint(tmp_path)
    meta = path / ".metadata"

    def mutate():
        if damage == "bytes":
            before = meta.stat()
            meta.write_bytes(b"altered!")
            os.utime(meta, ns=(before.st_atime_ns, before.st_mtime_ns))
        elif damage.endswith("_inode"):
            dst = meta if damage == "metadata_inode" else path / "__0_0.distcp"
            replacement = path / "new"
            replacement.write_bytes(dst.read_bytes())
            replacement.replace(dst)
        elif damage == "history":
            (path / "steps.jsonl").write_bytes(b"longer history")
        elif damage == "inventory":
            (path / "late").touch()

    pauses, reads = _observe(monkeypatch, change=mutate, refresh=-1 if damage == "ctime" else 0)
    with pytest.raises(ValueError, match=pattern):
        grain._write_ready(path, hash_workers=2)
    assert pauses == [1]
    assert not any(n.endswith(".distcp") for n in reads)
    assert not (path / "READY").exists()


@pytest.mark.parametrize("operation", ["seal", "verify"])
def test_efc_refresh_inside_the_scan_rejects_original_observations_without_retry(tmp_path, monkeypatch, operation):
    path = _checkpoint(tmp_path)
    if operation == "verify":
        grain._write_ready(path, hash_workers=1)
    pauses, reads = _observe(monkeypatch, initial=1, refresh=1)
    sample = grain._file_stamps
    late = []

    def stamps(path, names):
        result = sample(path, names)
        if "__0_0.distcp" in reads:
            meta = result[".metadata"]
            late.append(meta[3])
            result[".metadata"] = (*meta[:4], meta[3])
        return result

    monkeypatch.setattr(grain, "_file_stamps", stamps)
    with pytest.raises(ValueError, match="changed while .*READY") as exc:
        if operation == "seal":
            grain._write_ready(path, hash_workers=1)
        else:
            grain.verify(path, full=True, hash_workers=1)
    assert len(late) == 1 and reads.count("__0_0.distcp") == 1
    assert sum(pauses) == (45 if operation == "seal" else 0)
    changes = json.loads(str(exc.value).split("READY: ", 1)[1])
    assert changes["changed_stamps"] == {".metadata": {"st_ctime_ns": {"before": late[0] + 1, "after": late[0]}}}
    assert (path / "READY").exists() == (operation == "verify")


@pytest.mark.parametrize("efc", [False, True])
def test_grain_dcp_uses_direct_metadata_only_in_private_efc_staging(tmp_path, monkeypatch, efc):
    monkeypatch.setattr(grain, "_on_efc", lambda _: efc)
    original = Path.rename
    renames = []

    def watch(src, dst):
        if Path(dst).name == ".metadata":
            renames.append(src.name)
        return original(src, dst)

    monkeypatch.setattr(Path, "rename", watch)
    expected = torch.arange(64)
    grain._save_dcp({"state": expected}, tmp_path)
    assert renames == ([] if efc else [".metadata.tmp"])
    assert not (tmp_path / ".metadata.tmp").exists()
    assert not (tmp_path / "READY").exists()
    restored = {"state": torch.empty_like(expected)}
    dcp.load(restored, checkpoint_id=tmp_path, no_dist=True)
    assert torch.equal(expected, restored["state"])


@pytest.mark.parametrize("efc", [False, True])
def test_grain_checkpoint_bounds_staging_without_changing_state(tmp_path, monkeypatch, efc):
    monkeypatch.setattr(grain, "_on_efc", lambda _: efc)
    monkeypatch.setattr(grain.BoundedFileSystemWriter, "_shard_bytes", 32)
    tensors = {str(i): torch.arange(n, dtype=torch.float32) + i for i, n in enumerate((3, 5, 9, 8))}
    grain._save_dcp({"params": tensors, "step": 21}, tmp_path)
    assert len(list(tmp_path.glob("*.distcp"))) == 3
    assert len(grain.extents(tmp_path)) == len(tensors) + 1
    restored = {"params": {k: torch.empty_like(v) for k, v in tensors.items()}, "step": 0}
    dcp.load(restored, checkpoint_id=tmp_path, no_dist=True)
    assert restored["step"] == 21
    for name, value in tensors.items():
        assert torch.equal(restored["params"][name], value)
    (tmp_path / "steps.jsonl").write_bytes(b"history")
    grain._write_ready(tmp_path, hash_workers=2)
    assert grain.verify(tmp_path, full=True) == grain.verify(tmp_path)
    shard = next(tmp_path.glob("*.distcp"))
    shard.write_bytes(b"x" * shard.stat().st_size)
    with pytest.raises(ValueError, match="SHA-256 mismatch|checksum mismatch"):
        grain.verify(tmp_path, full=True)


def test_bounded_writer_refuses_a_missing_part_before_publication(tmp_path, monkeypatch):
    cls = grain.BoundedFileSystemWriter
    monkeypatch.setattr(cls, "_shard_bytes", 32)
    finish = cls.finish

    def lose_middle(writer, metadata, results):
        files = {item.storage_data.relative_path for rank in results for item in rank}
        (middle,) = files - {"__0_0_0.distcp", "__0_0.distcp"}
        (tmp_path / middle).unlink()
        finish(writer, metadata, results)

    monkeypatch.setattr(cls, "finish", lose_middle)
    with pytest.raises(dcp.CheckpointException, match="Missing DCP parts before metadata publication"):
        grain._save_dcp({str(i): torch.arange(4) for i in range(3)}, tmp_path)
    assert not (tmp_path / ".metadata").exists()


@pytest.mark.parametrize("fault", ["clobber", "corrupt", "rename"])
def test_direct_efc_metadata_copy_fails_closed(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(grain, "_on_efc", lambda _: True)
    src = tmp_path / ".metadata.tmp"
    dst = tmp_path / ".metadata"
    src.write_bytes(b"original")
    if fault == "clobber":
        dst.write_bytes(b"prior")

    def save(states, *, storage_writer):
        storage_writer.fs.rename(src, dst if fault != "rename" else tmp_path / "unexpected")

    def corrupt(path, **kwargs):
        if path == dst:
            dst.write_bytes(b"altered!")
        return checkpoint_hash.read_checkpoint_hash(path, **kwargs)

    monkeypatch.setattr(dcp, "save", save)
    monkeypatch.setattr(grain, "read_checkpoint_hash", corrupt)
    exc, message = {
        "clobber": (FileExistsError, "File exists"),
        "corrupt": (ValueError, "checksum mismatch"),
        "rename": (ValueError, "Unexpected staged"),
    }[fault]
    with pytest.raises(exc, match=message):
        grain._save_dcp({}, tmp_path)
    assert src.read_bytes() == b"original"
    assert not (tmp_path / "READY").exists()
    if fault == "clobber":
        assert dst.read_bytes() == b"prior"


def test_efc_stable_dcp_publishes_reloads_and_detects_corruption(tmp_path, monkeypatch):
    expected = torch.arange(1024)
    path = tmp_path / "step-1"
    pauses, _ = _observe(monkeypatch)

    def write(staging):
        dcp.save({"state": expected}, checkpoint_id=staging, no_dist=True)
        (staging / "steps.jsonl").write_bytes(b"{}\n")
        grain._write_ready(staging, hash_workers=4)
        return grain.verify(staging)

    receipt = grain.publish(path, write)
    assert pauses == [1] and grain.latest(tmp_path) == path
    assert grain.verify(path, full=True) == receipt
    restored = {"state": torch.empty_like(expected)}
    dcp.load(restored, checkpoint_id=path, no_dist=True)
    assert torch.equal(restored["state"], expected)
    shard = next(path.glob("*.distcp"))
    with shard.open("r+b") as stream:
        first = stream.read(1)[0]
        stream.seek(0)
        stream.write(bytes([first ^ 1]))
    with pytest.raises(ValueError, match=r"\.distcp.*SHA-256 mismatch"):
        grain.verify(path, full=True)
    assert pauses == [1]
