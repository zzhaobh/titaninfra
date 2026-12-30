"""Exercise bound checkpoint preflight with temporary DCP-shaped directories."""

import json
import os
import shutil

import pytest

from titaninfra.rl import checkpoint_integrity as integrity
from titaninfra.rl.checkpoint_integrity import (
    CHECKPOINT_INTEGRITY_KEY,
    SIDECAR_NAME,
    CheckpointIntegrityError,
    build_checkpoint_integrity,
    preflight_checkpoint,
    verify_checkpoint_integrity,
)

_PAIR = "a" * 64


def _commit(root, step):
    path = root / f"step-{step}"
    path.mkdir(parents=True)
    (path / ".metadata").write_bytes(b"metadata fixture, not a pickle")
    (path / "__0_0.distcp").write_bytes(b"abc")
    (path / "__1_0.distcp").write_bytes(b"")
    sidecar = {
        "schema_version": 1,
        "state": "committed",
        "policy_version": step,
        "task_pair_digest": _PAIR,
        CHECKPOINT_INTEGRITY_KEY: build_checkpoint_integrity(path, expected_rank_count=2),
    }
    (path / SIDECAR_NAME).write_text(json.dumps(sidecar), encoding="utf-8")
    return path


@pytest.mark.parametrize("saved,requested", [(None, "a" * 64), ("b" * 64, None), ("b" * 64, "a" * 64), ("bad", "bad")])
def test_mini_optimizer_mismatch_stops_before_copy_or_shard_scan(tmp_path, monkeypatch, saved, requested):
    original = _commit(tmp_path / "source", 2)
    sidecar = original / SIDECAR_NAME
    if saved is not None:
        state = json.loads(sidecar.read_text())
        state["mini_dist_muon_sha256"] = saved
        sidecar.write_text(json.dumps(state))
    monkeypatch.setattr(integrity, "_receipt_files", lambda *a, **kw: pytest.fail("read optimizer shards"))
    options = {"task_pair_digest": _PAIR, "mini_dist_muon_sha256": requested}
    with pytest.raises(CheckpointIntegrityError, match="Mini DistMuon"):
        preflight_checkpoint(original.parent, **options)
    with pytest.raises(CheckpointIntegrityError, match="Mini DistMuon"):
        integrity.copy_bound_checkpoint(original.parent, tmp_path / "copy", 2, **options)
    assert not (tmp_path / "copy").exists()


def test_matching_mini_optimizer_survives_bound_copy(tmp_path):
    original = _commit(tmp_path / "source", 2)
    sidecar = original / SIDECAR_NAME
    state = json.loads(sidecar.read_text())
    state["mini_dist_muon_sha256"] = "b" * 64
    sidecar.write_text(json.dumps(state))
    options = {"task_pair_digest": _PAIR, "mini_dist_muon_sha256": "b" * 64}
    integrity.copy_bound_checkpoint(original.parent, tmp_path / "copy", 2, **options)
    assert preflight_checkpoint(tmp_path / "copy", **options) == 2


def test_mini_grpo_without_task_pair_binds_explicit_step_and_optimizer(tmp_path):
    from examples.rl.inkling2_mini_grpo import build_config
    from titaninfra.rl.runtime.monarch import _bound_checkpoint_step
    from titaninfra.rl.task_pair import mini_dist_muon_digest

    config = build_config(tmp_path / "fresh", saturated=True, optimizer_name="DistMuon", muon_lr=5e-6)
    assert config.task_pair is None and config.mtp is None
    source = tmp_path / "source"
    for step in (1, 2):
        path = _commit(source, step) / SIDECAR_NAME
        state = json.loads(path.read_text())
        del state["task_pair_digest"]
        state["mini_dist_muon_sha256"] = mini_dist_muon_digest(config)
        path.write_text(json.dumps(state))
    config = config.model_copy(update={"train": {"resume_from": str(source / "step-1")}})
    target = tmp_path / "fresh" / "checkpoints"
    wrong = config.model_copy(update={"train": {"optimizer": {"muon_lr": 8e-6}}})
    with pytest.raises(CheckpointIntegrityError, match="Mini DistMuon"):
        _bound_checkpoint_step(wrong, None)
    assert not target.exists()
    assert _bound_checkpoint_step(config, None) == 1
    assert (target / "step-1" / SIDECAR_NAME).read_bytes() == (source / "step-1" / SIDECAR_NAME).read_bytes()
    assert not (target / "step-2").exists()
    assert (source / "step-2" / SIDECAR_NAME).is_file()


def test_receipt_is_portable_and_ignores_unrelated_logs(tmp_path):
    original = _commit(tmp_path / "original", 7)
    restored = shutil.copytree(original, tmp_path / "restored" / "step-7")
    (restored / "trainer.log").write_text("new logs", encoding="utf-8")
    sidecar = json.loads((restored / SIDECAR_NAME).read_text(encoding="utf-8"))
    manifest = sidecar[CHECKPOINT_INTEGRITY_KEY]
    assert manifest["files"]["__0_0.distcp"] == {
        "size_bytes": 3,
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    }
    verify_checkpoint_integrity(restored, manifest)
    assert preflight_checkpoint(restored.parent, task_pair_digest=_PAIR) == 7


def test_only_an_empty_root_may_start_fresh(tmp_path):
    (tmp_path / "train.log").touch()
    assert preflight_checkpoint(tmp_path, task_pair_digest=_PAIR) is None
    with pytest.raises(CheckpointIntegrityError, match="no checkpoint"):
        preflight_checkpoint(tmp_path, task_pair_digest=_PAIR, require_checkpoint=True)


@pytest.mark.parametrize("damage", ["missing sidecar", "missing metadata", "step file", "pruned"])
def test_latest_invalid_step_blocks_fallback_to_older_checkpoint(tmp_path, damage):
    _commit(tmp_path, 2)
    if damage == "step file":
        (tmp_path / "step-10").touch()
    else:
        newest = _commit(tmp_path, 10)
        if damage == "missing sidecar":
            (newest / SIDECAR_NAME).unlink()
        elif damage == "missing metadata":
            (newest / ".metadata").unlink()
        else:
            (newest / "PRUNED_NOT_RESUMABLE.json").touch()
    with pytest.raises(CheckpointIntegrityError, match="step-10"):
        preflight_checkpoint(tmp_path, task_pair_digest=_PAIR)


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("deleted", "missing"),
        ("renamed", "unexpected"),
        ("truncated", "size"),
        ("overwritten", "checksum"),
        ("metadata", "checksum"),
    ],
)
def test_preflight_refuses_changed_dcp_files(tmp_path, damage, reason):
    path = _commit(tmp_path, 4)
    shard = path / "__0_0.distcp"
    if damage == "deleted":
        shard.unlink()
    elif damage == "renamed":
        shard.rename(path / "__0_1.distcp")
    elif damage == "truncated":
        shard.write_bytes(b"ab")
    elif damage == "overwritten":
        saved = shard.stat()
        shard.write_bytes(b"abd")
        os.utime(shard, ns=(saved.st_atime_ns, saved.st_mtime_ns))
    else:
        metadata = path / ".metadata"
        metadata.write_bytes(b"x" * metadata.stat().st_size)
    with pytest.raises(CheckpointIntegrityError, match=reason):
        preflight_checkpoint(tmp_path, task_pair_digest=_PAIR)


def test_checkpoint_from_another_bound_pair_is_rejected(tmp_path):
    _commit(tmp_path, 1)
    with pytest.raises(CheckpointIntegrityError, match="task pair"):
        preflight_checkpoint(tmp_path, task_pair_digest="b" * 64)


@pytest.mark.parametrize("operation", ["build", "verify", "preflight"])
@pytest.mark.parametrize("changed", [".metadata", "__0_0.distcp", "trainer.log"])
def test_scan_pins_already_read_files(tmp_path, monkeypatch, operation, changed):
    path = _commit(tmp_path, 4)
    manifest = json.loads((path / SIDECAR_NAME).read_bytes())[CHECKPOINT_INTEGRITY_KEY]
    original = integrity._file_receipt
    reads = []

    def read(file, expected, **kwargs):
        reads.append(file.name)
        if file.name == "__1_0.distcp":
            # Independent of filesystem timestamp precision. Replace the inode
            # after a completed read while preserving the path and byte count.
            victim = path / changed
            replacement = tmp_path / "replacement"
            replacement.write_bytes(b"x" * (victim.stat().st_size if victim.exists() else 1))
            replacement.replace(victim)
        return original(file, expected, **kwargs)

    monkeypatch.setattr(integrity, "_file_receipt", read)
    stats = {}

    def scan():
        if operation == "preflight":
            return preflight_checkpoint(tmp_path, task_pair_digest=_PAIR, hash_workers=1)
        if operation == "build":
            return build_checkpoint_integrity(path, hash_workers=1, scan_stats=stats)
        return verify_checkpoint_integrity(path, manifest, hash_workers=1, scan_stats=stats)

    if changed == "trainer.log":
        scan()
    else:
        with pytest.raises(CheckpointIntegrityError, match="changed"):
            scan()
        assert not stats
    assert reads == [".metadata", "__0_0.distcp", "__1_0.distcp"]


def test_preflight_pins_committed_cursor_during_shard_scan(tmp_path, monkeypatch):
    path = _commit(tmp_path, 4)
    sidecar = path / SIDECAR_NAME
    state = json.loads(sidecar.read_bytes())
    original = integrity._file_receipt

    def read(file, expected, **kwargs):
        if file.name == "__0_0.distcp":
            replacement = tmp_path / "updated"
            replacement.write_text(json.dumps(dict(state, data_cursor=5)))
            replacement.replace(sidecar)
        return original(file, expected, **kwargs)

    monkeypatch.setattr(integrity, "_file_receipt", read)
    with pytest.raises(CheckpointIntegrityError, match="sidecar changed"):
        preflight_checkpoint(tmp_path, task_pair_digest=_PAIR)
    assert json.loads(sidecar.read_bytes())["data_cursor"] == 5


@pytest.mark.parametrize("invalid", ["step", "manifest", "outside file"])
def test_sidecar_must_bind_the_step_and_safe_file_receipts(tmp_path, invalid):
    path = _commit(tmp_path, 1)
    sidecar_path = path / SIDECAR_NAME
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if invalid == "step":
        sidecar["policy_version"] = True
    elif invalid == "manifest":
        del sidecar[CHECKPOINT_INTEGRITY_KEY]
    else:
        files = sidecar[CHECKPOINT_INTEGRITY_KEY]["files"]
        files["../__0_0.distcp"] = files.pop("__0_0.distcp")
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="step-1"):
        preflight_checkpoint(tmp_path, task_pair_digest=_PAIR)


def test_builder_refuses_to_commit_without_each_writer_rank(tmp_path):
    path = _commit(tmp_path, 4)
    (path / "__0_0.distcp").unlink()
    with pytest.raises(CheckpointIntegrityError, match="shard ranks"):
        build_checkpoint_integrity(path, expected_rank_count=2)


def test_segmented_dcp_bound_copy_restores_every_part_and_rejects_missing_middle(tmp_path, monkeypatch):
    import torch
    import torch.distributed.checkpoint as dcp

    from titaninfra.checkpointing._writer import BoundedFileSystemWriter

    source = tmp_path / "source" / "step-7"
    source.mkdir(parents=True)
    monkeypatch.setattr(BoundedFileSystemWriter, "_shard_bytes", 32)
    tensors = {
        k: torch.arange(n, dtype=torch.float32) + n
        for k, n in (("model", 3), ("momentum", 5), ("draft", 9), ("draft_momentum", 8))
    }
    dcp.save({**tensors, "step": 7}, storage_writer=BoundedFileSystemWriter(source), no_dist=True)
    manifest = build_checkpoint_integrity(source, expected_rank_count=1)
    files = set(manifest["files"])
    assert len(files) == 4
    (middle,) = files - {".metadata", "__0_0_0.distcp", "__0_0.distcp"}
    verify_checkpoint_integrity(source, manifest)
    state = {
        "schema_version": 1,
        "state": "committed",
        "policy_version": 7,
        "task_pair_digest": _PAIR,
        CHECKPOINT_INTEGRITY_KEY: manifest,
    }
    (source / SIDECAR_NAME).write_text(json.dumps(state))
    target = tmp_path / "restored"
    integrity.copy_bound_checkpoint(source.parent, target, 7, task_pair_digest=_PAIR)
    assert preflight_checkpoint(target, task_pair_digest=_PAIR) == 7
    restored = {k: torch.empty_like(v) for k, v in tensors.items()} | {"step": 0}
    dcp.load(restored, checkpoint_id=target / "step-7", no_dist=True)
    assert restored["step"] == 7
    assert all(torch.equal(restored[k], v) for k, v in tensors.items())

    (source / middle).unlink()
    with pytest.raises(CheckpointIntegrityError, match="missing"):
        verify_checkpoint_integrity(source, manifest)
    with pytest.raises(CheckpointIntegrityError, match="missing"):
        integrity.copy_bound_checkpoint(source.parent, tmp_path / "partial", 7, task_pair_digest=_PAIR)
    assert not (tmp_path / "partial").exists()


def test_segmented_and_plain_shards_share_rank_accounting(tmp_path):
    path = _commit(tmp_path, 4)
    for name in ("__0_0_0.distcp", "__0_1358_0.distcp", "__1_1.distcp"):
        (path / name).write_bytes(b"abc")
    manifest = build_checkpoint_integrity(path, expected_rank_count=2)
    assert set(manifest["files"]) == {".metadata", *(p.name for p in path.glob("*.distcp"))}
    with pytest.raises(CheckpointIntegrityError, match="shard ranks"):
        build_checkpoint_integrity(path, expected_rank_count=5)
    (path / "__0_1358_0.distcp").write_bytes(b"bad")
    with pytest.raises(CheckpointIntegrityError, match="checksum mismatch"):
        verify_checkpoint_integrity(path, manifest)


@pytest.mark.parametrize(
    "extra,omit,reason",
    [
        ("__0_13_0.distcp", None, "incomplete DCP segments"),
        ("__0_0_0.distcp", "__0_0.distcp", "incomplete DCP segments"),
        ("__0_0_1.distcp", None, "unexpected DCP shard"),
        ("__0_0_0_0.distcp", None, "unexpected DCP shard"),
        ("__0_-1_0.distcp", None, "unexpected DCP shard"),
    ],
)
def test_segmented_dcp_rejects_bad_names_or_incomplete_rank_even_with_matching_receipts(tmp_path, extra, omit, reason):
    path = _commit(tmp_path, 4)
    manifest = json.loads((path / SIDECAR_NAME).read_bytes())[CHECKPOINT_INTEGRITY_KEY]
    files = manifest["files"]
    (path / extra).write_bytes(b"abc")
    files[extra] = files["__0_0.distcp"]
    if omit:
        (path / omit).unlink()
        del files[omit]
    with pytest.raises(CheckpointIntegrityError, match=reason):
        build_checkpoint_integrity(path, expected_rank_count=2)
    with pytest.raises(CheckpointIntegrityError, match=reason):
        verify_checkpoint_integrity(path, manifest)


def test_independent_draft_preflight_binds_versions_recipe_and_all_shard_bytes(tmp_path):
    from titaninfra.config import MTPConfig
    from titaninfra.rl.checkpoint_integrity import copy_bound_checkpoint
    from titaninfra.rl.inkling2_draft import MINI_DRAFT_SHA256, draft_recipe_sha256

    source = tmp_path / "committed"
    step_dir = _commit(source, 7)
    sidecar = step_dir / SIDECAR_NAME
    state = json.loads(sidecar.read_text())
    del state["task_pair_digest"]
    recipe = draft_recipe_sha256(MTPConfig(raw_model_path="/inputs/mini"))
    assert recipe == draft_recipe_sha256(MTPConfig(raw_model_path="/other-mount/mini"))
    assert recipe != draft_recipe_sha256(MTPConfig(raw_model_path="/inputs/mini", lr=1e-4))
    receipt = {"policy_version": 7, "draft_version": 6, "recipe_sha256": recipe, "asset_sha256": MINI_DRAFT_SHA256}
    binding = dict(task_pair_digest=None, draft_recipe_sha256=recipe)
    for bad in (
        {"policy_version": 6},
        {"draft_version": 8},
        {"draft_version": True},
        {"recipe_sha256": "a" * 64},
        {"asset_sha256": "b" * 64},
    ):
        sidecar.write_text(json.dumps(dict(state, inkling2_mtp=receipt | bad)))
        with pytest.raises(CheckpointIntegrityError, match="draft receipt"):
            preflight_checkpoint(source, **binding)
    sidecar.write_text(json.dumps(dict(state, inkling2_mtp=receipt)))
    assert preflight_checkpoint(source, **binding) == 7
    with pytest.raises(CheckpointIntegrityError, match="matching draft"):
        preflight_checkpoint(source, task_pair_digest=None)
    destination = tmp_path / "restored"
    copy_bound_checkpoint(source, destination, 7, **binding)
    (destination / "step-7" / "__0_0.distcp").write_bytes(b"bac")
    with pytest.raises(CheckpointIntegrityError, match="checksum mismatch"):
        preflight_checkpoint(destination, **binding)


@pytest.mark.parametrize(("workers", "effective"), [(None, 4), (1, 1), (16, 6)])
def test_checkpoint_operations_use_the_same_bounded_readback_pool(tmp_path, monkeypatch, workers, effective):
    path = _commit(tmp_path / "source", 7)
    for rank in range(2, 6):
        (path / f"__{rank}_0.distcp").write_bytes(bytes([rank]))
    sidecar_path = path / SIDECAR_NAME
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    receipt = build_checkpoint_integrity(path, hash_workers=1)
    sidecar[CHECKPOINT_INTEGRITY_KEY] = receipt
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    original_pool = integrity.ThreadPoolExecutor
    original_receipt = integrity._file_receipt
    pool_sizes = []
    reads = []

    def track_pool(*, max_workers):
        assert reads[-1] == ".metadata"
        pool_sizes.append(max_workers)
        return original_pool(max_workers=max_workers)

    def track_read(file, expected, **kwargs):
        reads.append(file.name)
        return original_receipt(file, expected, **kwargs)

    monkeypatch.setattr(integrity, "ThreadPoolExecutor", track_pool)
    monkeypatch.setattr(integrity, "_file_receipt", track_read)
    options = {} if workers is None else {"hash_workers": workers}
    target = tmp_path / "target"
    assert build_checkpoint_integrity(path, **options) == receipt
    verify_checkpoint_integrity(path, receipt, **options)
    assert preflight_checkpoint(path.parent, task_pair_digest=_PAIR, **options) == 7
    integrity.copy_bound_checkpoint(path.parent, target, 7, task_pair_digest=_PAIR, **options)
    # Build, verify, preflight, copy with source verification, independent destination readback.
    assert pool_sizes == [effective] * 5
    expected_names = sorted(receipt["files"])
    for index in range(0, len(reads), len(expected_names)):
        assert sorted(reads[index : index + len(expected_names)]) == expected_names
    assert len(reads) == 5 * len(expected_names)
    assert (target / path.name / SIDECAR_NAME).read_bytes() == sidecar_path.read_bytes()


@pytest.mark.parametrize("invalid", [True, False, 0, 17, 4.0, "4"])
def test_invalid_hash_workers_are_rejected_before_checkpoint_io(tmp_path, invalid):
    missing = tmp_path / "missing"
    target = tmp_path / "target"
    operations = [
        lambda: build_checkpoint_integrity(missing, hash_workers=invalid),
        lambda: verify_checkpoint_integrity(missing, None, hash_workers=invalid),
        lambda: preflight_checkpoint(missing, task_pair_digest=_PAIR, hash_workers=invalid),
        lambda: integrity.copy_bound_checkpoint(missing, target, 7, task_pair_digest=_PAIR, hash_workers=invalid),
    ]
    for operation in operations:
        with pytest.raises(ValueError, match="hash_workers must be an integer between 1 and 16"):
            operation()
    assert not target.exists()


@pytest.mark.parametrize("depth", [0, 3])
def test_prefetch_depth_reaches_only_shards_across_all_checkpoint_reads(tmp_path, monkeypatch, depth):
    path = _commit(tmp_path / "source", 7)
    manifest = json.loads((path / SIDECAR_NAME).read_bytes())[CHECKPOINT_INTEGRITY_KEY]
    target = tmp_path / "target"
    read_hash = integrity.read_checkpoint_hash
    reads = []

    def record(file, **options):
        reads.append((file.name, "prefetch_depth" in options, options.get("prefetch_depth")))
        return read_hash(file, **options)

    monkeypatch.setattr(integrity, "read_checkpoint_hash", record)
    options = {"prefetch_depth": depth, "hash_workers": 1}
    assert build_checkpoint_integrity(path, **options) == manifest
    verify_checkpoint_integrity(path, manifest, **options)
    assert preflight_checkpoint(path.parent, task_pair_digest=_PAIR, **options) == 7
    integrity.copy_bound_checkpoint(path.parent, target, 7, task_pair_digest=_PAIR, **options)

    expected = (True, depth) if depth else (False, None)
    for shard in ("__0_0.distcp", "__1_0.distcp"):
        assert [row[1:] for row in reads if row[0] == shard] == [expected] * 5
    assert all(row[1:] == (False, None) for row in reads if row[0] in {".metadata", SIDECAR_NAME})
    assert (target / path.name / SIDECAR_NAME).read_bytes() == (path / SIDECAR_NAME).read_bytes()


@pytest.mark.parametrize("invalid", [True, False, -1, 5, 3.0, "3", None])
def test_invalid_prefetch_depth_is_rejected_before_checkpoint_io(tmp_path, invalid):
    missing = tmp_path / "missing"
    target = tmp_path / "target"
    options = {"prefetch_depth": invalid}
    operations = [
        lambda: build_checkpoint_integrity(missing, **options),
        lambda: verify_checkpoint_integrity(missing, None, **options),
        lambda: preflight_checkpoint(missing, task_pair_digest=_PAIR, **options),
        lambda: integrity.copy_bound_checkpoint(missing, target, 7, task_pair_digest=_PAIR, **options),
    ]
    for operation in operations:
        with pytest.raises(ValueError, match="prefetch_depth"):
            operation()
    assert not target.exists()


@pytest.mark.parametrize("corrupt", ["source", "stage"])
def test_prefetch_refuses_to_publish_corrupt_checkpoint_copy(tmp_path, monkeypatch, corrupt):
    path = _commit(tmp_path / "source", 7)
    target = tmp_path / "target"
    read_hash = integrity.read_checkpoint_hash

    def corrupt_shard(file, **options):
        if file.name == "__0_0.distcp" and (file.parent == path) == (corrupt == "source"):
            assert options["prefetch_depth"] == 3
            file.write_bytes(b"def")
        return read_hash(file, **options)

    monkeypatch.setattr(integrity, "read_checkpoint_hash", corrupt_shard)
    with pytest.raises(CheckpointIntegrityError, match="checksum mismatch"):
        integrity.copy_bound_checkpoint(path.parent, target, 7, task_pair_digest=_PAIR, prefetch_depth=3)
    assert not target.exists()
    assert not list(tmp_path.glob(".resume-*"))


def test_optional_scan_statistics_cover_each_shard_without_changing_receipt(tmp_path, monkeypatch):
    path = _commit(tmp_path, 4)
    expected = build_checkpoint_integrity(path)
    counters = iter(({"read_bytes": 10, "rchar": 20}, {"read_bytes": 15, "rchar": 42}))
    monkeypatch.setattr(integrity, "_read_io_counters", lambda: next(counters))
    stats = {}
    assert build_checkpoint_integrity(path, expected_rank_count=2, hash_workers=2, scan_stats=stats) == expected
    assert set(stats) == {"shards", "process_read_bytes", "process_rchar"}
    assert stats["process_read_bytes"] == 5 and stats["process_rchar"] == 22
    assert set(stats["shards"]) == {"__0_0.distcp", "__1_0.distcp"}
    for timing in stats["shards"].values():
        assert set(timing) == {"seconds", "start_offset_seconds"}
        assert all(type(value) is float and value >= 0 for value in timing.values())
    # The optional probes are unused when callers do not request statistics.
    assert build_checkpoint_integrity(path) == expected
    verify_checkpoint_integrity(path, expected)


@pytest.mark.parametrize("fault", ["missing", "malformed", "counter reset"])
def test_scan_statistics_tolerate_unavailable_io_counters(tmp_path, monkeypatch, fault):
    path = _commit(tmp_path, 4)
    expected = build_checkpoint_integrity(path)
    read_text = integrity.Path.read_text
    rows = iter(("read_bytes: 12\nrchar: invalid\n", "read_bytes: 2\nrchar: 30\n"))

    def read_counters(file, *args, **kwargs):
        if file == integrity.Path("/proc/self/io"):
            if fault == "missing":
                raise FileNotFoundError(file)
            if fault == "malformed":
                return "read_bytes: invalid\nrchar: -1\n"
            return next(rows)
        return read_text(file, *args, **kwargs)

    monkeypatch.setattr(integrity.Path, "read_text", read_counters)
    stats = {}
    assert build_checkpoint_integrity(path, scan_stats=stats) == expected
    assert stats["process_read_bytes"] is None and stats["process_rchar"] is None
    assert len(stats["shards"]) == 2


@pytest.mark.parametrize("fault", ["shard read", "inventory"])
def test_failed_scan_does_not_publish_partial_statistics(tmp_path, monkeypatch, fault):
    path = _commit(tmp_path, 4)
    original = integrity._file_receipt

    def read_shard(file, expected):
        if file.name == "__1_0.distcp":
            if fault == "shard read":
                raise CheckpointIntegrityError("forced shard failure")
            (path / "__2_0.distcp").touch()
        return original(file, expected)

    monkeypatch.setattr(integrity, "_file_receipt", read_shard)
    stats = {}
    with pytest.raises(CheckpointIntegrityError, match="forced shard failure|inventory changed"):
        build_checkpoint_integrity(path, hash_workers=1, scan_stats=stats)
    assert stats == {}


def test_unavailable_scan_clock_does_not_prevent_sealing(tmp_path, monkeypatch):
    path = _commit(tmp_path, 4)
    expected = build_checkpoint_integrity(path)
    monkeypatch.setattr(integrity, "_scan_clock", lambda: None)
    stats = {}
    assert build_checkpoint_integrity(path, scan_stats=stats) == expected
    assert stats == {}


@pytest.mark.parametrize("sealed", [False, True])
def test_replay_copy_reads_each_source_and_destination_payload_once(tmp_path, monkeypatch, sealed):
    src = _commit(tmp_path / "source", 1)
    _commit(src.parent, 2)
    dst = tmp_path / "checkpoints" / "step-1"
    sidecar = src / SIDECAR_NAME
    expected = json.loads(sidecar.read_bytes())[CHECKPOINT_INTEGRITY_KEY]
    if not sealed:
        sidecar.write_text('{"state":"committed","policy_version":1}')
    original = integrity.read_checkpoint_hash
    reads = []

    def track(path, **kwargs):
        if path.name != SIDECAR_NAME:
            reads.append((path.name, path.parent == src, kwargs.get("sink") is not None))
        return original(path, **kwargs)

    monkeypatch.setattr(integrity, "read_checkpoint_hash", track)
    assert integrity.copy_checkpoint_for_replay(
        src, dst, sidecar=sidecar.read_bytes(), expected_rank_count=2,
    ) == expected
    assert sorted(reads) == sorted(
        (name, source, source) for name in expected["files"] for source in (True, False)
    )
    assert [p.name for p in dst.parent.iterdir()] == ["step-1"]
    for name in (*expected["files"], SIDECAR_NAME):
        assert (dst / name).read_bytes() == (src / name).read_bytes()
        assert not (dst / name).samefile(src / name)
    assert (src.parent / "step-2" / SIDECAR_NAME).exists()


@pytest.mark.parametrize("fault", ["staged", "sealed", "source", "cursor", "missing", "different", "write", "symlink"])
def test_failed_replay_copy_cannot_publish_checkpoint(tmp_path, monkeypatch, fault):
    src = _commit(tmp_path / "source", 1)
    dst = tmp_path / "checkpoints" / "step-1"
    raw = (src / SIDECAR_NAME).read_bytes()
    if fault == "sealed":
        (src / "__0_0.distcp").write_bytes(b"def")
    if fault == "different":
        raw += b" "
    if fault == "missing":
        (src / "__1_0.distcp").unlink()
    if fault == "symlink":
        (src / SIDECAR_NAME).rename(src / "old")
        (src / SIDECAR_NAME).symlink_to(src / "old")
    original = integrity.read_checkpoint_hash

    def fail_once(path, **kwargs):
        if path.name == "__0_0.distcp":
            if path.parent != src:
                if fault == "staged":
                    path.write_bytes(b"def")
                if fault == "source":
                    (src / "__1_0.distcp").write_bytes(b"later")
                if fault == "cursor":
                    (src / SIDECAR_NAME).write_bytes(raw + b" ")
            elif fault == "write":
                raise OSError("out of space")
        return original(path, **kwargs)

    monkeypatch.setattr(integrity, "read_checkpoint_hash", fail_once)
    with pytest.raises(CheckpointIntegrityError):
        integrity.copy_checkpoint_for_replay(src, dst, sidecar=raw, expected_rank_count=2)
    assert not dst.exists()
    assert not list(tmp_path.rglob(".resume-*"))


def test_replay_copy_cannot_overwrite_a_history(tmp_path):
    src = _commit(tmp_path / "source", 1)
    other = _commit(tmp_path / "resumed", 2)
    with pytest.raises(CheckpointIntegrityError):
        integrity.copy_checkpoint_for_replay(
            src, other.parent / "step-1", sidecar=(src / SIDECAR_NAME).read_bytes(), expected_rank_count=2,
        )
    assert not (other.parent / "step-1").exists()
    assert (other / "__0_0.distcp").read_bytes() == b"abc"


def test_replay_canonicalizes_archive_step_and_preserves_private_modes(tmp_path):
    src = _commit(tmp_path / "archive", 1)
    src = src.rename(src.with_name("step-01"))
    dst = tmp_path / "resumed" / "step-1"
    for path in src.iterdir():
        path.chmod(0o600)
    raw = (src / SIDECAR_NAME).read_bytes()
    receipt = integrity.copy_checkpoint_for_replay(src, dst, sidecar=raw, expected_rank_count=2)
    assert (dst / SIDECAR_NAME).read_bytes() == raw
    for name in (*receipt["files"], SIDECAR_NAME):
        assert (dst / name).stat().st_mode & 0o777 == 0o600
    assert dst.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("alias", [False, True])
def test_replay_cannot_fork_inside_source_history(tmp_path, alias):
    src = _commit(tmp_path / "source", 1)
    history = src.parent
    if alias:
        history = tmp_path / "alias"
        history.symlink_to(src.parent, target_is_directory=True)
    with pytest.raises(CheckpointIntegrityError, match="independent"):
        integrity.copy_checkpoint_for_replay(
            src, history / "branch" / "step-1", sidecar=(src / SIDECAR_NAME).read_bytes(), expected_rank_count=2,
        )
    assert set(src.parent.iterdir()) == {src}


@pytest.mark.parametrize("source, target", [("step-02", "step-1"), ("step-01", "step-01"), ("step-1", "step-2")])
def test_replay_rejects_wrong_or_noncanonical_destination(tmp_path, source, target):
    src = _commit(tmp_path / "source", 1)
    src = src.rename(src.with_name(source))
    with pytest.raises(CheckpointIntegrityError, match="same explicit checkpoint step"):
        integrity.copy_checkpoint_for_replay(
            src, tmp_path / "branch" / target, sidecar=(src / SIDECAR_NAME).read_bytes(), expected_rank_count=2,
        )
    assert not (tmp_path / "branch").exists()
