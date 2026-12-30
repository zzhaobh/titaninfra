"""Build and verify file receipts for committed, task-bound DCP checkpoints."""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from time import sleep as _settle_sleep
from typing import BinaryIO, TypedDict

from titaninfra.utils.atomic_directory import install
from titaninfra.utils.checkpoint_hash import CheckpointHashError, read_checkpoint_hash, validate_prefetch_depth
from titaninfra.utils.checkpoint_hash import _fingerprint as _fingerprint

SIDECAR_NAME = "rl_state.json"
CHECKPOINT_INTEGRITY_KEY = "checkpoint_integrity"
_STEP = re.compile(r"step-(0|[1-9][0-9]*)")
_SHARD = re.compile(r"__([0-9]+)_[0-9]+\.distcp")
_SEGMENT = re.compile(r"__(0|[1-9][0-9]*)_(?:0|[1-9][0-9]*)_0\.distcp")
_METADATA = ".metadata"
_PRUNED = "PRUNED_NOT_RESUMABLE.json"
_FileStamps = dict[str, tuple[int, int, int, int, int]]


class CheckpointIntegrityError(ValueError):
    """A bound checkpoint cannot be used as a committed barrier."""


class FileReceipt(TypedDict):
    size_bytes: int
    sha256: str


class CheckpointIntegrity(TypedDict):
    schema_version: int
    files: dict[str, FileReceipt]


def _checkpoint_files(step_dir: Path) -> set[str]:
    try:
        if not stat.S_ISDIR(step_dir.lstat().st_mode):
            raise CheckpointIntegrityError(f"checkpoint {step_dir} is not a directory")
        entries = {entry.name for entry in step_dir.iterdir()}
    except OSError as exc:
        raise CheckpointIntegrityError(f"cannot list checkpoint {step_dir}: {exc}") from exc
    if _PRUNED in entries:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} was pruned and cannot be resumed")
    return {name for name in entries if name == _METADATA or name.endswith(".distcp")}


def _file_stamps(step_dir: Path, names: set[str]) -> _FileStamps:
    try:
        return {name: _fingerprint((step_dir / name).lstat()) for name in names}
    except OSError as exc:
        if exc.filename == str(step_dir / SIDECAR_NAME):
            raise CheckpointIntegrityError(f"cannot read committed sidecar {step_dir / SIDECAR_NAME}") from exc
        raise CheckpointIntegrityError(f"cannot inspect checkpoint files in {step_dir}: {exc}") from exc


def _file_receipt(
    path: Path,
    expected: FileReceipt | None,
    *,
    sink: BinaryIO | None = None,
    prefetch_depth: int = 0,
) -> FileReceipt:
    prefetch_options = {"prefetch_depth": prefetch_depth} if prefetch_depth else {}
    try:
        size, sha256 = read_checkpoint_hash(
            path,
            expected_size=expected["size_bytes"] if expected is not None else None,
            expected_sha256=expected["sha256"] if expected is not None else None,
            nonempty=path.name == _METADATA,
            sink=sink,
            **prefetch_options,
        )
    except CheckpointHashError as exc:
        raise CheckpointIntegrityError(str(exc)) from exc
    return {"size_bytes": size, "sha256": sha256}


def _validate_hash_workers(hash_workers: int) -> None:
    if type(hash_workers) is not int or not 1 <= hash_workers <= 16:
        raise ValueError("hash_workers must be an integer between 1 and 16")


def _read_io_counters() -> dict[str, int]:
    """Read optional Linux process-wide I/O counters; unsupported hosts return no counters."""
    counters = {}
    try:
        for row in Path("/proc/self/io").read_text().splitlines():
            name, _, value = row.partition(":")
            if name in ("read_bytes", "rchar"):
                try:
                    count = int(value)
                except ValueError:
                    continue
                if count >= 0:
                    counters[name] = count
    except Exception:
        # This optional probe must never affect checkpoint verification.
        return {}
    return counters


def _counter_delta(before: dict[str, int], after: dict[str, int], name: str) -> int | None:
    if name in before and name in after and after[name] >= before[name]:
        return after[name] - before[name]
    return None


def _scan_clock() -> float | None:
    try:
        return time.monotonic()
    except Exception:
        return None


def _receipt_files(
    step_dir: Path,
    names: set[str],
    expected: dict[str, FileReceipt],
    *,
    hash_workers: int,
    scan_stats: dict | None = None,
    copy_to: Path | None = None,
    prefetch_depth: int = 0,
    prepared: _FileStamps | None = None,
) -> dict[str, FileReceipt]:
    def read_file(name: str) -> FileReceipt:
        path = step_dir / name
        prefetch_options = {"prefetch_depth": prefetch_depth} if prefetch_depth and path.suffix == ".distcp" else {}
        if copy_to is None:
            return _file_receipt(path, expected.get(name), **prefetch_options)
        with (copy_to / name).open("xb") as sink:
            return _file_receipt(path, expected.get(name), sink=sink, **prefetch_options)

    # The per-file check ends when that descriptor closes. Pin earlier files
    # until the slowest reader finishes, without another pass over shard bytes.
    before = _file_stamps(step_dir, names)
    if prepared is not None and before != prepared:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} changed before the integrity scan")
    scan_start = _scan_clock() if scan_stats is not None else None
    io_before = _read_io_counters() if scan_start is not None else {}
    # Filter metadata first so a failure there avoids reading any large shards.
    files = {_METADATA: read_file(_METADATA)}
    shards = sorted(names - {_METADATA})

    def read_shard(name: str) -> tuple[FileReceipt, dict[str, float] | None]:
        started = _scan_clock() if scan_start is not None else None
        receipt = read_file(name)
        finished = _scan_clock() if started is not None else None
        timing = None
        if scan_start is not None and started is not None and finished is not None:
            timing = {"seconds": finished - started, "start_offset_seconds": started - scan_start}
        return receipt, timing

    timings = {}
    with ThreadPoolExecutor(max_workers=min(hash_workers, len(shards))) as pool:
        for name, (receipt, timing) in zip(shards, pool.map(read_shard, shards), strict=True):
            files[name] = receipt
            if timing is not None:
                timings[name] = timing
    if _checkpoint_files(step_dir) != names:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} file inventory changed while being read")
    after = _file_stamps(step_dir, names)
    if before != after:
        # Keep checkpoint_hash._fingerprint order. Report the two original observations without a third stat.
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        changes = {
            name: {
                key: {"before": old, "after": new}
                for key, old, new in zip(fields, before[name], after[name], strict=True)
                if old != new
            }
            for name in sorted(names)
            if before[name] != after[name]
        }
        raise CheckpointIntegrityError(
            f"checkpoint {step_dir} files changed during the integrity scan: changed_stamps={json.dumps(changes)}"
        )
    if scan_stats is not None and len(timings) == len(shards):
        io_after = _read_io_counters()
        scan_stats.update(
            shards=timings,
            process_read_bytes=_counter_delta(io_before, io_after, "read_bytes"),
            process_rchar=_counter_delta(io_before, io_after, "rchar"),
        )
    return files


def _writer_files(step_dir: Path, expected_rank_count: int | None) -> set[str]:
    names = _checkpoint_files(step_dir)
    if _METADATA not in names:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} is missing {_METADATA}")
    _validate_shards(step_dir, names, expected_rank_count)
    return names


def _validate_shards(step_dir: Path, names: set[str], expected_rank_count: int | None) -> None:
    """BoundedFileSystemWriter numbers earlier parts by item offset and keeps the native final shard."""
    ranks = set()
    for name in names - {_METADATA}:
        match = _SHARD.fullmatch(name)
        if match is not None:
            ranks.add(int(match[1]))
            continue
        segment = _SEGMENT.fullmatch(name)
        if segment is None:
            raise CheckpointIntegrityError(f"checkpoint {step_dir} has an unexpected DCP shard {name}")
        rank = segment[1]
        # Offsets can have gaps. The committed inventory pins every intermediate file.
        if f"__{rank}_0_0.distcp" not in names or f"__{rank}_0.distcp" not in names:
            raise CheckpointIntegrityError(f"checkpoint {step_dir} has incomplete DCP segments for rank {rank}")
    if not ranks or (expected_rank_count is not None and ranks != set(range(expected_rank_count))):
        raise CheckpointIntegrityError(f"checkpoint {step_dir} is incomplete: found DCP shard ranks {sorted(ranks)}")


def _on_efc(step_dir: Path) -> bool:
    """Match the actual Linux device, including bind mounts, independently of the path prefix."""
    try:
        device = step_dir.stat().st_dev
        number = f"{os.major(device)}:{os.minor(device)}".encode()
        with Path("/proc/self/mountinfo").open("rb") as mounts:
            return any(b" - fuse.aliyun-alinas-efc " in line and line.split(maxsplit=3)[2] == number for line in mounts)
    except (AttributeError, OSError):
        return False


def _prepare_efc_write(step_dir: Path, names: set[str]) -> tuple[_FileStamps, dict[str, FileReceipt]]:
    """Bind the freshly renamed DCP metadata before the first scan on EFC."""
    initial = _file_stamps(step_dir, names)
    metadata = initial[_METADATA]
    if metadata[4] <= metadata[3]:
        return initial, {}

    # EFC can initially report the local rename time, then return the original
    # mtime as ctime. Only accept that exact transition before the scan, and
    # only with identical metadata bytes. Never retry an integrity failure.
    anchor = _file_receipt(step_dir / _METADATA, None)
    refreshed = {**initial, _METADATA: (*metadata[:4], metadata[3])}
    # Bound the wait even when ctime is legitimately newer. A stable file
    # still has to pass the full scan, including the original metadata hash.
    current = initial
    for _ in range(45):
        _settle_sleep(1)
        current = _file_stamps(step_dir, names)
        if current == refreshed:
            break
        if current != initial:
            raise CheckpointIntegrityError(f"checkpoint {step_dir} changed while awaiting metadata refresh")
    if _checkpoint_files(step_dir) != names:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} inventory changed before the integrity scan")
    return current, {_METADATA: anchor}


def build_checkpoint_integrity(
    step_dir: Path,
    *,
    expected_rank_count: int | None = None,
    hash_workers: int = 4,
    scan_stats: dict | None = None,
    prefetch_depth: int = 0,
) -> CheckpointIntegrity:
    """Record regular files after the coordinated, synchronous DCP save returns.

    Optional scan statistics are process-local diagnostics, outside the portable receipt.
    """
    _validate_hash_workers(hash_workers)
    validate_prefetch_depth(prefetch_depth)
    names = _writer_files(step_dir, expected_rank_count)
    prepared, expected = _prepare_efc_write(step_dir, names) if _on_efc(step_dir) else (None, {})
    files = _receipt_files(
        step_dir,
        names,
        expected,
        hash_workers=hash_workers,
        scan_stats=scan_stats,
        prefetch_depth=prefetch_depth,
        prepared=prepared,
    )
    return {"schema_version": 1, "files": files}


def verify_checkpoint_integrity(
    step_dir: Path,
    manifest: object,
    *,
    hash_workers: int = 4,
    scan_stats: dict | None = None,
    prefetch_depth: int = 0,
) -> None:
    """Verify DCP bytes and filenames against the portable committed receipt."""
    _validate_hash_workers(hash_workers)
    validate_prefetch_depth(prefetch_depth)
    files = _validated_inventory(step_dir, manifest)
    _receipt_files(
        step_dir, set(files), files, hash_workers=hash_workers, scan_stats=scan_stats, prefetch_depth=prefetch_depth
    )


def _validated_inventory(step_dir: Path, manifest: object) -> dict[str, FileReceipt]:
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} has no valid integrity manifest")
    files = manifest.get("files")
    if manifest["schema_version"] != 1 or not isinstance(files, dict) or _METADATA not in files or len(files) < 2:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} has an invalid file inventory in its integrity manifest")
    for name, receipt in files.items():
        if (
            not isinstance(name, str)
            or not isinstance(receipt, dict)
            or type(receipt.get("size_bytes")) is not int
            or receipt["size_bytes"] < 0
            or not isinstance(receipt.get("sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"]) is None
        ):
            raise CheckpointIntegrityError(f"checkpoint {step_dir} has an invalid file receipt for {name!r}")
    names = _checkpoint_files(step_dir)
    if names != files.keys():
        missing = sorted(files.keys() - names)
        unexpected = sorted(names - files.keys())
        raise CheckpointIntegrityError(
            f"checkpoint {step_dir} file inventory mismatch (missing={missing}, unexpected={unexpected})"
        )
    _validate_shards(step_dir, names, None)
    return files


def bound_resume_location(path: Path) -> tuple[Path, int | None]:
    """Distinguish a canonical explicit step path from a checkpoint root."""
    if match := _STEP.fullmatch(path.name):
        return path.parent, int(match[1])
    return path, None


def latest_checkpoint_step(root: Path) -> int | None:
    """Find the highest step even if its on-disk checkpoint is incomplete."""
    try:
        return max((int(match[1]) for entry in root.iterdir() if (match := _STEP.fullmatch(entry.name))), default=None)
    except FileNotFoundError as exc:
        if root.is_symlink():
            raise CheckpointIntegrityError(f"checkpoint root {root} points to a missing directory") from exc
        return None
    except OSError as exc:
        raise CheckpointIntegrityError(f"cannot list checkpoint root {root}: {exc}") from exc


def preflight_checkpoint(
    root: Path,
    *,
    task_pair_digest: str | None,
    require_checkpoint: bool = False,
    step: int | None = None,
    draft_recipe_sha256: str | None = None,
    mini_dist_muon_sha256: str | None = None,
    kimi_vl_dist_muon_sha256: str | None = None,
    hash_workers: int = 4,
    prefetch_depth: int = 0,
) -> int | None:
    """Verify an explicit bound step or fail closed on the newest step in a root."""
    _validate_hash_workers(hash_workers)
    validate_prefetch_depth(prefetch_depth)
    if step is None:
        step = latest_checkpoint_step(root)
    if step is None:
        if require_checkpoint:
            raise CheckpointIntegrityError(f"checkpoint root {root} has no checkpoint to resume")
        return None
    step_dir = root / f"step-{step}"
    _checkpoint_files(step_dir)
    # An empty draw can advance the cursor while reusing the same DCP files.
    before = _file_stamps(step_dir, {SIDECAR_NAME})
    _, sidecar = _bound_sidecar(
        step_dir, step, task_pair_digest, draft_recipe_sha256, mini_dist_muon_sha256, kimi_vl_dist_muon_sha256
    )
    verify_checkpoint_integrity(
        step_dir, sidecar.get(CHECKPOINT_INTEGRITY_KEY), hash_workers=hash_workers, prefetch_depth=prefetch_depth
    )
    if before != _file_stamps(step_dir, {SIDECAR_NAME}):
        raise CheckpointIntegrityError(f"checkpoint {step_dir} sidecar changed during preflight")
    return step


def _bound_sidecar(
    step_dir: Path, step: int, task_pair_digest: str | None, draft_recipe_sha256: str | None,
    mini_dist_muon_sha256: str | None = None,
    kimi_vl_dist_muon_sha256: str | None = None,
) -> tuple[bytes, dict]:
    """Read a step directory already checked by preflight or the copy snapshot."""
    from titaninfra.rl.lineage import validate_stream_cursor

    sidecar_path = step_dir / SIDECAR_NAME
    try:
        raw = BytesIO()
        read_checkpoint_hash(sidecar_path, sink=raw)
        sidecar = json.loads(raw.getvalue().decode("utf-8"))
    except (CheckpointHashError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckpointIntegrityError(f"cannot read committed sidecar {sidecar_path}: {exc}") from exc
    if (
        not isinstance(sidecar, dict)
        or type(sidecar.get("schema_version")) is not int
        or sidecar["schema_version"] != 1
        or sidecar.get("state") != "committed"
        or type(sidecar.get("policy_version")) is not int
        or not 0 < step == sidecar["policy_version"]
    ):
        raise CheckpointIntegrityError(f"checkpoint {step_dir} has an invalid committed sidecar")
    try:
        validate_stream_cursor(sidecar)
    except ValueError as exc:
        raise CheckpointIntegrityError(f"checkpoint {step_dir}: {exc}") from exc
    draft = sidecar.get("inkling2_mtp")
    if draft_recipe_sha256 is not None:
        from titaninfra.rl.inkling2_draft import MINI_DRAFT_SHA256

        if (
            not isinstance(draft, dict)
            or draft.get("recipe_sha256") != draft_recipe_sha256
            or draft.get("asset_sha256") != MINI_DRAFT_SHA256
            or type(draft.get("policy_version")) is not int
            or draft["policy_version"] != step
            or type(draft.get("draft_version")) is not int
            or not 0 <= draft["draft_version"] <= step
        ):
            raise CheckpointIntegrityError(f"checkpoint {step_dir} has a different or missing draft receipt")
    elif draft is not None or (
        task_pair_digest is None and mini_dist_muon_sha256 is None and kimi_vl_dist_muon_sha256 is None
    ):
        raise CheckpointIntegrityError(
            f"checkpoint {step_dir} requires a matching draft, task binding or DistMuon optimizer"
        )
    if sidecar.get("task_pair_digest") != task_pair_digest:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} belongs to a different task pair")
    if kimi_vl_dist_muon_sha256 is not None or "kimi_vl_dist_muon_sha256" in sidecar:
        if (
            mini_dist_muon_sha256 is not None
            or not isinstance(kimi_vl_dist_muon_sha256, str)
            or not re.fullmatch("[0-9a-f]{64}", kimi_vl_dist_muon_sha256)
            or sidecar.get("kimi_vl_dist_muon_sha256") != kimi_vl_dist_muon_sha256
        ):
            raise CheckpointIntegrityError(f"checkpoint {step_dir} has a different Kimi-VL DistMuon optimizer")
    if mini_dist_muon_sha256 is not None or "mini_dist_muon_sha256" in sidecar:
        if (
            not isinstance(mini_dist_muon_sha256, str)
            or not re.fullmatch("[0-9a-f]{64}", mini_dist_muon_sha256)
            or sidecar.get("mini_dist_muon_sha256") != mini_dist_muon_sha256
        ):
            raise CheckpointIntegrityError(f"checkpoint {step_dir} has a different Mini DistMuon optimizer")
    return raw.getvalue(), sidecar


def _snapshot(step_dir: Path) -> dict:
    # An empty draw can advance just the sidecar. Check the entire selected
    # generation again after the independently verified copy is complete.
    return _file_stamps(step_dir, _checkpoint_files(step_dir) | {".", SIDECAR_NAME})


def _publish_copy(stage: Path, target: Path, *, new_root: bool) -> None:
    if new_root:
        # Claim the entire fresh history in one operation, including its step name.
        install(stage.parent, target)
        return
    # Pre-created roots may contain unrelated files. Serialize cooperating
    # restorers across step names without adding files to the checkpoint root.
    import fcntl

    fd = os.open(target, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if latest_checkpoint_step(target) is not None or not os.path.samestat(os.fstat(fd), target.stat()):
            raise CheckpointIntegrityError(f"resume destination {target} changed during copy")
        install(stage, target / stage.name)
    finally:
        os.close(fd)


def _stage_checkpoint(
    source: Path,
    stage: Path,
    sidecar: bytes,
    names: set[str],
    expected: dict[str, FileReceipt],
    *,
    hash_workers: int,
    prefetch_depth: int,
) -> CheckpointIntegrity:
    stage.parent.mkdir(mode=0o700)
    stage.mkdir(mode=0o700)
    files = _receipt_files(
        source, names, expected, hash_workers=hash_workers, copy_to=stage, prefetch_depth=prefetch_depth
    )
    with (stage / SIDECAR_NAME).open("xb") as stream:
        if stream.write(sidecar) != len(sidecar):
            raise CheckpointIntegrityError(f"short write of checkpoint sidecar at {stage}")
    for name in (*files, SIDECAR_NAME):
        (stage / name).chmod((source / name).lstat().st_mode & 0o777)
    return {"schema_version": 1, "files": files}


def copy_bound_checkpoint(
    source: Path,
    target: Path,
    step: int,
    *,
    task_pair_digest: str | None,
    draft_recipe_sha256: str | None = None,
    mini_dist_muon_sha256: str | None = None,
    kimi_vl_dist_muon_sha256: str | None = None,
    hash_workers: int = 4,
    prefetch_depth: int = 0,
) -> None:
    """Verify while copying, then independently read back the staged checkpoint."""
    _validate_hash_workers(hash_workers)
    validate_prefetch_depth(prefetch_depth)
    src = source / f"step-{step}"
    dst = target / src.name
    try:
        if latest_checkpoint_step(target) is not None:
            raise CheckpointIntegrityError(f"resume destination {target} already contains a checkpoint history")
        before = _snapshot(src)
        raw, sidecar = _bound_sidecar(
            src, step, task_pair_digest, draft_recipe_sha256, mini_dist_muon_sha256, kimi_vl_dist_muon_sha256
        )
        files = _validated_inventory(src, sidecar.get(CHECKPOINT_INTEGRITY_KEY))
        new_root = not target.exists()
        parent = target.parent if new_root else target
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix=".resume-") as scratch:
            stage = Path(scratch) / "history" / src.name
            _stage_checkpoint(
                src, stage, raw, set(files), files, hash_workers=hash_workers, prefetch_depth=prefetch_depth
            )
            copied = _snapshot(stage)
            staged_raw, _ = _bound_sidecar(
                stage, step, task_pair_digest, draft_recipe_sha256, mini_dist_muon_sha256, kimi_vl_dist_muon_sha256
            )
            if staged_raw != raw:
                raise CheckpointIntegrityError(f"checkpoint sidecar changed during copy to {dst}")
            verify_checkpoint_integrity(
                stage, sidecar[CHECKPOINT_INTEGRITY_KEY], hash_workers=hash_workers, prefetch_depth=prefetch_depth
            )
            if before != _snapshot(src) or copied != _snapshot(stage):
                raise CheckpointIntegrityError(f"checkpoint {src} or its copy changed during verification")
            if latest_checkpoint_step(target) is not None:
                raise CheckpointIntegrityError(f"resume destination {target} received another checkpoint")
            _publish_copy(stage, target, new_root=new_root)
    except OSError as exc:
        raise CheckpointIntegrityError(f"cannot copy checkpoint {src} to destination {dst}: {exc}") from exc


def copy_checkpoint_for_replay(
    source: Path,
    destination: Path,
    *,
    sidecar: bytes,
    expected_rank_count: int,
    hash_workers: int = 4,
    prefetch_depth: int = 0,
) -> CheckpointIntegrity:
    """Fork one archived step whose lineage the replay driver has already checked.

    Older archives lack a payload receipt. Generate one in the same pass
    that writes the private copy. When present, also enforce the original
    receipt. Always read back the copy before making it visible.
    """
    _validate_hash_workers(hash_workers)
    validate_prefetch_depth(prefetch_depth)
    target = destination.parent
    # Old archives may use step-01. Publish only the canonical step-1
    # spelling that the loader will select from this private history.
    step = _STEP.fullmatch(destination.name)
    if step is None or not re.fullmatch(r"step-0*" + step[1], source.name):
        raise CheckpointIntegrityError("replay requires the same explicit checkpoint step")
    if target.exists() or target.is_symlink() or target.resolve().is_relative_to(source.parent.resolve()):
        raise CheckpointIntegrityError(f"replay requires a fresh, independent history at {target}")
    try:
        before = _snapshot(source)
        raw = BytesIO()
        read_checkpoint_hash(source / SIDECAR_NAME, sink=raw)
        if raw.getvalue() != sidecar:
            raise CheckpointIntegrityError("replay source sidecar changed")
        state = json.loads(sidecar)
        if (
            not isinstance(state, dict)
            or state.get("state") != "committed"
            or type(state.get("policy_version")) is not int
            or destination.name != f"step-{state['policy_version']}"
        ):
            raise CheckpointIntegrityError("replay sidecar does not identify the committed step")
        names = _writer_files(source, expected_rank_count)
        expected = (
            _validated_inventory(source, state[CHECKPOINT_INTEGRITY_KEY]) if CHECKPOINT_INTEGRITY_KEY in state else {}
        )
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".resume-") as scratch:
            stage = Path(scratch) / "history" / destination.name
            receipt = _stage_checkpoint(
                source, stage, sidecar, names, expected, hash_workers=hash_workers, prefetch_depth=prefetch_depth
            )
            copied = _snapshot(stage)
            verify_checkpoint_integrity(stage, receipt, hash_workers=hash_workers, prefetch_depth=prefetch_depth)
            if (stage / SIDECAR_NAME).read_bytes() != sidecar:
                raise CheckpointIntegrityError("replay copy has a different sidecar")
            if before != _snapshot(source) or copied != _snapshot(stage):
                raise CheckpointIntegrityError("replay checkpoint changed during verification")
            _publish_copy(stage, target, new_root=True)
            return receipt
    except (OSError, CheckpointHashError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckpointIntegrityError(f"cannot stage replay from {source} to {destination}: {exc}") from exc
