"""Build and verify file receipts for committed, task-bound DCP checkpoints."""

from __future__ import annotations

import json
import re
import shutil
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

from titaninfra.utils.checkpoint_hash import CheckpointHashError, read_checkpoint_hash
from titaninfra.utils.checkpoint_hash import _fingerprint as _fingerprint

SIDECAR_NAME = "rl_state.json"
CHECKPOINT_INTEGRITY_KEY = "checkpoint_integrity"
_STEP = re.compile(r"step-(0|[1-9][0-9]*)")
_SHARD = re.compile(r"__([0-9]+)_[0-9]+\.distcp")
_METADATA = ".metadata"
_PRUNED = "PRUNED_NOT_RESUMABLE.json"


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


def _file_receipt(path: Path, expected: FileReceipt | None) -> FileReceipt:
    try:
        size, sha256 = read_checkpoint_hash(
            path,
            expected_size=expected["size_bytes"] if expected is not None else None,
            expected_sha256=expected["sha256"] if expected is not None else None,
            nonempty=path.name == _METADATA,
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
) -> dict[str, FileReceipt]:
    scan_start = _scan_clock() if scan_stats is not None else None
    io_before = _read_io_counters() if scan_start is not None else {}
    # Filter metadata first so a failure there avoids reading any large shards.
    files = {_METADATA: _file_receipt(step_dir / _METADATA, expected.get(_METADATA))}
    shards = sorted(names - {_METADATA})

    def read_shard(name: str) -> tuple[FileReceipt, dict[str, float] | None]:
        started = _scan_clock() if scan_start is not None else None
        receipt = _file_receipt(step_dir / name, expected.get(name))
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
    if scan_stats is not None and len(timings) == len(shards):
        io_after = _read_io_counters()
        scan_stats.update(
            shards=timings,
            process_read_bytes=_counter_delta(io_before, io_after, "read_bytes"),
            process_rchar=_counter_delta(io_before, io_after, "rchar"),
        )
    return files


def build_checkpoint_integrity(
    step_dir: Path, *, expected_rank_count: int | None = None, hash_workers: int = 4, scan_stats: dict | None = None
) -> CheckpointIntegrity:
    """Record regular files after the coordinated, synchronous DCP save returns.

    Optional scan statistics are process-local diagnostics, outside the portable receipt.
    """
    _validate_hash_workers(hash_workers)
    names = _checkpoint_files(step_dir)
    if _METADATA not in names:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} is missing {_METADATA}")
    ranks = set()
    for name in names - {_METADATA}:
        match = _SHARD.fullmatch(name)
        if match is None:
            raise CheckpointIntegrityError(f"checkpoint {step_dir} has an unexpected DCP shard {name}")
        ranks.add(int(match[1]))
    if not ranks or (expected_rank_count is not None and ranks != set(range(expected_rank_count))):
        raise CheckpointIntegrityError(f"checkpoint {step_dir} is incomplete: found DCP shard ranks {sorted(ranks)}")
    files = _receipt_files(step_dir, names, {}, hash_workers=hash_workers, scan_stats=scan_stats)
    return {"schema_version": 1, "files": files}


def verify_checkpoint_integrity(step_dir: Path, manifest: object, *, hash_workers: int = 4) -> None:
    """Verify DCP bytes and filenames against the portable committed receipt."""
    _validate_hash_workers(hash_workers)
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} has no valid integrity manifest")
    files = manifest.get("files")
    if manifest["schema_version"] != 1 or not isinstance(files, dict) or _METADATA not in files or len(files) < 2:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} has an invalid file inventory in its integrity manifest")
    for name, receipt in files.items():
        if (
            not isinstance(name, str)
            or (name != _METADATA and _SHARD.fullmatch(name) is None)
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
    _receipt_files(step_dir, names, files, hash_workers=hash_workers)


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
    hash_workers: int = 4,
) -> int | None:
    """Verify an explicit bound step or fail closed on the newest step in a root."""
    _validate_hash_workers(hash_workers)
    if step is None:
        step = latest_checkpoint_step(root)
    if step is None:
        if require_checkpoint:
            raise CheckpointIntegrityError(f"checkpoint root {root} has no checkpoint to resume")
        return None
    step_dir = root / f"step-{step}"
    _checkpoint_files(step_dir)
    sidecar_path = step_dir / SIDECAR_NAME
    try:
        if not stat.S_ISREG(sidecar_path.lstat().st_mode):
            raise CheckpointIntegrityError(f"committed sidecar {sidecar_path} must be a regular file")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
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
    elif draft is not None or task_pair_digest is None:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} requires a matching draft or task binding")
    if sidecar.get("task_pair_digest") != task_pair_digest:
        raise CheckpointIntegrityError(f"checkpoint {step_dir} belongs to a different task pair")
    verify_checkpoint_integrity(step_dir, sidecar.get(CHECKPOINT_INTEGRITY_KEY), hash_workers=hash_workers)
    return step


def copy_bound_checkpoint(
    source: Path,
    target: Path,
    step: int,
    *,
    task_pair_digest: str | None,
    draft_recipe_sha256: str | None = None,
    hash_workers: int = 4,
) -> None:
    """Copy a verified checkpoint to a new directory before creating trainer ranks."""
    _validate_hash_workers(hash_workers)
    src = source / f"step-{step}"
    dst = target / src.name
    files = _checkpoint_files(src)
    try:
        target.mkdir(parents=True, exist_ok=True)
        dst.mkdir()
    except OSError as exc:
        raise CheckpointIntegrityError(f"cannot reserve checkpoint destination {dst}: {exc}") from exc
    try:
        for name in sorted(files):
            shutil.copy2(src / name, dst / name, follow_symlinks=False)
        shutil.copy2(src / SIDECAR_NAME, dst / SIDECAR_NAME, follow_symlinks=False)
        if latest_checkpoint_step(target) != step:
            raise CheckpointIntegrityError(f"resume destination {target} received a later checkpoint")
        preflight_checkpoint(
            target,
            task_pair_digest=task_pair_digest,
            step=step,
            draft_recipe_sha256=draft_recipe_sha256,
            hash_workers=hash_workers,
        )
    except BaseException:
        shutil.rmtree(dst)
        raise
