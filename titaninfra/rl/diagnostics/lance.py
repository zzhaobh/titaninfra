"""Opt-in local Lance draw archives. Only closed, complete deliveries can be replayed."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from titaninfra.rl.diagnostics.lance_records import LanceDraw, Rejections, encode_rows, metadata, restore
from titaninfra.rl.diagnostics.parquet import _BoundedRolloutWriter
from titaninfra.rl.types import RolloutGroup

_LEGACY_FORMAT = "titaninfra.rl.linear.v1"
_FORMAT = "titaninfra.rl.linear.v2"


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _versions():
    return {"schema": _FORMAT, "pylance": version("pylance"), "pyarrow": version("pyarrow")}


def _schema():
    import pyarrow as pa

    return pa.schema(
        [
            ("run_id", pa.string()),
            ("attempt", pa.int64()),
            ("draw", pa.int64()),
            ("group_id", pa.string()),
            ("sample_id", pa.string()),
            ("sibling", pa.int64()),
            ("turn_index", pa.int64()),
            ("request_id", pa.string()),
            ("status", pa.string()),
            ("prompt_token_ids", pa.list_(pa.int64())),
            ("completion_token_ids", pa.list_(pa.int64())),
            ("behavior_logprobs", pa.list_(pa.float64())),
            ("details", pa.string()),
        ]
    )


def _flatten(identity, draw, record, names):
    data = dict(record)
    columns = {name: data.pop(name) for name in names if name in data}
    return dict(run_id=identity["run_id"], attempt=identity["attempt"], draw=draw, **columns, details=_json(data))


def _inventory(folder: Path):
    """Seal all native Lance fragments, transactions and manifests before opening them."""
    _check(folder.is_dir() and not folder.is_symlink(), "missing or unsafe Lance part")
    files = {}
    for path in sorted(folder.rglob("*")):
        _check(not path.is_symlink(), "unsafe Lance member")
        if path.is_dir():
            continue
        _check(path.is_file(), "unexpected Lance member")
        with path.open("rb") as f:
            files[str(path.relative_to(folder))] = hashlib.file_digest(f, "sha256").hexdigest()
    _check(files, "empty Lance part")
    return files


def _identity(run_id, attempt, artifact_revision, processor_revision):
    _check(type(attempt) is int and attempt >= 1, "expected positive attempt")
    for field in (run_id, artifact_revision, processor_revision):
        _check(isinstance(field, str) and field.strip(), "missing Lance run or revision")
    return dict(
        run_id=run_id, attempt=attempt, artifact_revision=artifact_revision, processor_revision=processor_revision
    )


class RolloutLanceWriter(_BoundedRolloutWriter):
    """One local producer per attempt. No renderer, server or accelerator calls."""

    def __init__(
        self,
        run_dir: Path,
        capacity: int,
        *,
        run_id: str,
        attempt: int,
        artifact_revision: str,
        processor_revision: str,
    ):
        _check(type(capacity) is int and capacity >= 1, "invalid Lance queue capacity")
        self.identity = _identity(run_id, attempt, artifact_revision, processor_revision)
        self.versions = _versions()
        self._peak = 0
        self._submitted_set: set[int] = set()
        folder = Path(run_dir) / "rollout-lance"
        _check(not folder.is_symlink(), "unsafe Lance root")
        folder.mkdir(mode=0o700, exist_ok=True)
        self.media = folder / "media"
        _check(not self.media.is_symlink(), "unsafe Lance media")
        self.media.mkdir(mode=0o700, exist_ok=True)
        self._stored = {p.stem for p in self.media.glob("*.png")}
        super().__init__(folder, capacity, folder / f"delivery-{uuid4().hex}.json", "lance", begin_now=True)

    def submit(
        self,
        step: int,
        groups: tuple[RolloutGroup, ...],
        *,
        admitted: tuple[RolloutGroup, ...] | None,
        committed_version: int,
        optimizer_updated: bool,
        drawn_groups: int,
        committed: bool,
        rejections: Rejections | None = None,
        rank_by_group: Mapping[str, int] | None = None,
        index_by_group: Mapping[str, int] | None = None,
        columns: tuple[dict, ...] | None = None,
    ) -> None:
        if step in self._submitted_set:
            raise ValueError(f"duplicate Lance step {step}")
        draw = LanceDraw(
            step,
            tuple(groups),
            admitted,
            rejections,
            drawn_groups,
            committed,
            committed_version,
            optimizer_updated,
            dict(rank_by_group) if rank_by_group is not None else None,
            dict(index_by_group) if index_by_group is not None else None,
            columns=columns,
        )
        self._enqueue(step, draw)
        self._submitted_set.add(step)
        self._peak = max(self._peak, self._queue.qsize(), 1)

    @property
    def counts(self):
        return dict(
            **super().counts,
            lost_steps=sorted(self._failed_steps + self._skipped_steps),
            peak_depth=self._peak,
            bytes=sum(part["bytes"] for part in self._parts),
            delivery=f"rollout-lance/{self._index.name}",
        )

    def _report(self, aborted):
        report = dict(**super()._report(aborted), identity=self.identity, versions=self.versions, counts=self.counts)
        report["sha256"] = hashlib.sha256(_json(report).encode()).hexdigest()
        return report

    def _write(self, step, draw):
        import lance
        import pyarrow as pa

        records = encode_rows(draw, self.media, writing=True)
        schema = _schema()
        names = schema.names
        rows = [_flatten(self.identity, step, r, names) for r in records]
        table = pa.Table.from_pylist(rows, schema=schema)
        path = self.directory / f"step-{step:012d}-{uuid4().hex}.lance"
        lance.write_dataset(table, str(path), mode="create")
        files = _inventory(path)
        size = sum((path / name).stat().st_size for name in files)
        digests = {h for r in records for h in r.get("image_sha256", [])}
        size += sum((self.media / f"{h}.png").stat().st_size for h in digests - self._stored)
        self._stored.update(digests)
        return {
            "step": step,
            "path": path.name,
            "rows": len(rows),
            "files": files,
            "bytes": size,
            "draw": metadata(draw),
        }


def _load_part(folder, entry, identity) -> LanceDraw:
    import lance

    step = entry["step"]
    name = entry["path"]
    _check(re.fullmatch(rf"step-{step:012d}-[0-9a-f]{{32}}\.lance", name), "invalid Lance part name")
    path = folder / name
    _check(_inventory(path) == entry["files"], "corrupt Lance part")
    table = lance.dataset(str(path)).to_table()
    _check(table.schema.equals(_schema()) and table.num_rows == entry["rows"] > 0, "wrong Lance schema or extent")
    records = []
    for row in table.to_pylist():
        _check(
            row.pop("run_id") == identity["run_id"]
            and row.pop("attempt") == identity["attempt"]
            and row.pop("draw") == step,
            "wrong Lance row identity",
        )
        details = json.loads(row.pop("details"))
        records.append(dict(**row, **details))
    _check(step == entry["draw"]["step"], "wrong draw metadata")
    return replace(restore(records, entry["draw"], folder / "media"), identity=identity)


def read_rollout_lance(run_dir: Path, *, expected_steps: Iterable[int] | None = None) -> tuple[LanceDraw, ...]:
    """Validate the entire attempt before exposing any draw, including media and loss masks."""
    folder = Path(run_dir) / "rollout-lance"
    _check(folder.is_dir() and not folder.is_symlink(), "missing or unsafe Lance root")
    indexes = sorted(folder.glob("delivery-*.json"))
    _check(indexes and not any(folder.glob("*.pending")), "missing or pending Lance delivery")
    parts = {}
    identity = None
    versions = _versions()
    legacy = {**versions, "schema": _LEGACY_FORMAT}
    try:
        for index in indexes:
            _check(index.is_file() and not index.is_symlink(), "invalid Lance delivery")
            report = json.loads(index.read_bytes())
            digest = report.pop("sha256")
            _check(hashlib.sha256(_json(report).encode()).hexdigest() == digest, "corrupt Lance manifest")
            current = _identity(**report["identity"])
            if identity is None:
                identity = current
            _check(
                identity == current and report["version"] == 1 and report["versions"] in (versions, legacy),
                "Lance attempt, revision or schema mismatch",
            )
            _check(
                report["aborted"] is False and report["submitted"] and report["failed"] == report["skipped"] == [],
                "incomplete Lance delivery",
            )
            for step, part in zip(report["submitted"], report["parts"], strict=True):
                _check(
                    ("columns" in part["draw"]) == (report["versions"] == versions),
                    "Lance draw schema mismatch",
                )
                _check(
                    type(step) is int and step > 0 and part["step"] == step and step not in parts,
                    "invalid or duplicate Lance step",
                )
                parts[step] = part
        steps = sorted(parts)
        if expected_steps is not None:
            _check(steps == sorted(expected_steps), "missing or unexpected Lance steps")
        else:
            _check(steps[-1] - steps[0] + 1 == len(steps), "missing Lance steps")
        _check(set(folder.glob("*.lance")) == {folder / p["path"] for p in parts.values()}, "unindexed Lance data")
        result = tuple(_load_part(folder, parts[step], identity) for step in steps)
        _check(
            indexes == sorted(folder.glob("delivery-*.json")) and not any(folder.glob("*.pending")),
            "delivery changed during replay",
        )
        return result
    except (OSError, KeyError, TypeError, IndexError) as exc:
        raise ValueError("invalid Lance archive or missing media") from exc
