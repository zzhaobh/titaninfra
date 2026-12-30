"""Bounded, single-producer export of resolved training groups."""

import hashlib
import json
import logging
import os
import re
from itertools import chain
from pathlib import Path
from queue import Full, Queue
from threading import Thread
from uuid import uuid4

from titaninfra.rl.diagnostics.rollouts import _records
from titaninfra.rl.types import BridgeAction, RolloutGroup

logger = logging.getLogger(__name__)
_JSON = ("message", "message_mask", "reward_breakdown", "environment_score", "stop_reason")
_SPEC_DECODE_METRICS = "spec_decode_metrics"


def _table(step, groups, artifacts, *, prompt_mode="full"):
    import pyarrow as pa

    schema = pa.schema(
        [
            ("step", pa.int64()),
            ("group_id", pa.string()),
            ("sample_id", pa.string()),
            ("rollout_index", pa.int64()),
            ("policy_version", pa.int64()),
            ("status", pa.string()),
            ("reward", pa.float64()),
            ("rollout_id", pa.string()),
            ("request_id", pa.string()),
            ("turn_index", pa.int64()),
            ("query_start", pa.int64()),
            ("bridge_action", pa.string()),
            ("prompt_prefix_len", pa.int64()),
            ("prompt_token_ids", pa.list_(pa.int64())),
            ("completion_token_ids", pa.list_(pa.int64())),
            ("behavior_logprobs", pa.list_(pa.float64())),
            ("finish_reason", pa.string()),
            ("provenance", pa.string()),
            ("completion_policy_version", pa.int64()),
            ("weight_version_spans", pa.list_(pa.list_(pa.int64()))),
            ("token_scales", pa.list_(pa.float64())),
            ("image_sha256", pa.list_(pa.string())),
            ("routed_experts", pa.string()),
            *((key, pa.string()) for key in _JSON),
        ]
    )
    delta = prompt_mode == "delta"
    if delta:
        schema = schema.append(pa.field("prompt_delta_ids", pa.list_(pa.int64()))).append(
            pa.field("prompt_format", pa.string())
        )
    records = _records(groups, record_artifacts=artifacts, include_prompts=not delta)
    json_fields = _JSON
    if any(_SPEC_DECODE_METRICS in record for record in records):
        schema = schema.append(pa.field(_SPEC_DECODE_METRICS, pa.string()))
        json_fields = (*_JSON, _SPEC_DECODE_METRICS)
    sources = (
        (index, turn, rollout.turns[i - 1] if i else None)
        for group in groups
        for index, rollout in enumerate(group.rollouts)
        for i, turn in enumerate(rollout.turns or (None,))
    )
    for record, (index, turn, parent) in zip(records, sources, strict=True):
        record.update(step=step, rollout_index=index)
        if delta:
            record.update(prompt_format="delta-v1", prompt_delta_ids=None)
            if turn is not None:
                ids = turn.prompt_token_ids
                if turn.bridge_action is BridgeAction.EXTEND and turn.compaction_event is None:
                    if parent is None:
                        raise ValueError("EXTEND missing parent prefix")
                    length = len(parent.prompt_token_ids) + len(parent.completion.token_ids)
                    expected = chain(parent.prompt_token_ids, parent.completion.token_ids)
                    if (
                        turn.prompt_prefix_len != length
                        or len(ids) < length
                        or any(a != b for a, b in zip(expected, ids, strict=False))
                    ):
                        raise ValueError("invalid EXTEND prefix")
                    record["prompt_delta_ids"] = ids[length:]
                else:
                    if turn.bridge_action is BridgeAction.EXTEND:
                        raise ValueError("ambiguous compacted EXTEND")
                    record["prompt_token_ids"] = ids
        if turn is not None:
            c = turn.completion
            record.update(
                provenance=c.provenance.value,
                completion_policy_version=c.policy_version,
                weight_version_spans=c.weight_version_spans,
            )
        for key in json_fields:
            if record.get(key) is not None:
                record[key] = json.dumps(record[key], ensure_ascii=False, allow_nan=False)
    return pa.Table.from_pylist(records, schema=schema)


class _BoundedRolloutWriter:
    """Single producer, nonblocking enqueue and one closed delivery index per writer."""

    def __init__(self, directory: Path, capacity: int, index: Path, file_format: str, *, begin_now: bool = False):
        self._format = file_format
        self.directory = directory
        self._index = index
        self._pending = self._index.with_suffix(".pending")
        self._started = False
        if begin_now:
            self._begin_delivery()
        self._submitted = []
        self._parts = []
        self._skipped_steps = []
        self._failed_steps = []
        self._queue: Queue[tuple[int, object] | None] = Queue(capacity)
        self.written = self.failed = self.skipped = 0
        self._error = None
        self._aborted = False
        self._index_error = None
        self._closed = False
        self._thread = Thread(target=self._consume, name=f"rl-rollout-{self._format}", daemon=True)
        self._thread.start()

    @property
    def counts(self):
        return dict(written=self.written, skipped=self.skipped, failed=self.failed)

    def _enqueue(self, step: int, groups: object):
        if self._closed:
            raise RuntimeError(f"rollout {self._format} writer closed")
        if type(step) is not int or step < 1:
            raise ValueError("expected a positive step")
        self._submitted.append(step)
        try:
            self._queue.put_nowait((step, groups))
        except Full:
            self._skipped_steps.append(step)
            self.skipped += 1
            logger.warning("rollout %s queue full at step %d; skipped=%d", self._format, step, self.skipped)

    def _begin_delivery(self):
        if not self._started:
            self._pending.touch(exist_ok=False)
            self._started = True

    def _consume(self):
        while True:
            item = self._queue.get()
            if item is None:
                try:
                    self._publish(self._aborted)
                except Exception as exc:
                    self._index_error = exc
                    logger.exception("rollout delivery index publication failed")
                return
            step, groups = item
            try:
                self._begin_delivery()
                self._parts.append(self._write(step, groups))
                self.written += 1
            except Exception as exc:
                self._failed_steps.append(step)
                self.failed += 1
                self._error = f"step {step}: {exc}"
                logger.exception("rollout %s failed at step %d in %s", self._format, step, self.directory)
            finally:
                del item, groups

    def _write(self, step, groups):
        raise NotImplementedError

    def _report(self, aborted):
        return dict(
            version=1,
            aborted=aborted,
            submitted=self._submitted,
            skipped=self._skipped_steps,
            failed=self._failed_steps,
            parts=self._parts,
        )

    def _publish(self, aborted):
        report = self._report(aborted)
        try:
            self._begin_delivery()
            with self._pending.open("r+", encoding="utf-8") as handle:
                json.dump(report, handle, sort_keys=True)
            os.link(self._pending, self._index)
            self._pending.unlink()
        except OSError as exc:
            raise RuntimeError(f"rollout {self._format} delivery index failed: {exc}; {self._error}") from exc

    def close(self, *, aborted=False):
        if not self._closed:
            self._aborted = aborted
            self._queue.put(None)
            self._thread.join()
            self._closed = True
            if self._index_error is not None:
                raise self._index_error
            logger.info("rollout %s steps: %s", self._format, self.counts)
        if self.failed:
            raise RuntimeError(f"rollout {self._format} failed for {self.failed} steps; {self._error}")


class RolloutParquetWriter(_BoundedRolloutWriter):
    def __init__(self, run_dir: Path, capacity: int, *, record_artifacts: bool = False, prompt_mode="full"):
        if prompt_mode not in ("full", "delta"):
            raise ValueError("invalid prompt_mode")
        self._prompt_mode = prompt_mode
        self._artifacts = record_artifacts
        super().__init__(run_dir / "rollouts", capacity, run_dir / f"rollout-delivery-{uuid4().hex}.json", "parquet")

    def submit(self, step: int, groups: tuple[RolloutGroup, ...]):
        self._enqueue(step, groups)

    def _write(self, step, groups):
        import pyarrow.parquet as pq

        table = _table(step, groups, self._artifacts, prompt_mode=self._prompt_mode)
        if self.directory.is_symlink():
            raise ValueError("symlink rollout directory")
        self.directory.mkdir(exist_ok=True)
        name = f"part-{step:012d}-{uuid4().hex}"
        tmp = self.directory / f".{name}.tmp"
        with tmp.open("x+b") as stream:
            try:
                pq.write_table(table, stream)
                stream.seek(0)
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.close()
                os.link(tmp, self.directory / f"{name}.parquet")
            finally:
                tmp.unlink(missing_ok=True)

        return dict(step=step, path=f"rollouts/{name}.parquet", rows=table.num_rows, sha256=digest)

def verified_rollout_parts(run_dir: Path, *, expected_steps=None) -> tuple[Path, ...]:
    """Validate a closed attempt. Optional expected_steps lists exact positive step numbers."""
    import pyarrow.parquet as pq

    root = Path(run_dir)
    directory = root / "rollouts"
    indexes = sorted(root.glob("rollout-delivery-*.json"))
    if not indexes or directory.is_symlink() or any(root.glob("rollout-delivery-*.pending")):
        raise ValueError("missing or pending rollout delivery index")
    parts = {}
    try:
        for index in indexes:
            if index.is_symlink() or not index.is_file():
                raise ValueError("invalid delivery index path")
            report = json.loads(index.read_bytes())
            if (
                report["version"] != 1
                or report["aborted"] is not False
                or report["skipped"] != []
                or report["failed"] != []
            ):
                raise ValueError(f"incomplete rollout delivery: {index.name}")
            steps = report["submitted"]
            if not isinstance(steps, list) or not steps or not isinstance(report["parts"], list):
                raise ValueError("empty or invalid delivery")
            for step, entry in zip(steps, report["parts"], strict=True):
                if type(step) is not int or step < 1 or type(entry["step"]) is not int or entry["step"] != step:
                    raise ValueError("invalid step identity")
                if step in parts:
                    raise ValueError(f"duplicate rollout step {step}")
                name = entry["path"]
                if not re.fullmatch(rf"rollouts/part-{step:012d}-[0-9a-f]{{32}}\.parquet", name):
                    raise ValueError("invalid rollout path")
                path = root / name
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"missing or unsafe part: {name}")
                with path.open("rb") as handle:
                    if hashlib.file_digest(handle, "sha256").hexdigest() != entry["sha256"]:
                        raise ValueError(f"corrupt rollout part: {name}")
                    handle.seek(0)
                    parquet = pq.ParquetFile(handle)
                    rows = entry["rows"]
                    if type(rows) is not int or rows <= 0 or parquet.metadata.num_rows != rows:
                        raise ValueError("invalid rollout row count")
                    if parquet.read(columns=["step"])["step"].unique().to_pylist() != [step]:
                        raise ValueError("inconsistent rollout step column")
                parts[step] = path
    except (KeyError, TypeError, OSError) as exc:
        raise ValueError(f"invalid rollout delivery: {exc}") from exc
    ordered = sorted(parts)
    if expected_steps is None:
        if ordered[-1] - ordered[0] + 1 != len(ordered):
            raise ValueError("missing rollout steps")
    else:
        expected = list(expected_steps)
        if any(type(i) is not int for i in expected) or sorted(expected) != ordered:
            raise ValueError("unexpected rollout steps")
    if set(directory.glob("*.parquet")) != set(parts.values()) or any(root.glob("rollout-delivery-*.pending")):
        raise ValueError("unindexed rollout files or unfinished delivery")
    return tuple(parts[i] for i in ordered)


def _restore(rows):
    parent = None
    seen = set()
    for raw in rows:
        row = dict(raw)
        key = (row["step"], row["group_id"], row["sample_id"], row["rollout_index"])
        index = row["turn_index"]
        if parent is None or key != parent[0]:
            if key in seen or index not in (0, None):
                raise ValueError("missing or repeated rollout parent")
            seen.add(key)
            parent = None
        elif parent[1] is None or index != parent[1] + 1:
            raise ValueError("unordered rollout turns")
        ids = row["prompt_token_ids"]
        if "prompt_format" in row or "prompt_delta_ids" in row:
            if row.get("prompt_format") != "delta-v1" or "prompt_delta_ids" not in row:
                raise ValueError("unknown prompt format")
            suffix = row.pop("prompt_delta_ids")
            row.pop("prompt_format")
            if row.get("bridge_action") == BridgeAction.EXTEND.value:
                if parent is None or ids is not None or suffix is None:
                    raise ValueError("ambiguous EXTEND prefix")
                ids = list(parent[2])
                if row.get("prompt_prefix_len") != len(ids):
                    raise ValueError("invalid prefix length")
                ids.extend(suffix)
                row["prompt_token_ids"] = ids
            elif suffix is not None:
                raise ValueError("unexpected delta")
        if ids is None:
            raise ValueError("missing prompt")
        parent = (key, index, (*ids, *row["completion_token_ids"]))
        for field in _JSON:
            if row.get(field) is not None:
                row[field] = json.loads(row[field])
        metrics = row.pop(_SPEC_DECODE_METRICS, None)
        if metrics is not None:
            row[_SPEC_DECODE_METRICS] = json.loads(metrics)
        yield row


def iter_rollout_records(run_dir: Path, *, expected_steps=None):
    """Yield logical rows with restored prompt IDs and decoded JSON fields, in delivery order."""
    import pyarrow.parquet as pq

    for path in verified_rollout_parts(run_dir, expected_steps=expected_steps):
        with pq.ParquetFile(path) as part:
            yield from _restore(row for batch in part.iter_batches(batch_size=64) for row in batch.to_pylist())
