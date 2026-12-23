"""Ordered local RecordV1 prompts for the RL dataset factory interface."""

from collections.abc import Iterator

from titaninfra.data.budget import DEFAULT_RECORD_WINDOW_BYTES
from titaninfra.rl.types import Sample


def _sample(record) -> Sample:
    row = record.payload
    where = f"{record.source_id} ordinal {record.ordinal}"
    ids = [row[k] for k in ("sample_id", "task_id", "id") if k in row]
    if not ids:
        sample_id = f"record:{record.source_id}:{record.ordinal}"
    elif (
        type(ids[0]) not in (str, int)
        or not str(ids[0]).strip()
        or any(type(v) is not type(ids[0]) or v != ids[0] for v in ids)
    ):
        raise ValueError(f"{where}: invalid or conflicting task ID")
    else:
        sample_id = str(ids[0])

    if ("prompt" in row) == ("messages" in row) or row.keys() & {"images", "image_refs", "media", "tools"}:
        raise ValueError(f"{where}: expected one text prompt or messages")
    messages = row.get("messages", [{"role": "user", "content": row.get("prompt")}])
    if (
        not isinstance(messages, list)
        or not messages
        or any(
            not isinstance(m, dict)
            or m.keys() != {"role", "content"}
            or m["role"] not in ("user", "system", "assistant")
            or not isinstance(m["content"], str)
            or not m["content"].strip()
            for m in messages
        )
        or messages[-1]["role"] != "user"
    ):
        raise ValueError(f"{where}: invalid text messages")

    truth = row.get("ground_truth")
    if row.get("reward_type", "math") != "math" or type(truth) not in (str, int, float) or not str(truth).strip():
        raise ValueError(f"{where}: expected math reward_type and scalar ground_truth")
    from titaninfra.rl.rubrics.math import _NUMBER_RE, _number_text

    metadata = dict(row)
    for key in ("expected", "answer"):
        if key in row and str(row[key]) != str(truth):
            raise ValueError(f"{where}: conflicting {key}")
        metadata.setdefault(key, str(truth))
    if _number_text(_NUMBER_RE.fullmatch(str(truth).strip())) is None:
        raise ValueError(f"{where}: invalid decimal ground_truth")
    return Sample(sample_id=sample_id, messages=tuple(messages), metadata=metadata)


def tasks(
    *,
    path: str,
    max_samples: int,
    split=None,
    stream_id=None,
    format=None,
    batch_size=32,
    max_bytes=DEFAULT_RECORD_WINDOW_BYTES,
) -> Iterator[Sample]:
    """Yield a bounded prefix in source order. The controller owns rollout and commit state."""
    from titaninfra.data.grain_records import read
    from titaninfra.data.grain_sources import MAX_WINDOW

    if type(max_samples) is not int or max_samples < 1:
        raise ValueError("expected positive max_samples")
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_WINDOW:
        raise ValueError(f"expected batch_size in [1, {MAX_WINDOW}]")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("expected positive max_bytes")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("expected a local path")
    rows = read(path, format, split=split, stream_id=stream_id)
    count = min(len(rows), max_samples)
    if not count:
        raise ValueError("empty task source")
    seen = set()
    for start in range(0, count, batch_size):
        for record in rows.take(range(start, min(start + batch_size, count)), max_bytes=max_bytes):
            sample = _sample(record)
            if sample.sample_id in seen:
                raise ValueError(f"ordinal {record.ordinal}: duplicate sample_id")
            seen.add(sample.sample_id)
            yield sample
