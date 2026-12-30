"""Local, pinned Geometry3K prompts with source-order deduplication and heldout isolation."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from titaninfra.rl.types import Sample

GEOMETRY3K_DATASET = "hiyouga/geometry3k"
GEOMETRY3K_REVISION = "fd21e533e1e50d0662a2bf7b223e60511bd5f8b7"
_SPLITS = {
    "train": (2101, "83f540e29dea49f6a7ef4e6e09cb79b79d3c0f975dfd742c669f863038045de9"),
    "validation": (300, "5fc4781a84c089e4cdbb3f020f30f4819d11bc314e92642c18501ad58e47689e"),
    "test": (601, "86d76af5feffd642dac209acb9ea31ecbd6b0fdcd87004f501c272a39eabdb5c"),
}
_INSTRUCTION = "\nGive your final answer in \\boxed{...}."
# The offline audit for the revision and shard hashes above found precisely
# these two exclusions. Re-audit all shards before changing the pins.
_TRAIN_EXCLUSIONS = {
    "geometry3k:train:867": "geometry3k:test:231",
    "geometry3k:train:1033": "geometry3k:train:289",
}


def is_geometry3k_dataset(value: object) -> bool:
    """Recognize the two public import paths that require image and validation receipts."""
    from titaninfra.config.task_pair import GEOMETRY_READERS

    return isinstance(value, str) and value in GEOMETRY_READERS


def _rows(root: Path, split: str) -> Iterator[dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    expected_rows, expected_sha = _SPLITS[split]
    shard = root / "data" / f"{split}-00000-of-00001.parquet"
    # The largest shard is 42 MB. Parse the exact bytes that passed the pin check.
    data = shard.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"Geometry3K {split} SHA256 mismatch at {shard}")
    with pq.ParquetFile(pa.BufferReader(data)) as parquet:
        if parquet.metadata.num_rows != expected_rows:
            raise ValueError(f"Geometry3K {split} expected {expected_rows} rows, got {parquet.metadata.num_rows}")
        for batch in parquet.iter_batches(batch_size=64, columns=["problem", "images", "answer"]):
            yield from batch.to_pylist()


def _validate(row: dict, sample_id: str) -> tuple[str, bytes, str]:
    from PIL import Image

    problem, images, answer = row.get("problem"), row.get("images"), row.get("answer")
    if not isinstance(problem, str) or problem.count("<image>") != 1 or not problem.replace("<image>", "").strip():
        raise ValueError(f"{sample_id}: expected a question with exactly one <image> marker")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"{sample_id}: expected a nonempty answer")
    if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
        raise ValueError(f"{sample_id}: expected exactly one embedded image")
    raw = images[0].get("bytes")
    if not isinstance(raw, bytes) or not raw:
        raise ValueError(f"{sample_id}: missing image bytes")
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{sample_id}: invalid PNG image") from exc
    return problem, raw, answer


def _message(problem: str, raw: bytes) -> dict:
    before, after = problem.split("<image>")
    blocks = [{"type": "text", "text": before}] if before else []
    source = {"type": "base64", "data": base64.b64encode(raw).decode("ascii")}
    blocks.append({"type": "image", "source": source})
    blocks.append({"type": "text", "text": after + _INSTRUCTION})
    return {"role": "user", "blocks": blocks}


def _checked_rows(root: Path, split: str) -> Iterator[tuple[str, str, bytes, dict]]:
    for ordinal, row in enumerate(_rows(root, split)):
        sample_id = f"geometry3k:{split}:{ordinal}"
        problem, raw, answer = _validate(row, sample_id)
        image_sha = hashlib.sha256(raw).hexdigest()
        identity = json.dumps([problem, image_sha], ensure_ascii=False, separators=(",", ":"))
        metadata = {
            "source": GEOMETRY3K_DATASET,
            "revision": GEOMETRY3K_REVISION,
            "split": split,
            "ordinal": ordinal,
            "answer": answer,
            "image_sha256": image_sha,
            "parquet_sha256": _SPLITS[split][1],
            "content_sha256": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
        }
        yield sample_id, problem, raw, metadata


def _scan(path: str, *, selected: str | None = None, limit: int | None = None) -> tuple[dict, list[Sample]]:
    root = Path(path)
    provenance = {"source": GEOMETRY3K_DATASET, "revision": GEOMETRY3K_REVISION}
    sample_ids = {split: [] for split in _SPLITS}
    exclusions = []
    samples = []
    seen: dict[str, tuple[str, str, str]] = {}
    # Heldout content takes precedence. Among train duplicates, keep the first original row.
    for split in ("validation", "test", "train"):
        for sample_id, problem, raw, metadata in _checked_rows(root, split):
            content_sha, answer = metadata["content_sha256"], metadata["answer"]
            if content_sha in seen:
                prior_split, prior_id, prior_answer = seen[content_sha]
                if prior_answer != answer:
                    raise ValueError(f"{sample_id}: conflicting answers for duplicate of {prior_id}")
                if split != "train":
                    raise ValueError(f"{sample_id}: heldout duplicate of {prior_id}")
                exclusions.append(
                    {
                        "sample_id": sample_id,
                        "reason": "train_duplicate" if prior_split == "train" else "heldout_overlap",
                        "duplicate_of": prior_id,
                        "content_sha256": content_sha,
                    }
                )
                continue
            seen[content_sha] = split, sample_id, answer
            sample_ids[split].append(sample_id)
            if split == selected and (limit is None or len(samples) < limit):
                samples.append(Sample(sample_id=sample_id, messages=(_message(problem, raw),), metadata=metadata))
    manifest = {
        **provenance,
        "splits": {split: {"rows": count, "sha256": sha} for split, (count, sha) in _SPLITS.items()},
        "sample_ids": sample_ids,
        "exclusions": exclusions,
    }
    return manifest, samples


def audit(path: str) -> dict:
    """Validate all three local shards and return JSON-ready provenance, ordered IDs and exclusions."""
    manifest, _ = _scan(path)
    return manifest


def tasks(
    *, path: str, split: Literal["train", "validation"] = "train", max_samples: int | None = None
) -> Iterator[Sample]:
    """Return a checked prefix from a local snapshot root. Test rows are for overlap checks only."""
    if split not in ("train", "validation"):
        raise ValueError("Geometry3K split must be train or validation")
    if max_samples is not None and (type(max_samples) is not int or max_samples < 1):
        raise ValueError("expected positive max_samples")
    _, samples = _scan(path, selected=split, limit=max_samples)
    if max_samples is not None and len(samples) != max_samples:
        raise ValueError(f"Geometry3K {split} has {len(samples)} usable rows, fewer than max_samples={max_samples}")
    return iter(samples)


def split_audit(*, path: str, train_ids: list[str] | tuple[str, ...] | None = None) -> dict:
    """Bind actual train order to the pinned shards without opening any held-out files."""
    samples = split_tasks(path=path, split="train", train_ids=train_ids)
    return {
        "source": GEOMETRY3K_DATASET,
        "revision": GEOMETRY3K_REVISION,
        "splits": {name: {"rows": n, "sha256": sha} for name, (n, sha) in _SPLITS.items()},
        "sample_ids": {
            "train": [sample.sample_id for sample in samples],
            "validation": [f"geometry3k:validation:{i}" for i in range(_SPLITS["validation"][0])],
        },
        "exclusions": [{"sample_id": sid, "duplicate_of": other} for sid, other in _TRAIN_EXCLUSIONS.items()],
    }


def split_tasks(
    *,
    path: str,
    split: Literal["train", "validation"],
    train_ids: list[str] | tuple[str, ...] | None = None,
) -> Iterator[Sample]:
    """Read one pinned shard using the sealed overlap audit.

    By default, yield all retained rows in source order. An explicit training
    selection is consumed once in the supplied order, using original sample IDs.
    Always validate the entire selected shard before exposing the first row.
    """
    if split not in ("train", "validation"):
        raise ValueError("Geometry3K split must be train or validation")
    source_ids = (f"geometry3k:{split}:{i}" for i in range(_SPLITS[split][0]))
    retained = tuple(sid for sid in source_ids if sid not in _TRAIN_EXCLUSIONS)
    if train_ids is not None:
        if split != "train" or not isinstance(train_ids, (list, tuple)) or not train_ids:
            raise ValueError("train_ids must be a nonempty ordered list or tuple for the train split")
        if any(not isinstance(sid, str) for sid in train_ids) or len(set(train_ids)) != len(train_ids):
            raise ValueError("train_ids must contain unique sample ID strings")
        if not set(train_ids).issubset(retained):
            raise ValueError("train_ids must be retained Geometry3K training sample IDs")
    order = retained if train_ids is None else tuple(train_ids)
    selected = set(order)
    seen: dict[str, tuple[str, str]] = {}
    samples: dict[str, Sample] = {}
    accepted = []
    for sid, problem, raw, metadata in _checked_rows(Path(path), split):
        content_sha, answer = metadata["content_sha256"], metadata["answer"]
        prior = seen.get(content_sha)
        expected = _TRAIN_EXCLUSIONS.get(sid)
        if expected is not None and expected.startswith("geometry3k:train:"):
            if prior != (expected, answer):
                raise ValueError(f"{sid}: expected duplicate of {expected} with the same answer")
            continue
        if prior is not None:
            raise ValueError(f"{sid}: unexpected duplicate of {prior[0]}")
        seen[content_sha] = sid, answer
        if expected is not None:
            # The train shard hash and ordinal bind the test overlap. Never open test here.
            continue
        accepted.append(sid)
        if sid in selected:
            samples[sid] = Sample(sample_id=sid, messages=(_message(problem, raw),), metadata=metadata)
    if tuple(accepted) != retained:
        raise ValueError(f"Geometry3K {split} retained sample IDs disagree with the pinned audit")
    return (samples[sid] for sid in order)
