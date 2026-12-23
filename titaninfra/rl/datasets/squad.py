"""Fixed-revision SQuAD loader: short-context extractive QA over the shared Sample record.

Pure Python domain code: no network happens at import time. The optional
``datasets`` dependency is imported lazily inside ``load_squad_rows`` and is
only exercised when ``SQuADDataset.Config.build()`` is called explicitly.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from titaninfra.rl.types import Sample

SQUAD_DATASET = "rajpurkar/squad"
# Verified ``main`` branch HEAD of ``rajpurkar/squad`` via the HF Hub API on
# 2026-11-28 (the ``/api/datasets`` ``sha`` agrees with the ``refs/heads/main``
# ``targetCommit``). The ``script`` branch and ``refs/convert/parquet`` ref are
# deliberately not pinned.
SQUAD_REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"

Split = Literal["train", "validation"]


def load_squad_rows(split: Split, revision: str) -> list[Mapping]:
    """Load SQuAD rows for ``split`` at ``revision``, using cached parquet offline.

    This is the module's only network seam. Importing ``datasets`` stays
    inside the call so importing this module never touches the network.
    """
    from datasets import load_dataset
    from huggingface_hub import constants, snapshot_download

    if constants.HF_HUB_OFFLINE:
        root = snapshot_download(SQUAD_DATASET, repo_type="dataset", revision=revision, local_files_only=True)
        files = sorted(str(path) for path in (Path(root) / "plain_text").glob(f"{split}-*.parquet"))
        if not files:
            raise FileNotFoundError(f"Missing SQuAD plain_text/{split} parquet at {revision}")
        dataset = load_dataset("parquet", data_files={split: files}, split=split)
    else:
        dataset = load_dataset(SQUAD_DATASET, "plain_text", split=split, revision=revision)
    return list(dataset)


def squad_sample(row: Mapping) -> Sample:
    """Convert one SQuAD-style row (``context`` / ``question`` / ``answers``) to a Sample.

    Pure function: the input mapping is never mutated and no I/O happens here.
    Every reference answer text is kept in ``metadata["references"]`` so the
    QA rubric can max over them. Untrusted row fields are treated as inert
    text and are never imported or executed.
    """
    context = str(row["context"])
    question = str(row["question"])
    answers = row.get("answers")
    raw_texts: Any = ()
    if isinstance(answers, Mapping):
        raw_texts = answers.get("text") or ()
    references = [str(text) for text in raw_texts]
    if not references:
        raise ValueError("SQuAD row has no reference answers")
    digest = hashlib.sha1(f"{context}\n{question}".encode()).hexdigest()[:12]
    sample_id = str(row.get("id") or f"squad-{digest}")
    return Sample(
        sample_id=sample_id,
        messages=({"role": "user", "content": f"{context}\n\n{question}"},),
        metadata={"references": references},
    )


class SQuADDataset:
    """Fixed-revision, short-context SQuAD dataset over the shared Sample record.

    Only ``train`` and ``validation`` splits are admitted; the SQuAD
    validation split must never feed training. Full builds preserve the
    source row order; when ``max_samples`` is set, a deterministic ``seed``
    shuffle selects the subsample. Rows whose rendered prompt exceeds
    ``max_prompt_chars`` are filtered out. Built samples carry ``source`` /
    ``revision`` / ``split`` provenance in their metadata.
    """

    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)

        split: Split
        revision: str = SQUAD_REVISION
        seed: int = 0
        max_samples: int | None = Field(default=None, ge=1)
        max_prompt_chars: int | None = Field(default=None, ge=1)

        def build(self) -> Iterator[Sample]:
            rows = list(load_squad_rows(self.split, self.revision))
            if self.max_samples is not None:
                random.Random(self.seed).shuffle(rows)
            kept: list[Sample] = []
            for row in rows:
                sample = squad_sample(row)
                content = sample.messages[0]["content"]
                if self.max_prompt_chars is not None and len(content) > self.max_prompt_chars:
                    continue
                metadata = dict(sample.metadata)
                metadata["source"] = SQUAD_DATASET
                metadata["revision"] = self.revision
                metadata["split"] = self.split
                kept.append(
                    Sample(sample_id=sample.sample_id, messages=sample.messages, metadata=metadata)
                )
                if self.max_samples is not None and len(kept) >= self.max_samples:
                    break
            return iter(kept)
