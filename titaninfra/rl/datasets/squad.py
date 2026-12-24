"""Fixed-revision SQuAD loader: short-context extractive QA over the shared Sample record.

Pure Python domain code: no network happens at import time. The optional
``datasets`` dependency is imported lazily inside ``load_squad_rows`` and is
only exercised when ``SQuADDatasetConfig.build()`` is called explicitly.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from titaninfra.config.datasets import SQUAD_REVISION as SQUAD_REVISION
from titaninfra.config.datasets import DatasetSplit as Split
from titaninfra.rl.types import Sample

if TYPE_CHECKING:
    from titaninfra.config import SQuADDatasetConfig

SQUAD_DATASET = "rajpurkar/squad"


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


@dataclass(frozen=True, slots=True)
class SQuADDataset:
    """Fixed-revision, short-context SQuAD dataset over the shared Sample record.

    Only ``train`` and ``validation`` splits are admitted; the SQuAD
    validation split must never feed training. Full builds preserve the
    source row order; when ``max_samples`` is set, a deterministic ``seed``
    shuffle selects the subsample. Rows whose rendered prompt exceeds
    ``max_prompt_chars`` are filtered out. Built samples carry ``source`` /
    ``revision`` / ``split`` provenance in their metadata.
    """

    config: SQuADDatasetConfig

    def build(self) -> Iterator[Sample]:
        config = self.config
        rows = list(load_squad_rows(config.split, config.revision))
        if config.max_samples is not None:
            random.Random(config.seed).shuffle(rows)
        kept: list[Sample] = []
        for row in rows:
            sample = squad_sample(row)
            content = sample.messages[0]["content"]
            if config.max_prompt_chars is not None and len(content) > config.max_prompt_chars:
                continue
            metadata = dict(sample.metadata)
            metadata["source"] = SQUAD_DATASET
            metadata["revision"] = config.revision
            metadata["split"] = config.split
            kept.append(Sample(sample_id=sample.sample_id, messages=sample.messages, metadata=metadata))
            if config.max_samples is not None and len(kept) >= config.max_samples:
                break
        return iter(kept)
