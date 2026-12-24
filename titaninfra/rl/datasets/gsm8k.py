"""Fixed-revision GSM8K loader over the shared Sample record.

Pure Python domain code: no network happens at import time. The optional
``datasets`` dependency is imported lazily inside ``load_gsm8k_rows`` and is
only exercised when ``GSM8KDatasetConfig.build()`` is called explicitly.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from titaninfra.config.datasets import GSM8K_REVISION as GSM8K_REVISION
from titaninfra.config.datasets import DatasetSplit as Split
from titaninfra.rl.datasets.arithmetic import gsm8k_sample
from titaninfra.rl.types import Sample

if TYPE_CHECKING:
    from titaninfra.config import GSM8KDatasetConfig

GSM8K_DATASET = "openai/gsm8k"


def load_gsm8k_rows(split: Split, revision: str) -> list[Mapping]:
    """Load raw GSM8K rows for ``split`` at ``revision`` through the HF datasets library.

    This is the module's only network seam. Importing ``datasets`` stays
    inside the call so importing this module never touches the network.
    """
    from datasets import load_dataset
    from huggingface_hub import constants, snapshot_download

    if constants.HF_HUB_OFFLINE:
        from pathlib import Path

        root = snapshot_download(GSM8K_DATASET, repo_type="dataset", revision=revision, local_files_only=True)
        files = sorted(str(path) for path in (Path(root) / "main").glob(f"{split}-*.parquet"))
        if not files:
            raise FileNotFoundError(f"Missing GSM8K main/{split} parquet at {revision}")
        dataset = load_dataset("parquet", data_files={split: files}, split=split)
    else:
        dataset = load_dataset(GSM8K_DATASET, "main", split=split, revision=revision)
    return list(dataset)


@dataclass(frozen=True, slots=True)
class GSM8KDataset:
    """Fixed-revision GSM8K dataset over the shared Sample record.

    Only ``train`` and ``validation`` splits exist; the GSM8K ``test`` split
    must never feed training. Full builds preserve the source row order; when
    ``max_samples`` is set, a deterministic ``seed`` shuffle selects the
    subsample. Rows whose question exceeds ``max_prompt_chars`` are filtered
    out. Built samples carry ``source`` / ``revision`` / ``split`` provenance
    in their metadata.
    """

    config: GSM8KDatasetConfig

    def build(self) -> Iterator[Sample]:
        config = self.config
        rows = list(load_gsm8k_rows(config.split, config.revision))
        if config.max_samples is not None:
            random.Random(config.seed).shuffle(rows)
        kept: list[Sample] = []
        for row in rows:
            question = str(row.get("question", ""))
            if config.max_prompt_chars is not None and len(question) > config.max_prompt_chars:
                continue
            sample = gsm8k_sample(row)
            metadata = dict(sample.metadata)
            metadata["source"] = GSM8K_DATASET
            metadata["revision"] = config.revision
            metadata["split"] = config.split
            kept.append(Sample(sample_id=sample.sample_id, messages=sample.messages, metadata=metadata))
            if config.max_samples is not None and len(kept) >= config.max_samples:
                break
        return iter(kept)
