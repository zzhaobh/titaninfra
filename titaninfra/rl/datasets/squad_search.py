"""SQuAD tasks for a deterministic local-search, two-turn environment.

The prompt contains only the question; the passage remains in metadata for the
trusted local tool. Every admitted reference answer must occur in its passage.
The pinned upstream loader is reused and no network access happens at import.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from titaninfra.config.datasets import SQUAD_REVISION as SQUAD_REVISION
from titaninfra.rl.datasets.squad import (
    SQUAD_DATASET,
    load_squad_rows,
    squad_sample,
)
from titaninfra.rl.types import Sample

if TYPE_CHECKING:
    from titaninfra.config import SQuADSearchDatasetConfig


@dataclass(frozen=True, slots=True)
class SQuADSearchDataset:
    """Answerable, bounded-context SQuAD samples for local retrieval."""

    config: SQuADSearchDatasetConfig

    def build(self) -> Iterator[Sample]:
        config = self.config
        rows = list(load_squad_rows(config.split, config.revision))
        if config.max_samples is not None:
            random.Random(config.seed).shuffle(rows)
        kept: list[Sample] = []
        seen_ids: set[str] = set()
        for row in rows:
            context = str(row.get("context", ""))
            question = str(row.get("question", ""))
            if (
                not context
                or not question
                or len(context) > config.max_context_chars
                or len(question) > config.max_question_chars
            ):
                continue
            try:
                sample = squad_sample(row)
            except (KeyError, ValueError):
                continue
            references = list(sample.metadata["references"])
            if not any(reference in context for reference in references):
                continue
            if sample.sample_id in seen_ids:
                continue
            seen_ids.add(sample.sample_id)
            metadata = dict(sample.metadata)
            metadata.update(
                context=context,
                source=SQUAD_DATASET,
                revision=config.revision,
                split=config.split,
            )
            kept.append(
                Sample(
                    sample_id=sample.sample_id,
                    messages=({"role": "user", "content": question},),
                    metadata=metadata,
                )
            )
            if config.max_samples is not None and len(kept) >= config.max_samples:
                break
        if config.max_samples is not None and len(kept) < config.max_samples:
            raise RuntimeError(
                f"SQuAD produced {len(kept)} answerable search samples, fewer than max_samples={config.max_samples}"
            )
        return iter(kept)


__all__ = ["SQuADSearchDataset"]
