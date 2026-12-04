"""SQuAD tasks for a deterministic local-search, two-turn environment.

The prompt contains only the question; the passage remains in metadata for the
trusted local tool. Every admitted reference answer must occur in its passage.
The pinned upstream loader is reused and no network access happens at import.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict, Field

from titaninfra.rl.datasets.squad import (
    SQUAD_DATASET,
    SQUAD_REVISION,
    Split,
    load_squad_rows,
    squad_sample,
)
from titaninfra.rl.types import Sample


class SQuADSearchDataset:
    """Answerable, bounded-context SQuAD samples for local retrieval."""

    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)

        split: Split
        revision: str = SQUAD_REVISION
        seed: int = 0
        max_samples: int | None = Field(default=None, ge=1, strict=True)
        max_context_chars: int = Field(default=1600, ge=1, strict=True)
        max_question_chars: int = Field(default=512, ge=1, strict=True)

        def build(self) -> Iterator[Sample]:
            rows = list(load_squad_rows(self.split, self.revision))
            if self.max_samples is not None:
                random.Random(self.seed).shuffle(rows)
            kept: list[Sample] = []
            seen_ids: set[str] = set()
            for row in rows:
                context = str(row.get("context", ""))
                question = str(row.get("question", ""))
                if (
                    not context
                    or not question
                    or len(context) > self.max_context_chars
                    or len(question) > self.max_question_chars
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
                    revision=self.revision,
                    split=self.split,
                )
                kept.append(
                    Sample(
                        sample_id=sample.sample_id,
                        messages=({"role": "user", "content": question},),
                        metadata=metadata,
                    )
                )
                if self.max_samples is not None and len(kept) >= self.max_samples:
                    break
            if self.max_samples is not None and len(kept) < self.max_samples:
                raise RuntimeError(
                    f"SQuAD produced {len(kept)} answerable search samples, "
                    f"fewer than max_samples={self.max_samples}"
                )
            return iter(kept)


__all__ = ["SQuADSearchDataset"]
