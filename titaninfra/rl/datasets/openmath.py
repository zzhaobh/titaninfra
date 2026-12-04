"""Small, fixed-revision MATH-source subset from OpenMathInstruct-2.

The loader reads only the first official ``train_1M`` Parquet shard at a pinned
revision, with a bounded row-batch scan. The build step keeps ``math`` and
``augmented_math`` sources, deduplicates problems, rejects answers outside the
strict numeric parser, and never reads a test split. The seed deterministically
shuffles the small candidate pool before applying ``max_samples``. The upstream
dataset is CC-BY-4.0; keep the source and revision provenance.
"""

from __future__ import annotations

import hashlib
import logging
import random
import unicodedata
from collections.abc import Iterator, Mapping

from pydantic import BaseModel, ConfigDict, Field

from titaninfra.rl.rubrics.math import canonical_math_value
from titaninfra.rl.types import Sample

logger = logging.getLogger(__name__)

OPENMATH_DATASET = "nvidia/OpenMathInstruct-2"
OPENMATH_REVISION = "469216e3f46f4dacf476b382e192485ea51a143e"
OPENMATH_SPLIT = "train_1M"
OPENMATH_FIRST_SHARD = "data/train_1M-00000-of-00003.parquet"
MATH_SOURCES = frozenset({"math", "augmented_math"})

MATH_SYSTEM_PROMPT = """You are an expert mathematician. Solve the problem step by step,
checking each derivation and arithmetic operation. Keep the reasoning concise and
do not repeat steps. End with exactly one final answer in \\boxed{...}. The
box is mandatory: a bare number, equation, or answer without a box is
incomplete. Use exactly one boxed expression in the entire response. Do not
write anything after the final box."""


def load_openmath_rows(revision: str, *, max_rows: int) -> list[Mapping]:
    """Read at most ``max_rows`` rows from one pinned, locally cached shard.

    Local Parquet reads avoid the partially consumed remote-fragment crash in
    https://github.com/huggingface/datasets/issues/7879 without downloading the
    other shards or materializing the million-row training split.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        OPENMATH_DATASET,
        OPENMATH_FIRST_SHARD,
        repo_type="dataset",
        revision=revision,
    )
    columns = ["problem", "expected_answer", "problem_source"]
    rows: list[Mapping] = []
    with pq.ParquetFile(path) as parquet:
        batches = parquet.iter_batches(batch_size=min(max_rows, 1024), columns=columns)
        try:
            for batch in batches:
                rows.extend(batch.to_pylist())
                if len(rows) >= max_rows:
                    break
        finally:
            del batches
    return rows[:max_rows]


class OpenMathDataset:
    """Deterministic small training subset with no evaluation/test rows."""

    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)

        revision: str = OPENMATH_REVISION
        seed: int = 0
        max_samples: int = Field(default=64, ge=1, strict=True)
        offset: int = Field(default=0, ge=0, strict=True)
        max_prompt_chars: int = Field(default=4096, ge=1, strict=True)
        scan_rows: int = Field(default=1024, ge=1, strict=True)

        def build(self) -> Iterator[Sample]:
            if self.scan_rows < self.offset + self.max_samples:
                raise ValueError("scan_rows must cover offset + max_samples")
            rows = load_openmath_rows(self.revision, max_rows=self.scan_rows)
            samples: list[Sample] = []
            canonical_by_problem: dict[str, object] = {}
            counts = {
                "non_math": 0,
                "overlong": 0,
                "unsupported_answer": 0,
                "duplicate": 0,
            }
            for row in rows:
                source = str(row.get("problem_source", "")).lower()
                if source not in MATH_SOURCES:
                    counts["non_math"] += 1
                    continue
                problem = str(row.get("problem", ""))
                if not problem:
                    raise ValueError("OpenMath row has an empty problem")
                if len(problem) > self.max_prompt_chars:
                    counts["overlong"] += 1
                    continue
                expected = str(row.get("expected_answer", ""))
                canonical = canonical_math_value(expected)
                if canonical is None:
                    counts["unsupported_answer"] += 1
                    continue
                normalized_problem = " ".join(
                    unicodedata.normalize("NFKC", problem).split()
                )
                previous = canonical_by_problem.get(normalized_problem)
                if previous is not None:
                    if previous != canonical:
                        raise ValueError(
                            f"conflicting expected answers for duplicate problem {problem[:120]!r}"
                        )
                    counts["duplicate"] += 1
                    continue
                canonical_by_problem[normalized_problem] = canonical
                digest = hashlib.sha1(problem.encode("utf-8")).hexdigest()[:12]
                problem_sha256 = hashlib.sha256(
                    normalized_problem.encode("utf-8")
                ).hexdigest()
                samples.append(
                    Sample(
                        sample_id=f"openmath-{digest}",
                        messages=(
                            {"role": "system", "content": MATH_SYSTEM_PROMPT},
                            {"role": "user", "content": problem},
                        ),
                        metadata={
                            "expected": expected,
                            "answer": expected,
                            "source": OPENMATH_DATASET,
                            "revision": self.revision,
                            "split": OPENMATH_SPLIT,
                            "problem_source": source,
                            "problem_sha256": problem_sha256,
                        },
                    )
                )
            required = self.offset + self.max_samples
            if len(samples) < required:
                raise RuntimeError(
                    f"OpenMath scan yielded {len(samples)} usable unique problems in "
                    f"{self.scan_rows} rows, fewer than offset + max_samples="
                    f"{self.offset}+{self.max_samples}; increase scan_rows rather "
                    "than silently shrinking the requested data window"
                )
            random.Random(self.seed).shuffle(samples)
            samples = samples[self.offset : required]
            logger.info(
                "OpenMath data window: kept=%d offset=%d before_limit=%d filters=%s revision=%s",
                len(samples),
                self.offset,
                len(canonical_by_problem),
                counts,
                self.revision,
            )
            return iter(samples)
