"""GSM8K calculator tasks built from the official calculation annotations.

Final-answer mode admits exactly one safe annotation whose result equals the
official final answer. Annotation mode instead targets the first intermediate
expression explicitly and preserves the original answer separately. The
upstream dataset is MIT-licensed:
https://github.com/openai/grade-school-math
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from titaninfra.rl.datasets.arithmetic import gsm8k_sample
from titaninfra.rl.datasets.gsm8k import (
    GSM8K_DATASET,
    GSM8K_REVISION,
    Split,
    load_gsm8k_rows,
)
from titaninfra.rl.rubrics.math import canonical_math_value
from titaninfra.rl.types import Sample

_ANNOTATION_RE = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
_SAFE_EXPRESSION_RE = re.compile(r"[0-9+\-*/().\s]+")


def _non_integer(value: object) -> bool:
    if isinstance(value, Fraction):
        return value.denominator != 1
    return not float(value).is_integer()


class GSM8KToolDataset:
    """Small fixed-revision calculator tasks; no network access at import."""

    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)

        split: Split
        revision: str = GSM8K_REVISION
        seed: int = 0
        max_samples: int | None = Field(default=None, ge=1, strict=True)
        max_prompt_chars: int | None = Field(default=None, ge=1, strict=True)
        require_non_integer: bool = False
        target: Literal["final", "annotation"] = "final"

        def build(self) -> Iterator[Sample]:
            rows = list(load_gsm8k_rows(self.split, self.revision))
            if self.max_samples is not None:
                random.Random(self.seed).shuffle(rows)
            kept: list[Sample] = []
            seen_ids: set[str] = set()
            for row in rows:
                solution = str(row.get("answer", ""))
                annotations = list(_ANNOTATION_RE.finditer(solution))
                if not annotations or (self.target == "final" and len(annotations) != 1):
                    continue
                expression = annotations[0].group(1).strip()
                annotation_result = annotations[0].group(2).strip()
                if not expression or not _SAFE_EXPRESSION_RE.fullmatch(expression):
                    continue
                try:
                    sample = gsm8k_sample(row)
                except ValueError:
                    continue
                expected = sample.metadata["answer"]
                canonical_result = canonical_math_value(annotation_result)
                canonical_expected = canonical_math_value(expected)
                if canonical_result is None:
                    continue
                if self.target == "final" and canonical_result != canonical_expected:
                    continue
                if self.require_non_integer and not _non_integer(canonical_result):
                    continue
                question = sample.messages[0]["content"]
                if self.max_prompt_chars is not None and len(question) > self.max_prompt_chars:
                    continue
                if sample.sample_id in seen_ids:
                    continue
                seen_ids.add(sample.sample_id)
                metadata = dict(sample.metadata)
                metadata.update(
                    expression=expression,
                    annotation_result=annotation_result,
                    source=GSM8K_DATASET,
                    revision=self.revision,
                    split=self.split,
                    target=self.target,
                )
                if self.target == "annotation":
                    metadata.update(
                        original_answer=expected,
                        expected=annotation_result,
                        answer=annotation_result,
                    )
                kept.append(
                    Sample(
                        sample_id=sample.sample_id,
                        messages=sample.messages,
                        metadata=metadata,
                    )
                )
                if self.max_samples is not None and len(kept) >= self.max_samples:
                    break
            if self.max_samples is not None and len(kept) < self.max_samples:
                raise RuntimeError(
                    f"GSM8K produced {len(kept)} usable calculator samples, "
                    f"fewer than max_samples={self.max_samples}"
                )
            return iter(kept)


__all__ = ["GSM8KToolDataset"]
