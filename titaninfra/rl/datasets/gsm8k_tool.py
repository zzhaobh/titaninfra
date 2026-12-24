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
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from titaninfra.config.datasets import GSM8K_REVISION as GSM8K_REVISION
from titaninfra.rl.datasets.arithmetic import gsm8k_sample
from titaninfra.rl.datasets.gsm8k import (
    GSM8K_DATASET,
    load_gsm8k_rows,
)
from titaninfra.rl.rubrics.math import canonical_math_value
from titaninfra.rl.types import Sample

if TYPE_CHECKING:
    from titaninfra.config import GSM8KToolDatasetConfig

_ANNOTATION_RE = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
_SAFE_EXPRESSION_RE = re.compile(r"[0-9+\-*/().\s]+")


def _non_integer(value: object) -> bool:
    if isinstance(value, Fraction):
        return value.denominator != 1
    return not float(value).is_integer()


@dataclass(frozen=True, slots=True)
class GSM8KToolDataset:
    """Small fixed-revision calculator tasks; no network access at import."""

    config: GSM8KToolDatasetConfig

    def build(self) -> Iterator[Sample]:
        config = self.config
        rows = list(load_gsm8k_rows(config.split, config.revision))
        if config.max_samples is not None:
            random.Random(config.seed).shuffle(rows)
        kept: list[Sample] = []
        seen_ids: set[str] = set()
        for row in rows:
            solution = str(row.get("answer", ""))
            annotations = list(_ANNOTATION_RE.finditer(solution))
            if not annotations or (config.target == "final" and len(annotations) != 1):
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
            if config.target == "final" and canonical_result != canonical_expected:
                continue
            if config.require_non_integer and not _non_integer(canonical_result):
                continue
            question = sample.messages[0]["content"]
            if config.max_prompt_chars is not None and len(question) > config.max_prompt_chars:
                continue
            if sample.sample_id in seen_ids:
                continue
            seen_ids.add(sample.sample_id)
            metadata = dict(sample.metadata)
            metadata.update(
                expression=expression,
                annotation_result=annotation_result,
                source=GSM8K_DATASET,
                revision=config.revision,
                split=config.split,
                target=config.target,
            )
            if config.target == "annotation":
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
            if config.max_samples is not None and len(kept) >= config.max_samples:
                break
        if config.max_samples is not None and len(kept) < config.max_samples:
            raise RuntimeError(
                f"GSM8K produced {len(kept)} usable calculator samples, fewer than max_samples={config.max_samples}"
            )
        return iter(kept)


__all__ = ["GSM8KToolDataset"]
