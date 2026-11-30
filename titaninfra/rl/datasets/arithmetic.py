"""Deterministic arithmetic word-problem dataset and GSM8K row conversion.

Pure Python domain code: no network, no torch, no inference backend.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Iterator, Mapping

from pydantic import BaseModel, ConfigDict, Field

from titaninfra.rl.types import Sample

# Same numeric-token pattern as titaninfra.rl.rubrics.math: only the number
# after ``####`` is captured, so trailing prose never enters the answer.
_FINAL_ANSWER_RE = re.compile(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_GENERATOR_DOC = "Compute the expression step by step, then report the final answer."


def _apply_operator(rng: random.Random, left: int, right: int, operators: str) -> tuple[str, int]:
    """Pick a feasible operator and apply it, keeping intermediates nonnegative integers."""
    feasible: list[tuple[str, int]] = []
    for op in operators:
        if op == "+":
            feasible.append((op, left + right))
        elif op == "-" and left >= right:
            feasible.append((op, left - right))
        elif op == "*":
            feasible.append((op, left * right))
        elif op == "/" and right != 0 and left % right == 0:
            feasible.append((op, left // right))
    if not feasible:
        feasible.append(("+", left + right))
    op, value = rng.choice(feasible)
    return op, value


def _render_expression(rng: random.Random, num_steps: int, max_value: int) -> tuple[str, int]:
    """Build a parenthesized integer expression with exactly ``num_steps`` operators."""
    value = rng.randint(1, max_value)
    expression = str(value)
    for _ in range(num_steps):
        operand = rng.randint(1, max_value)
        op, value = _apply_operator(rng, value, operand, "+-*/")
        expression = f"({expression} {op} {operand})"
    return expression, value


def gsm8k_sample(row: Mapping) -> Sample:
    """Convert one GSM8K-style row (``question`` / ``answer`` with ``####`` final) to a Sample.

    Pure function: the input mapping is never mutated and no I/O happens here.
    """
    question = str(row["question"])
    solution = str(row.get("answer", ""))
    match = _FINAL_ANSWER_RE.search(solution)
    if match is None:
        raise ValueError("GSM8K row has no '####' final answer")
    expected = match.group(1).replace(",", "").replace("$", "").strip()
    digest = hashlib.sha1(question.encode("utf-8")).hexdigest()[:12]
    sample_id = str(row.get("id") or f"gsm8k-{digest}")
    return Sample(
        sample_id=sample_id,
        messages=({"role": "user", "content": question},),
        metadata={"expected": expected, "answer": expected},
    )


class ArithmeticDataset:
    """Fixed-seed arithmetic dataset over the shared Sample record."""

    class Config(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)

        seed: int = 0
        num_samples: int = Field(default=16, ge=1)
        max_value: int = Field(default=20, ge=1)
        num_steps: int = Field(default=2, ge=1)

        def build(self) -> Iterator[Sample]:
            """Iterate deterministically; two builds with the same config yield equal samples."""
            rng = random.Random(self.seed)
            seen: set[str] = set()
            attempts = 0
            max_attempts = self.num_samples * 1000
            while len(seen) < self.num_samples:
                attempts += 1
                if attempts > max_attempts:
                    raise RuntimeError(
                        "could not generate enough unique arithmetic prompts; "
                        "increase max_value or num_steps"
                    )
                expression, answer = _render_expression(rng, self.num_steps, self.max_value)
                if expression in seen:
                    continue
                index = len(seen)
                seen.add(expression)
                expected = str(answer)
                prompt = f"{_GENERATOR_DOC}\n\n{expression} ="
                yield Sample(
                    sample_id=f"arith-{self.seed}-{index}",
                    messages=({"role": "user", "content": prompt},),
                    metadata={"expected": expected, "answer": expected},
                )
