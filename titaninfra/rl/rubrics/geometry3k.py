"""Strict final-box scoring for the pinned Geometry3K train and validation splits."""

from __future__ import annotations

import re
from functools import lru_cache
from importlib.metadata import version

from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.rubrics._text import rollout_text
from titaninfra.rl.rubrics.math import _canonical_boxed_value, _extract_last_boxed
from titaninfra.rl.types import Completion, RubricOutput, Sample

# The geometry labels below are not algebra. In particular, treating prose as
# a product of variables or selecting its last number can reward wrong answers.
# Only small decimal literals, fractions and degree suffixes may take the
# synchronous path. Assignments, nesting and exponents go to the worker.
_SIMPLE_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+|[0-9]+/[0-9]+)(?:\^\\circ)?")
_ANGLES = re.compile(r"\\angle\s*\d+\s*(?:\\cong|and)\s*\\angle\s*\d+")


def _label(text: str) -> str:
    text = text.strip()
    if text.startswith(r"\text{") and text.endswith("}"):
        text = text[6:-1]
    return "".join(text.lower().split())


@lru_cache(maxsize=1)
def _pool():
    from torchtitan.rl.examples.dapo_math.math_verify_pool import MathVerifyPool

    if version("math-verify") != "0.9.0":
        raise RuntimeError("Geometry3K requires math-verify==0.9.0")
    # Monarch runs the rubric on an actor thread. Keep untrusted symbolic
    # computation in TorchTitan's killable worker, off the actor event loop.
    return MathVerifyPool(num_processes=1, timeout_seconds=5.0)


@lru_cache(maxsize=1024)
def _validate_gold(gold: str) -> str:
    if gold == "not enough information" or _ANGLES.fullmatch(gold):
        return "label"
    if not gold or re.search(r"[A-Za-z]{2,}", re.sub(r"\\(?:frac|sqrt|pi)\b", "", gold)):
        raise ValueError(f"Unsupported Geometry3K gold: {gold!r}")
    if _canonical_boxed_value(gold) is not None:
        return "numeric"

    from math_verify import LatexExtractionConfig, parse

    # Only pinned reference data reaches this parser. A bare radical can
    # otherwise parse as its leading coefficient.
    parsed = parse(
        f"${gold}$",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        parsing_timeout=None,
        raise_on_error=True,
    )
    if len(parsed) != 1 or getattr(parsed[0], "is_finite", None) is False:
        raise ValueError(f"Invalid Geometry3K gold: {gold!r}")
    return "symbolic"


async def geometry3k_reward(sample: Sample, completion: Completion) -> RubricOutput:
    """Compare the last complete box. Length finishes are excluded by the controller."""
    answer = sample.metadata.get("answer")
    if not isinstance(answer, str):
        raise ValueError(f"Missing Geometry3K gold for {sample.sample_id}")
    gold = answer.strip()
    kind = _validate_gold(gold)
    reason = completion.finish_reason
    box = _extract_last_boxed(KimiVLRenderer.answer_text(rollout_text(completion))) if reason == "stop" else None
    reward = 0.0
    if box and box.strip():
        if kind == "label":
            reward = float(_label(box) == _label(gold))
        elif (
            kind == "numeric"
            and len(box) <= 128
            and _SIMPLE_NUMBER.fullmatch(box.strip())
            and (value := _canonical_boxed_value(box)) is not None
        ):
            reward = float(value == _canonical_boxed_value(gold))
        else:
            result = await _pool().score(r"\boxed{" + box + "}", gold)
            if result.status != "scored":
                raise RuntimeError(f"Geometry3K scorer {result.status} for {sample.sample_id}")
            reward = result.score
    return RubricOutput(
        reward,
        breakdown={
            "expected": gold,
            "extracted": box,
            "finish_reason": reason,
            "answer_kind": kind,
        },
    )
