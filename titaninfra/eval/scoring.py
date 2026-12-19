from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

SCORER_VERSIONS = {"exact": "exact-v1", "numeric": "numeric-v2", "math_verify": "math_verify-v2"}

_NUMERIC_RE = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)")
_BOXED_RE = re.compile(r"\\boxed\s*\{")


@dataclass(frozen=True)
class ScoreResult:
    score: float
    diagnostics: tuple[str, ...] = ()


def _last_boxed(text: str) -> tuple[int, str] | None:
    matches = list(_BOXED_RE.finditer(text))
    for match in reversed(matches):
        depth = 1
        for i in range(match.end(), len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return match.start(), text[match.end() : i].strip()
    return None


def _decimal(text: str) -> Decimal | None:
    if _NUMERIC_RE.fullmatch(text):
        return Decimal(text.replace(",", ""))
    return None


def number(text: str) -> Decimal | None:
    candidates = []
    boxed = _last_boxed(text)
    if boxed is not None:
        candidates.append((boxed[0], boxed[1]))
    if "####" in text:
        pos = text.rfind("####")
        candidates.append((pos, text[pos + 4 :].strip()))
    if not candidates:
        return _decimal(text.strip())
    _, value = max(candidates, key=lambda item: item[0])
    return _decimal(value)


def _require_math_verify() -> None:
    try:
        import math_verify  # noqa: F401
    except ImportError as exc:
        raise ImportError("Install with pip install 'math-verify[antlr4_13_2]'") from exc


@lru_cache(maxsize=2048)
def _math_gold(gold: str) -> list:
    _require_math_verify()
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, StringExtractionConfig, parse
    if gold.startswith("$") and gold.endswith("$"):
        wrapped = gold
    else:
        wrapped = f"${gold}$"
    result = parse(wrapped, fallback_mode="no_fallback")
    if not result:
        result = parse(
            gold,
            extraction_config=[
                LatexExtractionConfig(boxed_match_priority=0),
                ExprExtractionConfig(try_extract_without_anchor=True),
                StringExtractionConfig(),
            ],
            extraction_mode="first_match",
        )
    if not result:
        raise ValueError(f"Invalid math_verify gold: {gold!r}")
    return result


def validate_gold(gold: str, scorer: str) -> None:
    if scorer not in SCORER_VERSIONS:
        raise ValueError(f"Unknown scorer: {scorer}")
    if scorer == "math_verify":
        _require_math_verify()
        _math_gold(gold)
    elif scorer == "numeric" and number(gold) is None:
        raise ValueError(f"Invalid numeric gold: {gold!r}")


def _normalize(text: str) -> str:
    return text.strip().replace("\r\n", "\n").replace("\r", "\n")


def _looks_like_math(text: str) -> bool:
    return text.startswith("\\") or not re.search(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", "", text))


def _parse_math_prediction(content: str) -> list:
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, StringExtractionConfig, parse

    latex = [LatexExtractionConfig(boxed_match_priority=0)]
    pred = parse(content, extraction_config=latex, extraction_mode="first_match")
    stripped = content.strip()
    if not pred and stripped and _looks_like_math(stripped):
        pred = parse(f"${stripped}$", extraction_config=latex, extraction_mode="first_match")
    if not pred:
        pred = parse(
            content,
            extraction_config=[ExprExtractionConfig(try_extract_without_anchor=True), StringExtractionConfig()],
            extraction_mode="first_match",
        )
    return pred


def score_answer(content: str, gold: str, scorer: str) -> ScoreResult:
    validate_gold(gold, scorer)
    if scorer == "exact":
        return ScoreResult(float(_normalize(content) == _normalize(gold)))
    if scorer == "numeric":
        return ScoreResult(float(number(content) == number(gold)))
    from math_verify import verify

    target = _math_gold(gold)
    try:
        pred = _parse_math_prediction(content)
        if pred and verify(target, pred):
            return ScoreResult(1.0)
        return ScoreResult(0.0, ("verification failed" if pred else "no prediction parsed",))
    except (ValueError, TypeError, ArithmeticError, TimeoutError) as exc:
        return ScoreResult(0.0, (str(exc),))
