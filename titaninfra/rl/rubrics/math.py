"""Deterministic math rewards: strict boxed matching and lenient GSM8K extraction.

``boxed_math_reward`` is the strict reward: it scores only the last *complete*
``\\boxed{...}`` marker (nested braces and ``\\frac``/``\\dfrac`` supported),
refuses any last-number fallback, and returns 0.0 when the completion did not
finish with ``finish_reason == "stop"`` or carries no complete marker. Both
sides are canonicalized by :func:`canonical_math_value` into exact
``fractions.Fraction`` values, so ``1/2``, ``\\frac{1}{2}``, ``0.5`` and
``1.2e3`` compare equal without floating-point error. Python ``eval`` is never
used.

``math_reward`` keeps the original lenient behavior: last boxed answer or the
final GSM8K ``####`` value, falling back to the last number in unmarked text, with
``decimal.Decimal`` comparison on canonical values (thousands separators
removed).
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from titaninfra.rl.rubrics._text import rollout_text
from titaninfra.rl.types import Completion, Rollout, RubricOutput

_NUMBER_RE = re.compile(
    r"(?:(?:[+−-][ \t]*\$|\$[ \t]*[+−-]|[+$−-])[ \t]*)?"
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+−-]?\d+)?\$?"
)
_NUMBER_FORMATTING = str.maketrans("−", "-", ",$ \t")
_PROSE_END = re.compile(r"""%?[)\]"'”]*[.,;:!?]?(?:\s*\Z|\s+(?![eE][ \t]*[+−-]?\d)(?=[^\W\d_]))""")


def _number_text(match: re.Match[str] | None, *, prose: bool = False) -> str | None:
    """Normalize a complete decimal, allowing units or sentence punctuation in prose."""
    if match is None or (prose and not _PROSE_END.match(match.string, match.end())):
        return None
    token = match.group().translate(_NUMBER_FORMATTING)
    if prose:
        token = token.removesuffix(".")
    return token if _canonical_decimal(token) is not None else None


def _starts_prose_number(text: str, start: int) -> bool:
    """Check the left boundary of the last number, including spaces around operators."""
    pos = start
    while pos and (text[pos - 1].isspace() or text[pos - 1] in "([\"'“"):
        pos -= 1
    if pos == 0:
        return True
    prev = text[pos - 1]
    if pos >= 2 and text[pos - 2].isdecimal() and prev in ",eE:":
        return False
    if prev in "=:":
        return True
    if prev.isdecimal():
        return "\n" in text[pos:start]
    return pos < start and text[pos].isspace() and (prev.isalpha() or prev in ".,;!?")


def extract_gsm8k_final_answer(text: str) -> str | None:
    """Read the complete decimal after the last GSM8K marker."""
    _, marker, tail = text.rpartition("####")
    return _number_text(_NUMBER_RE.match(tail.lstrip()), prose=True) if marker else None


def extract_boxed_or_last_number(text: str) -> str | None:
    """Read the last box, then the final GSM8K marker, then the last standalone number."""
    box = text.rfind(_BOXED_MARKER)
    if box >= 0:
        boxed = _extract_last_boxed(text[box:]) or ""
        return _number_text(_NUMBER_RE.fullmatch(boxed.strip()))
    if "####" in text:
        return extract_gsm8k_final_answer(text)
    last = None
    for match in _NUMBER_RE.finditer(text):
        last = match
    if last is None or not _starts_prose_number(text, last.start()):
        return None
    return _number_text(last, prose=True)


def _canonical_decimal(value: str) -> Decimal | None:
    try:
        number = Decimal(value)
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    return number


def math_reward(sample: object, rollout: object) -> RubricOutput:
    """Score a rollout against the exact expected decimal answer stored in ``sample.metadata``.

    ``RubricOutput`` itself rejects nonfinite rewards; the reward computed
    here is always 0.0 or 1.0.
    """
    metadata = getattr(sample, "metadata", {}) or {}
    expected_raw = str(metadata.get("expected", metadata.get("answer", "")))
    expected = _number_text(_NUMBER_RE.fullmatch(expected_raw.strip()))
    if expected is None:
        raise ValueError(f"expected answer is not a finite decimal: {expected_raw!r}")
    extracted = extract_boxed_or_last_number(rollout_text(rollout))
    correct = extracted is not None and Decimal(extracted) == Decimal(expected)
    reward = 1.0 if correct else 0.0
    return RubricOutput(
        reward=reward,
        breakdown={"correct": reward, "extracted": extracted, "expected": expected_raw},
    )


# ---------------------------------------------------------------------------
# Strict boxed reward (OpenMathInstruct-style)
# ---------------------------------------------------------------------------

_BOXED_MARKER = "\\boxed{"


def _extract_last_boxed(text: str) -> str | None:
    """Return the content of the last *complete* ``\\boxed{...}`` marker.

    Braces are balanced from each ``\\boxed{`` occurrence, so nested groups
    (e.g. ``\\boxed{\\frac{1}{2}}``) resolve correctly. When the last marker is
    unbalanced, the previous complete one is used; ``None`` means no complete
    marker exists.
    """
    last: str | None = None
    start = 0
    while True:
        index = text.find(_BOXED_MARKER, start)
        if index == -1:
            return last
        content_start = index + len(_BOXED_MARKER)
        depth = 1
        cursor = content_start
        while cursor < len(text) and depth > 0:
            if text[cursor] == "{":
                depth += 1
            elif text[cursor] == "}":
                depth -= 1
            cursor += 1
        if depth == 0:
            last = text[content_start : cursor - 1]
        start = index + len("\\boxed")


def _take_braced(text: str) -> tuple[str | None, str]:
    """Split a leading ``{...}`` group into (content, remainder).

    ``(None, text)`` when ``text`` does not start with a balanced braced
    group; braces are required (single-token LaTeX arguments are rejected).
    """
    if not text.startswith("{"):
        return None, text
    depth = 0
    for index, char in enumerate(text):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[1:index], text[index + 1 :]
    return None, text


def _strip_outer_braces(text: str) -> str:
    """Remove braced layers that wrap the entire value, e.g. ``{{42}}`` -> ``42``."""
    while len(text) >= 2 and text[0] == "{" and text[-1] == "}":
        depth = 0
        closes_at_end = False
        for index, char in enumerate(text):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    closes_at_end = index == len(text) - 1
                    break
        if not closes_at_end:
            return text
        text = text[1:-1].strip()
    return text


_ASSIGNMENT_RE = re.compile(r"([A-Za-z](?:_?\{?[A-Za-z0-9]+\}?)*)\s*=\s*(?P<value>.+)")
_LATEX_FRACTION_PREFIXES = ("\\dfrac", "\\frac")
_SLASH_FRACTION_RE = re.compile(r"(?P<numerator>\d+)\s*/\s*(?P<denominator>\d+)")
_PLAIN_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_THOUSANDS_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def canonical_math_value(text: str) -> Fraction | None:
    """Canonicalize a math answer into an exact ``fractions.Fraction``.

    Supported forms: integers, decimals, scientific notation (``1.2e3``),
    plain fractions (``1/2``), LaTeX ``\\frac``/``\\dfrac`` (nestable),
    legal thousands separators (``2,500``), and assignments (``x = 42``).
    Lists (``1,2,3``), illegal thousands groupings (``12,34``), and
    unsupported expressions (``\\sqrt{2}``, ``2+3``) return ``None``.
    Returns ``None`` for non-string input.
    """
    if not isinstance(text, str):
        return None
    return _canonical_value(text.strip())


def _canonical_value(text: str) -> Fraction | None:
    if not text:
        return None
    text = _strip_outer_braces(text)
    if not text:
        return None
    assignment = _ASSIGNMENT_RE.fullmatch(text)
    if assignment is not None:
        return _canonical_value(assignment.group("value").strip())
    sign = 1
    if text[0] in "+-":
        if text[0] == "-":
            sign = -1
        text = text[1:].strip()
        if not text:
            return None
    latex_fraction = _parse_latex_fraction(text)
    if latex_fraction is not None:
        return sign * latex_fraction
    slash = _SLASH_FRACTION_RE.fullmatch(text)
    if slash is not None:
        denominator = int(slash.group("denominator"))
        if denominator == 0:
            return None
        return sign * Fraction(int(slash.group("numerator")), denominator)
    number = _parse_plain_number(text)
    if number is not None:
        return sign * number
    return None


def _parse_latex_fraction(text: str) -> Fraction | None:
    """Parse ``\\frac{a}{b}`` / ``\\dfrac{a}{b}`` with recursively canonical parts."""
    for prefix in _LATEX_FRACTION_PREFIXES:
        if not text.startswith(prefix):
            continue
        numerator, rest = _take_braced(text[len(prefix) :].lstrip())
        if numerator is None:
            return None
        denominator, rest = _take_braced(rest.lstrip())
        if denominator is None or rest.strip():
            return None
        numerator_value = _canonical_value(numerator)
        denominator_value = _canonical_value(denominator)
        if numerator_value is None or denominator_value is None or denominator_value == 0:
            return None
        return numerator_value / denominator_value
    return None


def _parse_plain_number(text: str) -> Fraction | None:
    """Parse an integer/decimal/scientific literal with optional legal thousands."""
    if "," in text:
        if _THOUSANDS_NUMBER_RE.fullmatch(text) is None:
            return None
        text = text.replace(",", "")
    elif _PLAIN_NUMBER_RE.fullmatch(text) is None:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    return Fraction(value)


_DEGREE_SUFFIX_RE = re.compile(
    r"(?P<value>.+?)(?:\^\\circ|\\text\{\s*degrees?\s*\})\s*$"
)


def _canonical_boxed_value(text: str, *, allow_dollars: bool = False) -> Fraction | None:
    if allow_dollars:
        # Only an entire monetary literal may follow the currency prefix.
        amount = text.strip()
        for prefix in (r"\$", "$"):
            if amount.startswith(prefix):
                return _parse_plain_number(amount[len(prefix) :].strip())
    value = canonical_math_value(text)
    if value is not None:
        return value
    degree = _DEGREE_SUFFIX_RE.fullmatch(text.strip())
    if degree is None:
        return None
    return canonical_math_value(degree.group("value").strip())


def _rollout_finish_reason(source: object) -> str | None:
    completion = source
    if isinstance(source, Rollout):
        if not source.turns:
            return None
        completion = source.turns[-1].completion
    return getattr(completion, "finish_reason", None)


def _expected_answer(sample: object) -> str:
    metadata = getattr(sample, "metadata", {}) or {}
    return str(metadata.get("expected", metadata.get("answer", "")))


def _score_boxed_answer(text: str, expected_raw: str, *, allow_dollars: bool = False) -> RubricOutput:
    expected = canonical_math_value(expected_raw)
    if expected is None:
        raise ValueError(f"expected answer is not a supported math value: {expected_raw!r}")
    boxed = _extract_last_boxed(text)
    extracted = _canonical_boxed_value(boxed, allow_dollars=allow_dollars) if boxed is not None else None
    correct = 1.0 if extracted is not None and extracted == expected else 0.0
    return RubricOutput(
        reward=correct,
        breakdown={"correct": correct, "extracted": boxed, "expected": expected_raw},
    )


def boxed_math_reward(sample: object, rollout: object) -> RubricOutput:
    """Strict boxed reward: score only the last complete ``\\boxed{...}`` value.

    The reward is 1.0 iff the completion finished with ``finish_reason ==
    "stop"``, carries at least one complete ``\\boxed{...}`` marker, and the
    canonical value of the last complete marker equals the canonical expected
    answer from ``sample.metadata``. A predicted numeric value may carry a
    degree suffix (``^\\circ`` or ``\\text{degrees}``); expected-answer dataset
    filtering remains unchanged. There is deliberately no last-number
    fallback: a missing marker or a non-"stop" finish scores 0.0. An expected
    answer that :func:`canonical_math_value` cannot parse raises
    ``ValueError`` instead of being silently scored. ``RubricOutput`` itself
    rejects nonfinite rewards; the reward computed here is always 0.0 or 1.0.
    """
    text = rollout_text(rollout) if _rollout_finish_reason(rollout) == "stop" else ""
    return _score_boxed_answer(text, _expected_answer(sample))


def score_kimi_boxed_math(text: str, expected: str, *, finish_reason: str) -> RubricOutput | None:
    """Score a raw Kimi online reply. Exclude length cutoffs before group statistics.

    The caller must exclude earlier truncated turns too. A plain reply can
    still be correct. Accept a dollar sign on a boxed amount, leaving
    gold values numeric. Track thinking-format compliance independently.
    """
    from titaninfra.rl.environments.renderer import KimiVLRenderer

    if finish_reason == "length":
        return None
    if finish_reason in ("parse_error", "error_parse"):
        return _score_boxed_answer("", expected)
    if finish_reason != "stop":
        raise ValueError(f"unsupported Kimi math finish_reason: {finish_reason!r}")
    answer = KimiVLRenderer.answer_text(text)
    # A foreign reasoning wrapper must not expose its box as a plain answer.
    if "<think>" in answer or "</think>" in answer:
        answer = ""
    return _score_boxed_answer(answer, expected, allow_dollars=True)


def kimi_boxed_math_reward(sample: object, rollout: Completion | Rollout) -> RubricOutput | None:
    """Opt-in function rubric for Kimi math. Keep the sampled completion intact."""
    if isinstance(rollout, Rollout):
        if rollout.is_truncated:
            return None
        if not rollout.turns:
            raise ValueError("cannot score a Kimi math rollout without turns")
        rollout = rollout.turns[-1].completion
    return score_kimi_boxed_math(
        rollout_text(rollout), _expected_answer(sample), finish_reason=rollout.finish_reason
    )
