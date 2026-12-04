"""Deterministic pure-Python verifiers for the 25 active official IFEval instruction IDs.

One checker per official registry ID (google-research ``instruction_following_eval``,
``instructions_registry.py``); no I/O, no network, no torch/datasets/transformers and
no official google-research code. Semantics follow the official checkers:

- keyword existence/frequency and forbidden words are case-insensitive literal
  substring / word-boundary matches; letter frequency counts lowercase letters;
- sentence counts use a deterministic ``.``/``!``/``?`` segmentation, word counts
  use whitespace tokenization, ``***`` separates counted paragraphs and blank
  lines separate first-word paragraphs;
- placeholders are ``[...]`` spans, highlights are single-line ``*...*`` or
  ``**...**`` spans with non-empty content, bullets are ``*``/``-`` lines,
  sections are ``<marker> <number>`` splits, titles are ``<<...>>`` spans;
- JSON responses are parsed as one whole JSON value after stripping a single
  Markdown code fence; two responses are separated by exactly ``******`` and
  must differ; ``repeat_prompt`` compares against the turn-level prompt;
- case rules use ``str.isupper``/``str.islower`` and ``\\b[A-Z]+\\b`` counting;
  ``no_comma`` forbids commas; ``quotation`` requires whole-response double
  quotes; ``end_checker`` requires the response to end with the phrase;
- ``language:response_language`` uses ``langdetect`` with a fixed seed and
  normalizes ``zh-cn``/``zh-tw`` to ``zh``; undetectable text fails closed.

Empty string kwarg values — including empty string items inside list kwargs —
are accepted and scored (the official registry performs no value-level
non-empty validation; the pinned Multi-IF revision publishes such rows, e.g.
``first_word: ""``), while structural malformation — unknown IDs,
missing/unknown kwargs, wrongly typed values, invalid relations/language
codes/counts — always raises instead of returning ``False``.

Deliberate divergences from the official nltk/langdetect pipeline (no bit-level
parity claim): keywords and section markers are matched literally (never as
regex patterns), sentence/word tokenization is pure Python instead of nltk,
``english_capital`` runs no language detection, undetectable language fails
closed instead of defaulting to pass, and verifier/config errors always raise
instead of returning ``False``.
"""

from __future__ import annotations

import json
import re
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

__all__ = ["SUPPORTED_INSTRUCTION_IDS", "check_instruction"]

_RELATIONS = ("less than", "at least")
_REPEAT_PROMPT_ID = "combination:repeat_prompt"
_LANGDETECT_SEED = 0
# DetectorFactory.seed is process-global state; seed assignment and detection
# run under this lock so concurrent language checks stay deterministic.
_LANGDETECT_LOCK = threading.Lock()
_ZH_ALIASES = frozenset({"zh", "zh-cn", "zh-tw"})
# langdetect 1.0.9 ships these 55 detection profiles; bare "zh" is accepted as
# an alias and normalized the same way as the zh-cn/zh-tw profile codes.
_LANGDETECT_PROFILES = frozenset(
    {
        "af",
        "ar",
        "bg",
        "bn",
        "ca",
        "cs",
        "cy",
        "da",
        "de",
        "el",
        "en",
        "es",
        "et",
        "fa",
        "fi",
        "fr",
        "gu",
        "he",
        "hi",
        "hr",
        "hu",
        "id",
        "it",
        "ja",
        "kn",
        "ko",
        "lt",
        "lv",
        "mk",
        "ml",
        "mr",
        "ne",
        "nl",
        "no",
        "pa",
        "pl",
        "pt",
        "ro",
        "ru",
        "sk",
        "sl",
        "so",
        "sq",
        "sv",
        "sw",
        "ta",
        "te",
        "th",
        "tl",
        "tr",
        "uk",
        "ur",
        "vi",
        "zh-cn",
        "zh-tw",
    }
)
_SUPPORTED_LANGUAGE_CODES = _LANGDETECT_PROFILES | {"zh"}
_CONSTRAINED_RESPONSE_OPTIONS = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
_STAR_PARAGRAPH_SPLIT_RE = re.compile(r"\s?\*\*\*\s?")
_BLANK_LINE_SPLIT_RE = re.compile(r"\n\n")
_PLACEHOLDER_RE = re.compile(r"\[.*?\]")
_STAR_BULLET_RE = re.compile(r"^\s*\*[^\*].*$", re.MULTILINE)
_DASH_BULLET_RE = re.compile(r"^\s*-.*$", re.MULTILINE)
_SINGLE_HIGHLIGHT_RE = re.compile(r"\*[^\n\*]*\*")
_DOUBLE_HIGHLIGHT_RE = re.compile(r"\*\*[^\n\*]*\*\*")
_TITLE_RE = re.compile(r"<<[^\n]+>>")
_CAPITAL_WORD_RE = re.compile(r"\b[A-Z]+\b")
_JSON_FENCE_PREFIX_RE = re.compile(r"^```(?:json)?[ \t]*\r?\n?", re.IGNORECASE)
_FIRST_WORD_PUNCTUATION = frozenset({".", ",", "?", "!", "'", '"'})


def _compare(count: int, relation: str, threshold: int) -> bool:
    if relation == "less than":
        return count < threshold
    if relation == "at least":
        return count >= threshold
    raise ValueError(f"unsupported comparison relation {relation!r}")


def _detect_language(text: str) -> str:
    """Fixed-seed langdetect wrapper; "" when the text is undetectable."""
    try:
        from langdetect import DetectorFactory, LangDetectException, detect
    except ImportError as exc:
        raise ImportError(
            "language:response_language requires the lightweight 'langdetect' package; "
            "install it with: pip install 'langdetect>=0.1.9'"
        ) from exc
    with _LANGDETECT_LOCK:
        DetectorFactory.seed = _LANGDETECT_SEED
        try:
            return detect(text)
        except LangDetectException:
            return ""


def _normalize_language(code: str) -> str:
    return "zh" if code in _ZH_ALIASES else code


def _check_keyword_existence(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return all(re.search(re.escape(keyword), response, re.IGNORECASE) for keyword in kwargs["keywords"])


def _check_keyword_frequency(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    occurrences = len(re.findall(re.escape(kwargs["keyword"]), response, re.IGNORECASE))
    return _compare(occurrences, kwargs["relation"], kwargs["frequency"])


def _check_forbidden_words(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return not any(
        re.search(r"\b" + re.escape(word) + r"\b", response, re.IGNORECASE) for word in kwargs["forbidden_words"]
    )


def _check_letter_frequency(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    occurrences = Counter(response.lower())[kwargs["letter"].lower()]
    return _compare(occurrences, kwargs["let_relation"], kwargs["let_frequency"])


def _check_response_language(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    detected = _normalize_language(_detect_language(response))
    if not detected:
        return False
    return detected == _normalize_language(kwargs["language"])


def _check_number_sentences(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    stripped = response.strip()
    sentences = [part for part in _SENTENCE_BOUNDARY_RE.split(stripped) if part.strip()] if stripped else []
    return _compare(len(sentences), kwargs["relation"], kwargs["num_sentences"])


def _check_number_paragraphs(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    paragraphs = _STAR_PARAGRAPH_SPLIT_RE.split(response)
    return sum(1 for paragraph in paragraphs if paragraph.strip()) == kwargs["num_paragraphs"]


def _check_number_words(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return _compare(len(response.split()), kwargs["relation"], kwargs["num_words"])


def _check_nth_paragraph_first_word(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    paragraphs = _BLANK_LINE_SPLIT_RE.split(response)
    num_paragraphs = sum(1 for paragraph in paragraphs if paragraph.strip())
    if kwargs["nth_paragraph"] > num_paragraphs:
        return False
    paragraph = paragraphs[kwargs["nth_paragraph"] - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    first_word = ""
    for letter in word:
        if letter in _FIRST_WORD_PUNCTUATION:
            break
        first_word += letter.lower()
    return num_paragraphs == kwargs["num_paragraphs"] and first_word == kwargs["first_word"].lower()


def _check_number_placeholders(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return len(_PLACEHOLDER_RE.findall(response)) >= kwargs["num_placeholders"]


def _check_postscript(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    value = response.lower()
    marker = kwargs["postscript_marker"]
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
    return bool(re.findall(pattern, value, flags=re.MULTILINE))


def _check_number_bullet_lists(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    num_bullets = len(_STAR_BULLET_RE.findall(response)) + len(_DASH_BULLET_RE.findall(response))
    return num_bullets == kwargs["num_bullets"]


def _check_constrained_response(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return any(option in response for option in _CONSTRAINED_RESPONSE_OPTIONS)


def _check_number_highlighted_sections(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    num_highlights = 0
    for highlight in _SINGLE_HIGHLIGHT_RE.findall(response):
        if highlight.strip("*").strip():
            num_highlights += 1
    for highlight in _DOUBLE_HIGHLIGHT_RE.findall(response):
        if highlight.removeprefix("**").removesuffix("**").strip():
            num_highlights += 1
    return num_highlights >= kwargs["num_highlights"]


def _check_multiple_sections(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    pattern = r"\s?" + re.escape(kwargs["section_spliter"]) + r"\s?\d+\s?"
    return len(re.split(pattern, response)) - 1 >= kwargs["num_sections"]


def _strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    prefix = _JSON_FENCE_PREFIX_RE.match(stripped)
    if prefix:
        stripped = stripped[prefix.end() :]
    if stripped.endswith("```"):
        stripped = stripped[:-3]
    return stripped.strip()


def _check_json_format(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    try:
        json.loads(_strip_markdown_fence(response))
    except ValueError:
        return False
    return True


def _check_title(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return any(title.lstrip("<").rstrip(">").strip() for title in _TITLE_RE.findall(response))


def _check_two_responses(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    valid_responses = []
    responses = response.split("******")
    for index, part in enumerate(responses):
        if not part.strip():
            if index != 0 and index != len(responses) - 1:
                return False
        else:
            valid_responses.append(part)
    return len(valid_responses) == 2 and valid_responses[0].strip() != valid_responses[1].strip()


def _check_repeat_prompt(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    if prompt is None:
        raise ValueError("combination:repeat_prompt requires the prompt argument to verify against")
    return response.strip().lower().startswith(prompt.strip().lower())


def _check_end_checker(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return response.strip().strip('"').lower().endswith(kwargs["end_phrase"].strip().lower())


def _check_capital_word_frequency(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return _compare(len(_CAPITAL_WORD_RE.findall(response)), kwargs["capital_relation"], kwargs["capital_frequency"])


def _check_english_capital(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return response.isupper()


def _check_english_lowercase(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return response.islower()


def _check_no_comma(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    return "," not in response


def _check_quotation(kwargs: Mapping[str, Any], response: str, prompt: str | None) -> bool:
    stripped = response.strip()
    return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'


@dataclass(frozen=True)
class _FieldSpec:
    kind: str  # "int" | "positive_int" | "str" | "str_list" | "relation" | "language"


@dataclass(frozen=True)
class _InstructionSpec:
    checker: Callable[[Mapping[str, Any], str, str | None], bool]
    fields: Mapping[str, _FieldSpec]


_REGISTRY: Mapping[str, _InstructionSpec] = MappingProxyType(
    {
        "keywords:existence": _InstructionSpec(_check_keyword_existence, {"keywords": _FieldSpec("str_list")}),
        "keywords:frequency": _InstructionSpec(
            _check_keyword_frequency,
            {"keyword": _FieldSpec("str"), "frequency": _FieldSpec("int"), "relation": _FieldSpec("relation")},
        ),
        "keywords:forbidden_words": _InstructionSpec(
            _check_forbidden_words, {"forbidden_words": _FieldSpec("str_list")}
        ),
        "keywords:letter_frequency": _InstructionSpec(
            _check_letter_frequency,
            {"letter": _FieldSpec("str"), "let_frequency": _FieldSpec("int"), "let_relation": _FieldSpec("relation")},
        ),
        "language:response_language": _InstructionSpec(_check_response_language, {"language": _FieldSpec("language")}),
        "length_constraints:number_sentences": _InstructionSpec(
            _check_number_sentences,
            {"num_sentences": _FieldSpec("int"), "relation": _FieldSpec("relation")},
        ),
        "length_constraints:number_paragraphs": _InstructionSpec(
            _check_number_paragraphs, {"num_paragraphs": _FieldSpec("int")}
        ),
        "length_constraints:number_words": _InstructionSpec(
            _check_number_words, {"num_words": _FieldSpec("int"), "relation": _FieldSpec("relation")}
        ),
        "length_constraints:nth_paragraph_first_word": _InstructionSpec(
            _check_nth_paragraph_first_word,
            {
                "num_paragraphs": _FieldSpec("int"),
                "nth_paragraph": _FieldSpec("positive_int"),
                "first_word": _FieldSpec("str"),
            },
        ),
        "detectable_content:number_placeholders": _InstructionSpec(
            _check_number_placeholders, {"num_placeholders": _FieldSpec("int")}
        ),
        "detectable_content:postscript": _InstructionSpec(_check_postscript, {"postscript_marker": _FieldSpec("str")}),
        "detectable_format:number_bullet_lists": _InstructionSpec(
            _check_number_bullet_lists, {"num_bullets": _FieldSpec("int")}
        ),
        "detectable_format:constrained_response": _InstructionSpec(_check_constrained_response, {}),
        "detectable_format:number_highlighted_sections": _InstructionSpec(
            _check_number_highlighted_sections, {"num_highlights": _FieldSpec("int")}
        ),
        "detectable_format:multiple_sections": _InstructionSpec(
            _check_multiple_sections,
            {"section_spliter": _FieldSpec("str"), "num_sections": _FieldSpec("int")},
        ),
        "detectable_format:json_format": _InstructionSpec(_check_json_format, {}),
        "detectable_format:title": _InstructionSpec(_check_title, {}),
        "combination:two_responses": _InstructionSpec(_check_two_responses, {}),
        "combination:repeat_prompt": _InstructionSpec(_check_repeat_prompt, {"prompt_to_repeat": _FieldSpec("str")}),
        "startend:end_checker": _InstructionSpec(_check_end_checker, {"end_phrase": _FieldSpec("str")}),
        "change_case:capital_word_frequency": _InstructionSpec(
            _check_capital_word_frequency,
            {"capital_frequency": _FieldSpec("int"), "capital_relation": _FieldSpec("relation")},
        ),
        "change_case:english_capital": _InstructionSpec(_check_english_capital, {}),
        "change_case:english_lowercase": _InstructionSpec(_check_english_lowercase, {}),
        "punctuation:no_comma": _InstructionSpec(_check_no_comma, {}),
        "startend:quotation": _InstructionSpec(_check_quotation, {}),
    }
)

SUPPORTED_INSTRUCTION_IDS: frozenset[str] = frozenset(_REGISTRY)


def _validate_field(instruction_id: str, name: str, spec: _FieldSpec, value: Any) -> None:
    if spec.kind in ("int", "positive_int"):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{instruction_id}: kwarg {name!r} must be an integer, got {type(value).__name__}")
        minimum = 1 if spec.kind == "positive_int" else 0
        if value < minimum:
            raise ValueError(f"{instruction_id}: kwarg {name!r} must be >= {minimum}, got {value}")
    elif spec.kind == "str":
        if not isinstance(value, str):
            raise TypeError(f"{instruction_id}: kwarg {name!r} must be a string, got {type(value).__name__}")
        # No non-empty rule: the official registry performs no value-level
        # validation, and the pinned Multi-IF revision publishes empty-string
        # kwargs (e.g. first_word=""), which are preserved and scored with
        # deterministic official-faithful semantics instead of being rejected.
    elif spec.kind == "str_list":
        if not isinstance(value, (list, tuple)):
            raise TypeError(
                f"{instruction_id}: kwarg {name!r} must be a list or tuple of strings, got {type(value).__name__}"
            )
        for item in value:
            if not isinstance(item, str):
                raise TypeError(f"{instruction_id}: kwarg {name!r} items must be strings, got {type(item).__name__}")
            # No non-empty rule, matching the str fields: the official registry
            # performs no item-level validation, so empty items are scored with
            # official semantics (an empty forbidden word matches everywhere).
    elif spec.kind == "relation":
        if not isinstance(value, str):
            raise TypeError(f"{instruction_id}: kwarg {name!r} must be a string, got {type(value).__name__}")
        if value not in _RELATIONS:
            raise ValueError(f"{instruction_id}: kwarg {name!r} must be one of {_RELATIONS}, got {value!r}")
    elif spec.kind == "language":
        if not isinstance(value, str):
            raise TypeError(f"{instruction_id}: kwarg {name!r} must be a string, got {type(value).__name__}")
        if value not in _SUPPORTED_LANGUAGE_CODES:
            raise ValueError(f"{instruction_id}: kwarg {name!r} is not a supported language code: {value!r}")
    else:
        raise AssertionError(f"unknown field kind {spec.kind!r}")


def check_instruction(
    instruction_id: str,
    kwargs: Mapping[str, Any],
    response: str,
    *,
    prompt: str | None = None,
) -> bool:
    """Check one response against one official IFEval instruction instance.

    Returns ``True``/``False`` for a well-formed instruction instance. Unknown
    IDs, malformed kwargs and verifier contract violations raise
    ``ValueError``/``TypeError`` — they are never reported as ``False`` model
    failures. ``prompt`` is the turn-level prompt text, required only by
    ``combination:repeat_prompt`` (the response must start with it).
    """
    if not isinstance(instruction_id, str):
        raise TypeError(f"instruction_id must be a string, got {type(instruction_id).__name__}")
    spec = _REGISTRY.get(instruction_id)
    if spec is None:
        raise ValueError(f"unsupported instruction ID {instruction_id!r}")
    if not isinstance(kwargs, Mapping):
        raise TypeError(f"kwargs for {instruction_id!r} must be a mapping, got {type(kwargs).__name__}")
    if not isinstance(response, str):
        raise TypeError(f"response for {instruction_id!r} must be a string, got {type(response).__name__}")
    non_string_keys = [key for key in kwargs if not isinstance(key, str)]
    if non_string_keys:
        raise TypeError(f"{instruction_id}: kwarg names must be strings, got {non_string_keys!r}")
    unknown = sorted(set(kwargs) - set(spec.fields))
    if unknown:
        raise ValueError(f"{instruction_id}: unknown kwargs {unknown}")
    missing = sorted(set(spec.fields) - set(kwargs))
    if missing:
        raise ValueError(f"{instruction_id}: missing required kwargs {missing}")
    for name, field_spec in spec.fields.items():
        _validate_field(instruction_id, name, field_spec, kwargs[name])
    if instruction_id == _REPEAT_PROMPT_ID:
        if prompt is None:
            raise ValueError("combination:repeat_prompt requires the prompt argument to verify against")
        if not isinstance(prompt, str):
            raise TypeError(f"prompt for {instruction_id!r} must be a string, got {type(prompt).__name__}")
        if not prompt.strip():
            raise ValueError("combination:repeat_prompt requires a non-empty prompt")
    return bool(spec.checker(kwargs, response, prompt))
