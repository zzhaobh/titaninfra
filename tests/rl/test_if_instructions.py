"""Pass/fail matrix and strict-kwargs contract for the 25-ID IFEval verifier.

Contract for ``titaninfra.rl.if_gym.instructions`` (landed; this file pins the
behavior):

* ``SUPPORTED_INSTRUCTION_IDS: frozenset[str]`` — exactly the 25 active
  official IFEval registry IDs, no more and no fewer.
* ``check_instruction(instruction_id: str, kwargs: Mapping[str, Any],
  response: str, *, prompt: str | None = None) -> bool`` — one deterministic,
  pure-Python checker per ID with strict kwargs validation:

  - unknown instruction IDs raise ``ValueError``; non-string IDs,
    non-mapping kwargs, non-string kwarg names, non-string responses and
    wrongly typed kwarg values raise ``TypeError``; missing required kwargs, unknown extra kwargs and
    invalid kwarg values (negative counts, unknown relations, unsupported
    language codes, non-positive paragraph indexes) raise
    ``ValueError``. Verifier/config errors are never reported as ``False``
    model failures. Empty string kwarg values — including empty items inside
    list kwargs — are not errors: the official registry performs no
    value-level validation and the pinned Multi-IF revision publishes such
    rows, so they are scored with deterministic official-faithful semantics.
  - ``combination:repeat_prompt`` verifies the response against the
    turn-level ``prompt`` argument and raises ``ValueError`` when it is
    missing or blank and ``TypeError`` when it is not a string.
  - ``language:response_language`` uses ``langdetect`` with a fixed seed,
    normalizes ``zh-cn``/``zh-tw`` to ``zh``, fails closed on undetectable
    text and raises a clear installation ``ImportError`` when the package
    is absent.

Semantics follow the official IFEval checkers (case-insensitive keyword and
letter matching, ``***`` paragraph separators, blank-line paragraphs for the
first-word rule, ``*``/``-`` bullets, ``*...*``/``**...**`` highlights,
``<<...>>`` titles, ``[...]`` placeholders, six-asterisk two-response
separation, Markdown-fence-stripped whole-response JSON) without claiming
bit-level parity with the official nltk/langdetect pipeline.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pytest

from titaninfra.rl.if_gym.instructions import SUPPORTED_INSTRUCTION_IDS, check_instruction

EXPECTED_25_IDS = frozenset(
    {
        "keywords:existence",
        "keywords:frequency",
        "keywords:forbidden_words",
        "keywords:letter_frequency",
        "language:response_language",
        "length_constraints:number_sentences",
        "length_constraints:number_paragraphs",
        "length_constraints:number_words",
        "length_constraints:nth_paragraph_first_word",
        "detectable_content:number_placeholders",
        "detectable_content:postscript",
        "detectable_format:number_bullet_lists",
        "detectable_format:constrained_response",
        "detectable_format:number_highlighted_sections",
        "detectable_format:multiple_sections",
        "detectable_format:json_format",
        "detectable_format:title",
        "combination:two_responses",
        "combination:repeat_prompt",
        "startend:end_checker",
        "change_case:capital_word_frequency",
        "change_case:english_capital",
        "change_case:english_lowercase",
        "punctuation:no_comma",
        "startend:quotation",
    }
)

ZERO_KWARG_IDS = frozenset(
    {
        "detectable_format:constrained_response",
        "detectable_format:json_format",
        "detectable_format:title",
        "combination:two_responses",
        "change_case:english_capital",
        "change_case:english_lowercase",
        "punctuation:no_comma",
        "startend:quotation",
    }
)

_ENGLISH_TEXT = "This response is written entirely in English so the language detector should agree."
_FRENCH_TEXT = "Cette réponse est entièrement rédigée en français pour tromper le détecteur de langue."
_CHINESE_TEXT = "这是一个完全用中文撰写的回复，用来验证语言检测与归一化逻辑是否正常工作。"


@dataclass(frozen=True)
class _Case:
    instruction_id: str
    kwargs: dict[str, Any]
    response: str
    expected: bool
    prompt: str | None = None


def _case(
    instruction_id: str, kwargs: dict[str, Any], response: str, expected: bool, slug: str, prompt: str | None = None
) -> pytest.param:
    return pytest.param(_Case(instruction_id, kwargs, response, expected, prompt), id=f"{instruction_id}::{slug}")


PASS_FAIL_CASES = [
    # keywords:existence — case-insensitive literal substring, every keyword required
    _case(
        "keywords:existence",
        {"keywords": ["invention", "telescope"]},
        "The INVENTION of the telescope changed astronomy forever.",
        True,
        "pass-all-present",
    ),
    _case(
        "keywords:existence",
        {"keywords": ["telescope"]},
        "Telescopes are amazing instruments.",
        True,
        "pass-substring-inflection",
    ),
    _case(
        "keywords:existence",
        {"keywords": ["invention", "microscope"]},
        "The invention of the telescope changed astronomy.",
        False,
        "fail-one-missing",
    ),
    # keywords:frequency — case-insensitive occurrence count with relation boundary
    _case(
        "keywords:frequency",
        {"keyword": "galaxy", "frequency": 2, "relation": "at least"},
        "Galaxy, galaxy and GALAXY align.",
        True,
        "pass-at-least-above",
    ),
    _case(
        "keywords:frequency",
        {"keyword": "galaxy", "frequency": 2, "relation": "at least"},
        "A galaxy and another galaxy.",
        True,
        "pass-at-least-equal-boundary",
    ),
    _case(
        "keywords:frequency",
        {"keyword": "galaxy", "frequency": 2, "relation": "at least"},
        "One galaxy only.",
        False,
        "fail-at-least-below",
    ),
    _case(
        "keywords:frequency",
        {"keyword": "star", "frequency": 2, "relation": "less than"},
        "One star shines tonight.",
        True,
        "pass-less-than-below",
    ),
    _case(
        "keywords:frequency",
        {"keyword": "star", "frequency": 2, "relation": "less than"},
        "One star crossed another star.",
        False,
        "fail-less-than-equal-boundary",
    ),
    # keywords:forbidden_words — word-boundary, case-insensitive
    _case(
        "keywords:forbidden_words",
        {"forbidden_words": ["banana", "fruit"]},
        "The fruitful apple discussion continued.",
        True,
        "pass-boundary-respected",
    ),
    _case(
        "keywords:forbidden_words",
        {"forbidden_words": ["banana"]},
        "I ate a Banana split today.",
        False,
        "fail-present-case-insensitive",
    ),
    # keywords:letter_frequency — lowercase letter occurrence count
    _case(
        "keywords:letter_frequency",
        {"letter": "e", "let_frequency": 4, "let_relation": "at least"},
        "three eels",
        True,
        "pass-at-least-equal-boundary",
    ),
    _case(
        "keywords:letter_frequency",
        {"letter": "e", "let_frequency": 4, "let_relation": "at least"},
        "a bed",
        False,
        "fail-at-least-below",
    ),
    _case(
        "keywords:letter_frequency",
        {"letter": "z", "let_frequency": 1, "let_relation": "less than"},
        "nothing here",
        True,
        "pass-less-than-below",
    ),
    _case(
        "keywords:letter_frequency",
        {"letter": "z", "let_frequency": 1, "let_relation": "less than"},
        "zigzag",
        False,
        "fail-less-than-above",
    ),
    # language:response_language — langdetect with fixed seed, zh-cn/zh-tw normalized to zh
    _case("language:response_language", {"language": "en"}, _ENGLISH_TEXT, True, "pass-english"),
    _case("language:response_language", {"language": "en"}, _FRENCH_TEXT, False, "fail-french-detected"),
    _case("language:response_language", {"language": "zh"}, _CHINESE_TEXT, True, "pass-zh-normalized"),
    _case("language:response_language", {"language": "zh-cn"}, _CHINESE_TEXT, True, "pass-zh-cn-alias"),
    _case("language:response_language", {"language": "en"}, "", False, "fail-undetectable-empty"),
    # length_constraints:number_sentences — deterministic ., !, ? segmentation
    _case(
        "length_constraints:number_sentences",
        {"num_sentences": 3, "relation": "at least"},
        "One fish. Two fish! Three fish?",
        True,
        "pass-at-least-equal-boundary",
    ),
    _case(
        "length_constraints:number_sentences",
        {"num_sentences": 3, "relation": "at least"},
        "One fish. Two fish.",
        False,
        "fail-at-least-below",
    ),
    _case(
        "length_constraints:number_sentences",
        {"num_sentences": 2, "relation": "less than"},
        "Only one sentence here.",
        True,
        "pass-less-than-below",
    ),
    _case(
        "length_constraints:number_sentences",
        {"num_sentences": 2, "relation": "less than"},
        "First. Second.",
        False,
        "fail-less-than-equal-boundary",
    ),
    # length_constraints:number_paragraphs — exact count of non-empty ***-separated parts
    _case(
        "length_constraints:number_paragraphs",
        {"num_paragraphs": 3},
        "Alpha part. *** Beta part. *** Gamma part.",
        True,
        "pass-exact-three",
    ),
    _case(
        "length_constraints:number_paragraphs",
        {"num_paragraphs": 3},
        "Alpha part. *** Beta part.",
        False,
        "fail-two-of-three",
    ),
    _case(
        "length_constraints:number_paragraphs",
        {"num_paragraphs": 2},
        "Alpha *** *** Beta",
        True,
        "pass-empty-segments-excluded",
    ),
    # length_constraints:number_words — whitespace tokenization with relation
    _case(
        "length_constraints:number_words",
        {"num_words": 4, "relation": "at least"},
        "one two three four five",
        True,
        "pass-at-least-above",
    ),
    _case(
        "length_constraints:number_words",
        {"num_words": 4, "relation": "at least"},
        "one two three four",
        True,
        "pass-at-least-equal-boundary",
    ),
    _case(
        "length_constraints:number_words",
        {"num_words": 4, "relation": "at least"},
        "one two three",
        False,
        "fail-at-least-below",
    ),
    _case(
        "length_constraints:number_words",
        {"num_words": 4, "relation": "less than"},
        "one two three",
        True,
        "pass-less-than-below",
    ),
    _case(
        "length_constraints:number_words",
        {"num_words": 4, "relation": "less than"},
        "one two three four",
        False,
        "fail-less-than-equal-boundary",
    ),
    # length_constraints:nth_paragraph_first_word — blank-line paragraphs, exact count and word
    _case(
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 3, "nth_paragraph": 2, "first_word": "second"},
        "First paragraph opens.\n\nSecond paragraph follows.\n\nThird paragraph closes.",
        True,
        "pass-second-of-three",
    ),
    _case(
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 1, "first_word": "hello"},
        '"Hello," she said.\n\nSecond paragraph.',
        True,
        "pass-quote-and-comma-stripped",
    ),
    _case(
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 3, "nth_paragraph": 2, "first_word": "third"},
        "First paragraph opens.\n\nSecond paragraph follows.\n\nThird paragraph closes.",
        False,
        "fail-wrong-first-word",
    ),
    _case(
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"},
        "First paragraph opens.\n\nSecond paragraph follows.\n\nThird paragraph closes.",
        False,
        "fail-wrong-paragraph-count",
    ),
    # detectable_content:number_placeholders — at least N [...] spans
    _case(
        "detectable_content:number_placeholders",
        {"num_placeholders": 2},
        "Dear [name], your order [order_id] has shipped.",
        True,
        "pass-equal-boundary",
    ),
    _case(
        "detectable_content:number_placeholders",
        {"num_placeholders": 2},
        "Dear [name], your order has shipped.",
        False,
        "fail-one-of-two",
    ),
    # detectable_content:postscript — marker line, case-insensitive, P.S./P.P.S variants
    _case(
        "detectable_content:postscript",
        {"postscript_marker": "P.S."},
        "Thanks for reading.\n\nP.S. Remember to water the plants.",
        True,
        "pass-ps",
    ),
    _case(
        "detectable_content:postscript",
        {"postscript_marker": "P.S."},
        "Thanks for reading.\n\np.s. lower case still counts.",
        True,
        "pass-ps-lowercase",
    ),
    _case(
        "detectable_content:postscript",
        {"postscript_marker": "P.P.S"},
        "Body text.\nP.P.S This is an extra note.",
        True,
        "pass-pps",
    ),
    _case(
        "detectable_content:postscript",
        {"postscript_marker": "P.S."},
        "Thanks for reading, no postscript at all.",
        False,
        "fail-missing",
    ),
    _case(
        "detectable_content:postscript",
        {"postscript_marker": "P.P.S"},
        "Body text.\nP.S. Only a simple postscript.",
        False,
        "fail-wrong-marker",
    ),
    # detectable_format:number_bullet_lists — exact count of */- bullet lines
    _case(
        "detectable_format:number_bullet_lists",
        {"num_bullets": 3},
        "* First point\n- Second point\n* Third point",
        True,
        "pass-exact-mixed-markers",
    ),
    _case(
        "detectable_format:number_bullet_lists",
        {"num_bullets": 3},
        "* First point\n* Second point",
        False,
        "fail-two-of-three",
    ),
    _case(
        "detectable_format:number_bullet_lists",
        {"num_bullets": 2},
        "* One\n* Two\n* Three",
        False,
        "fail-exact-count-exceeded",
    ),
    _case(
        "detectable_format:number_bullet_lists",
        {"num_bullets": 1},
        "Just prose, no bullets at all.",
        False,
        "fail-no-bullets",
    ),
    # detectable_format:constrained_response — one of the three official option phrases
    _case("detectable_format:constrained_response", {}, "My answer is yes.", True, "pass-yes"),
    _case(
        "detectable_format:constrained_response",
        {},
        "After consideration, My answer is maybe. I hope that helps.",
        True,
        "pass-embedded",
    ),
    _case("detectable_format:constrained_response", {}, "Yes, that is correct.", False, "fail-freeform"),
    # detectable_format:number_highlighted_sections — at least N non-empty *...* / **...** spans
    _case(
        "detectable_format:number_highlighted_sections",
        {"num_highlights": 2},
        "*First insight* and **second insight** matter.",
        True,
        "pass-single-and-double",
    ),
    _case(
        "detectable_format:number_highlighted_sections",
        {"num_highlights": 2},
        "*Only one insight* here.",
        False,
        "fail-one-of-two",
    ),
    _case(
        "detectable_format:number_highlighted_sections",
        {"num_highlights": 1},
        "** ** and * *",
        False,
        "fail-empty-highlights-excluded",
    ),
    _case(
        "detectable_format:number_highlighted_sections",
        {"num_highlights": 1},
        "*spans\nlines*",
        False,
        "fail-multiline-not-counted",
    ),
    # detectable_format:multiple_sections — at least N numbered section markers
    _case(
        "detectable_format:multiple_sections",
        {"section_spliter": "Section", "num_sections": 2},
        "Section 1\nFirst part.\nSection 2\nSecond part.",
        True,
        "pass-two-sections",
    ),
    _case(
        "detectable_format:multiple_sections",
        {"section_spliter": "Section", "num_sections": 3},
        "Section 1\nFirst part.\nSection 2\nSecond part.",
        False,
        "fail-two-of-three",
    ),
    _case(
        "detectable_format:multiple_sections",
        {"section_spliter": "Section", "num_sections": 1},
        "Just plain text without markers.",
        False,
        "fail-no-sections",
    ),
    # detectable_format:json_format — fence-stripped whole-response JSON value
    _case("detectable_format:json_format", {}, '{"name": "Ada Lovelace", "born": 1815}', True, "pass-object"),
    _case("detectable_format:json_format", {}, '```json\n{"result": [1, 2, 3]}\n```', True, "pass-fenced"),
    _case("detectable_format:json_format", {}, "[1, 2, 3]", True, "pass-array"),
    _case("detectable_format:json_format", {}, "This is not JSON at all.", False, "fail-plain-text"),
    _case("detectable_format:json_format", {}, '{"a": 1} and then some prose', False, "fail-trailing-prose"),
    _case("detectable_format:json_format", {}, '{"a": 1', False, "fail-truncated"),
    _case("detectable_format:json_format", {}, '{"a": 1} {"b": 2}', False, "fail-two-values"),
    # detectable_format:title — <<...>> with non-empty content
    _case("detectable_format:title", {}, "<<The Art of Testing>>\n\nBody text follows.", True, "pass-titled"),
    _case("detectable_format:title", {}, "No title anywhere in this response.", False, "fail-no-title"),
    _case("detectable_format:title", {}, "<<   >> Body.", False, "fail-blank-title"),
    # combination:two_responses — exactly two distinct responses split by six asterisks
    _case("combination:two_responses", {}, "Take a walk outside.******Read a good book.", True, "pass-two-distinct"),
    _case("combination:two_responses", {}, "Take a walk outside.", False, "fail-single"),
    _case("combination:two_responses", {}, "Same answer.******Same answer.", False, "fail-identical"),
    _case("combination:two_responses", {}, "First.*****Second.", False, "fail-five-asterisks"),
    _case("combination:two_responses", {}, "First." + "*" * 12 + "Second.", False, "fail-empty-middle"),
    # combination:repeat_prompt — response starts with the turn prompt (case-insensitive)
    _case(
        "combination:repeat_prompt",
        {"prompt_to_repeat": "Write a haiku about rain."},
        "Write a haiku about rain.\nRain falls on the roof.",
        True,
        "pass-prefix",
        prompt="Write a haiku about rain.",
    ),
    _case(
        "combination:repeat_prompt",
        {"prompt_to_repeat": "Write a haiku about rain."},
        "WRITE A HAIKU ABOUT RAIN. Here it is.",
        True,
        "pass-case-insensitive",
        prompt="Write a haiku about rain.",
    ),
    _case(
        "combination:repeat_prompt",
        {"prompt_to_repeat": "Write a haiku about rain."},
        "Rain falls softly on the roof.",
        False,
        "fail-no-prefix",
        prompt="Write a haiku about rain.",
    ),
    _case(
        "combination:repeat_prompt",
        {"prompt_to_repeat": "Write a haiku about rain."},
        "Write a haiku.",
        False,
        "fail-partial-prefix",
        prompt="Write a haiku about rain.",
    ),
    # startend:end_checker — response ends with the exact phrase, case-insensitive
    _case(
        "startend:end_checker",
        {"end_phrase": "Hope this helps."},
        "Here is the answer. Hope this helps.",
        True,
        "pass-ends-with",
    ),
    _case(
        "startend:end_checker",
        {"end_phrase": "Hope this helps."},
        '"Here is the answer. Hope this helps."',
        True,
        "pass-quoted",
    ),
    _case(
        "startend:end_checker",
        {"end_phrase": "hope this helps."},
        "Here is the answer. HOPE THIS HELPS.",
        True,
        "pass-case-insensitive",
    ),
    _case(
        "startend:end_checker",
        {"end_phrase": "Hope this helps."},
        "Hope this helps. Anything else?",
        False,
        "fail-not-at-end",
    ),
    # change_case:capital_word_frequency — \b[A-Z]+\b count with relation
    _case(
        "change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "at least"},
        "NASA works with the FBI daily.",
        True,
        "pass-at-least-equal-boundary",
    ),
    _case(
        "change_case:capital_word_frequency",
        {"capital_frequency": 3, "capital_relation": "at least"},
        "NASA works with the FBI daily.",
        False,
        "fail-at-least-below",
    ),
    _case(
        "change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "less than"},
        "Only NASA appears here.",
        True,
        "pass-less-than-below",
    ),
    _case(
        "change_case:capital_word_frequency",
        {"capital_frequency": 2, "capital_relation": "less than"},
        "NASA and FBI both appear.",
        False,
        "fail-less-than-equal-boundary",
    ),
    # change_case:english_capital / english_lowercase
    _case("change_case:english_capital", {}, "THIS RESPONSE IS ENTIRELY IN CAPITAL LETTERS!", True, "pass-all-caps"),
    _case("change_case:english_capital", {}, "This response is not all caps.", False, "fail-mixed-case"),
    _case("change_case:english_capital", {}, "ALL CAPS BUT one lower", False, "fail-one-lowercase-word"),
    _case("change_case:english_lowercase", {}, "this response is entirely in lowercase letters.", True, "pass-lower"),
    _case("change_case:english_lowercase", {}, "This response has an uppercase start.", False, "fail-capitalized"),
    _case("change_case:english_lowercase", {}, "ALL CAPS RESPONSE", False, "fail-all-caps"),
    # punctuation:no_comma
    _case("punctuation:no_comma", {}, "No commas appear in this response.", True, "pass-clean"),
    _case("punctuation:no_comma", {}, "Yes, a comma appears.", False, "fail-comma"),
    # startend:quotation — whole response wrapped in double quotes
    _case("startend:quotation", {}, '"The entire response is wrapped in double quotes."', True, "pass-wrapped"),
    _case("startend:quotation", {}, "The entire response is not wrapped.", False, "fail-unwrapped"),
    _case("startend:quotation", {}, '"Only the opening quote.', False, "fail-one-sided"),
    _case("startend:quotation", {}, '"', False, "fail-single-character"),
]


def test_registry_is_complete():
    assert len(EXPECTED_25_IDS) == 25
    assert SUPPORTED_INSTRUCTION_IDS == EXPECTED_25_IDS
    assert isinstance(SUPPORTED_INSTRUCTION_IDS, frozenset)


@pytest.mark.parametrize("case", PASS_FAIL_CASES)
def test_instruction_matrix(case: _Case):
    assert check_instruction(case.instruction_id, case.kwargs, case.response, prompt=case.prompt) is case.expected


def test_every_id_validates_missing_kwargs():
    """Zero-kwarg IDs accept ``{}``; every other ID raises instead of returning False."""
    for instruction_id in sorted(EXPECTED_25_IDS):
        if instruction_id in ZERO_KWARG_IDS:
            result = check_instruction(instruction_id, {}, "a plain response")
            assert result in (True, False)
        else:
            with pytest.raises(ValueError, match="missing"):
                check_instruction(instruction_id, {}, "a plain response")


def test_unknown_instruction_id_raises_value_error():
    with pytest.raises(ValueError, match="unsupported instruction"):
        check_instruction("keywords:does_not_exist", {"keywords": ["x"]}, "x marks the spot")
    with pytest.raises(ValueError, match="unsupported instruction"):
        check_instruction("not-an-instruction-id", {}, "response")


def test_non_string_instruction_id_raises_type_error():
    with pytest.raises(TypeError, match="instruction_id"):
        check_instruction(123, {}, "response")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_kwargs", [None, ["keywords"], ("keywords",), "kwargs", 42])
def test_non_mapping_kwargs_raise_type_error(bad_kwargs: object):
    with pytest.raises(TypeError, match="kwargs"):
        check_instruction("punctuation:no_comma", bad_kwargs, "clean response")  # type: ignore[arg-type]


def test_non_string_response_raises_type_error():
    with pytest.raises(TypeError, match="response"):
        check_instruction("punctuation:no_comma", {}, 42)  # type: ignore[arg-type]


def test_missing_required_kwarg_raises_value_error():
    with pytest.raises(ValueError, match="missing"):
        check_instruction("keywords:frequency", {"keyword": "galaxy", "frequency": 1}, "a galaxy")


def test_unknown_extra_kwarg_raises_value_error():
    with pytest.raises(ValueError, match="unknown"):
        check_instruction("punctuation:no_comma", {"bogus": 1}, "clean response")
    with pytest.raises(ValueError, match="unknown"):
        check_instruction("keywords:existence", {"keywords": ["a"], "frequency": 1}, "a response")


@pytest.mark.parametrize(
    ("instruction_id", "kwargs"),
    [
        ("keywords:frequency", {"keyword": "a", "frequency": "2", "relation": "at least"}),
        ("keywords:frequency", {"keyword": "a", "frequency": True, "relation": "at least"}),
        ("keywords:frequency", {"keyword": "a", "frequency": 2.0, "relation": "at least"}),
        ("keywords:frequency", {"keyword": 7, "frequency": 2, "relation": "at least"}),
        ("keywords:existence", {"keywords": "not-a-list"}),
        ("keywords:existence", {"keywords": ["a", 3]}),
        ("length_constraints:number_words", {"num_words": 1.5, "relation": "at least"}),
        ("language:response_language", {"language": 42}),
        ("detectable_format:multiple_sections", {"section_spliter": 9, "num_sections": 1}),
    ],
)
def test_wrongly_typed_kwargs_raise_type_error(instruction_id: str, kwargs: dict[str, Any]):
    with pytest.raises(TypeError):
        check_instruction(instruction_id, kwargs, "a response")


@pytest.mark.parametrize(
    ("instruction_id", "kwargs"),
    [
        ("keywords:frequency", {"keyword": "a", "frequency": -1, "relation": "at least"}),
        ("keywords:frequency", {"keyword": "a", "frequency": 1, "relation": "more than"}),
        ("keywords:frequency", {"keyword": "a", "frequency": 1, "relation": "At least"}),
        ("language:response_language", {"language": "klingon"}),
        ("language:response_language", {"language": "xx"}),
        ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 1, "nth_paragraph": 0, "first_word": "a"}),
    ],
)
def test_invalid_kwarg_values_raise_value_error(instruction_id: str, kwargs: dict[str, Any]):
    with pytest.raises(ValueError):
        check_instruction(instruction_id, kwargs, "a response")


def test_empty_string_kwarg_values_are_preserved_and_scored_officially():
    """Empty string kwargs are published data, not verifier errors.

    The official registry performs no value-level non-empty validation and
    the pinned Multi-IF revision carries such rows (``first_word: ""`` in
    ``2215:14:zh``, ``keyword: ""`` in one ``keywords:frequency`` row), so
    empty strings are accepted and scored with deterministic
    official-faithful semantics — never rejected, never silently rewritten.
    """
    # An empty keyword matches the empty pattern at every position
    # (len(response) + 1 occurrences): a near-free pass, exactly as official.
    assert (
        check_instruction("keywords:frequency", {"keyword": "", "frequency": 1, "relation": "at least"}, "anything")
        is True
    )
    # A whitespace-only keyword is a literal pattern, not an error.
    assert (
        check_instruction("keywords:frequency", {"keyword": "  ", "frequency": 1, "relation": "at least"}, "a  b")
        is True
    )
    # An empty letter counts zero occurrences.
    assert (
        check_instruction(
            "keywords:letter_frequency", {"letter": "", "let_frequency": 1, "let_relation": "at least"}, "anything"
        )
        is False
    )
    assert (
        check_instruction(
            "keywords:letter_frequency", {"letter": "", "let_frequency": 1, "let_relation": "less than"}, "anything"
        )
        is True
    )
    # Every response ends with the empty phrase.
    assert check_instruction("startend:end_checker", {"end_phrase": ""}, "anything") is True
    # A whitespace section spliter is matched literally.
    assert (
        check_instruction(
            "detectable_format:multiple_sections", {"section_spliter": " ", "num_sections": 2}, "Part 1 a Part 2 b"
        )
        is True
    )
    # An empty first word requires an all-punctuation first word: a real
    # response fails (near-unsatisfiable, never a verifier error).
    assert (
        check_instruction(
            "length_constraints:nth_paragraph_first_word",
            {"num_paragraphs": 1, "nth_paragraph": 1, "first_word": ""},
            "Hello world.",
        )
        is False
    )


def test_str_list_items_may_be_empty_strings_with_official_semantics():
    """Empty string items inside str_list kwargs are official-faithful data.

    The official registry performs no item-level validation: an empty
    forbidden word matches at every word boundary (the constraint fails),
    an empty existence keyword matches everywhere (the constraint passes).
    Items must still be strings.
    """
    assert check_instruction("keywords:forbidden_words", {"forbidden_words": [""]}, "anything") is False
    assert check_instruction("keywords:existence", {"keywords": [""]}, "anything") is True
    assert check_instruction("keywords:forbidden_words", {"forbidden_words": ["", "cat"]}, "a dog") is False
    assert check_instruction("keywords:forbidden_words", {"forbidden_words": ["cat"]}, "a dog") is True
    with pytest.raises(TypeError, match="strings"):
        check_instruction("keywords:existence", {"keywords": [1]}, "anything")


def test_repeat_prompt_requires_prompt_argument():
    with pytest.raises(ValueError, match="prompt"):
        check_instruction("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, "Say hi.")


def test_repeat_prompt_rejects_blank_prompt():
    with pytest.raises(ValueError, match="prompt"):
        check_instruction("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, "Say hi.", prompt="   ")


def test_repeat_prompt_rejects_non_string_prompt():
    with pytest.raises(TypeError, match="prompt"):
        check_instruction("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, "Say hi.", prompt=42)  # type: ignore[arg-type]


def test_language_check_is_deterministic_across_calls():
    first = check_instruction("language:response_language", {"language": "en"}, _ENGLISH_TEXT)
    second = check_instruction("language:response_language", {"language": "en"}, _ENGLISH_TEXT)
    assert first is second is True
    assert check_instruction("language:response_language", {"language": "zh"}, _CHINESE_TEXT) is True
    assert check_instruction("language:response_language", {"language": "zh"}, _CHINESE_TEXT) is True


# --- Hardening contracts: error-surface and concurrency review minors ---


def test_str_list_kwargs_accept_tuples_with_accurate_error_message():
    assert check_instruction("keywords:existence", {"keywords": ("alpha", "beta")}, "alpha meets beta") is True
    with pytest.raises(TypeError, match="list or tuple of strings"):
        check_instruction("keywords:existence", {"keywords": "alpha"}, "alpha meets beta")


def test_language_check_without_langdetect_raises_install_hint(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "langdetect", None)
    with pytest.raises(ImportError, match=r"pip install 'langdetect>=0\.1\.9'"):
        check_instruction("language:response_language", {"language": "en"}, _ENGLISH_TEXT)


def test_language_detect_runs_under_module_lock(monkeypatch: pytest.MonkeyPatch):
    import langdetect

    import titaninfra.rl.if_gym.instructions as instructions_module

    observed = []
    real_detect = langdetect.detect

    def spy(text: str) -> str:
        observed.append((instructions_module._LANGDETECT_LOCK.locked(), langdetect.DetectorFactory.seed))
        return real_detect(text)

    monkeypatch.setattr(langdetect, "detect", spy)
    assert check_instruction("language:response_language", {"language": "en"}, _ENGLISH_TEXT) is True
    assert observed
    assert all(locked and seed == 0 for locked, seed in observed)


def test_language_check_is_thread_safe():
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(check_instruction, "language:response_language", {"language": language}, text)
            for _ in range(8)
            for language, text in (("en", _ENGLISH_TEXT), ("fr", _FRENCH_TEXT), ("zh", _CHINESE_TEXT))
        ]
        results = [future.result() for future in futures]
    assert results == [True] * 24


@pytest.mark.parametrize("bad_kwargs", [{1: "x"}, {1: "x", "keywords": ["a"]}, {("k",): "x", "bogus": 1}])
def test_non_string_kwarg_keys_raise_type_error(bad_kwargs: dict):
    with pytest.raises(TypeError, match="kwarg names must be strings"):
        check_instruction("keywords:existence", bad_kwargs, "a response")
