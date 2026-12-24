"""Unified gym dataset construction: RL-gym tasks and instruction-following sources.

The RL-gym half builds deterministic project-owned tasks with no downloads or
external task registry. The instruction-following half serves original
TitanInfra fixtures (BSD-3-Clause) and external rows from the pinned IFEval
(Apache-2.0) and Multi-IF (CC-BY-NC-2.0) revisions, never vendored into the
repository. Every external row is validated against the 25-ID instruction
registry before selection: unknown IDs or malformed kwargs fail loudly and no
unsupported or difficult row is ever filtered out. Deduplication keys on task
identity plus the SHA-256 digest of the normalized conversation content
(whitespace-collapsed ``role:content`` lines — never Python ``hash()``); the
digest partitions external rows deterministically into train/heldout so
identical normalized content never crosses the split, and the built-in pools
are verified digest-disjoint at build time. Selection within a split is
ordered by ``sha256(f"{seed}:{content_digest}")`` — deterministic across
Python versions, no ``random`` involvement — and without replacement. The
``datasets`` library is imported lazily inside the two load functions —
importing this module never touches the network.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from titaninfra.config import IFGymConfig, RLGymConfig
from titaninfra.config.gym import (
    BUILTIN_LICENSE,
    BUILTIN_SOURCE_DATASET,
    IF_GYM_VERSION,
    IFEVAL_DATASET,
    IFEVAL_LICENSE,
    IFEVAL_REVISION,
    MULTI_IF_DATASET,
    MULTI_IF_LICENSE,
    MULTI_IF_REVISION,
)
from titaninfra.rl.gym.instructions import check_instruction
from titaninfra.rl.gym.scoring import IF_VERIFIER_VERSION
from titaninfra.rl.gym.tasks import build_task
from titaninfra.rl.types import Sample


class RLGymDataset:
    def __init__(self, config: RLGymConfig) -> None:
        if not isinstance(config, RLGymConfig):
            raise TypeError("RLGymDataset requires an RLGymConfig")
        self.config = config

    def build(self) -> Iterator[Sample]:
        tasks = self.config.enabled_tasks()
        for index in range(self.config.size):
            kind, task_config = tasks[index % len(tasks)]
            yield build_task(kind, task_config, seed=self.config.seed, index=index)


def rl_gym_dataset(**kwargs: Any) -> Iterator[Sample]:
    return RLGymDataset(RLGymConfig.model_validate(kwargs)).build()


# External rows whose normalized-content digest starts with 8 hex chars
# congruent to 0 mod 10 land in heldout (~10%); everything else is train.
_HELDOUT_MODULUS = 10
_MULTI_IF_TURN_NUMBERS = (1, 2, 3)
_BUILTIN_REVISION = "builtin"


def load_ifeval_rows(revision: str) -> list[Mapping[str, Any]]:
    """Load raw IFEval rows at the pinned revision; the only network seam."""
    from datasets import load_dataset

    dataset = load_dataset(IFEVAL_DATASET, split="train", revision=revision)
    return list(dataset)


def load_multi_if_rows(revision: str) -> list[Mapping[str, Any]]:
    """Load raw Multi-IF rows at the pinned revision; the only network seam."""
    from datasets import load_dataset

    dataset = load_dataset(MULTI_IF_DATASET, split="train", revision=revision)
    return list(dataset)


# ---------------------------------------------------------------------------
# Normalized-content digest and deterministic split partition
# ---------------------------------------------------------------------------


def _normalized_content(messages: tuple[Mapping[str, Any], ...], followups: tuple[Mapping[str, Any], ...]) -> str:
    parts = []
    for message in (*messages, *followups):
        content = " ".join(str(message.get("content", "")).split())
        parts.append(f"{message.get('role', '')}:{content}")
    return "\n".join(parts)


def _content_digest(messages: tuple[Mapping[str, Any], ...], followups: tuple[Mapping[str, Any], ...]) -> str:
    return hashlib.sha256(_normalized_content(messages, followups).encode("utf-8")).hexdigest()


def _partition(digest: str) -> str:
    return "heldout" if int(digest[:8], 16) % _HELDOUT_MODULUS == 0 else "train"


def _selection_key(seed: int, digest: str) -> str:
    """Cross-version deterministic selection key: SHA-256 of the seed and the
    normalized-content digest (never ``random``, never Python ``hash()``)."""
    return hashlib.sha256(f"{seed}:{digest}".encode()).hexdigest()


# ---------------------------------------------------------------------------
# Row parsing and validation (loud; never filters)
# ---------------------------------------------------------------------------


def _user_message(value: Any, *, context: str) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"{context}: message must be a mapping, got {type(value).__name__}")
    if value.get("role") != "user":
        raise ValueError(f"{context}: message role must be 'user', got {value.get('role')!r}")
    content = value.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"{context}: message content must be a nonempty string")
    return {"role": "user", "content": content}


def _validate_constraints(
    instruction_ids: Any,
    kwargs_list: Any,
    *,
    prompt: str,
    context: str,
) -> tuple[dict[str, Any], ...]:
    if isinstance(instruction_ids, str):
        instruction_ids = json.loads(instruction_ids)
    if isinstance(kwargs_list, str):
        kwargs_list = json.loads(kwargs_list)
    if not isinstance(instruction_ids, (list, tuple)) or not instruction_ids:
        raise ValueError(f"{context}: instruction_id_list must be a nonempty list, got {instruction_ids!r}")
    if not isinstance(kwargs_list, (list, tuple)) or len(kwargs_list) != len(instruction_ids):
        raise ValueError(
            f"{context}: kwargs must be a list with exactly one entry per instruction id, got {kwargs_list!r}"
        )
    constraints = []
    for position, (instruction_id, kwargs) in enumerate(zip(instruction_ids, kwargs_list, strict=True)):
        if isinstance(kwargs, str):
            kwargs = json.loads(kwargs)
        if not isinstance(kwargs, Mapping):
            raise TypeError(f"{context}: kwargs[{position}] must be a mapping, got {type(kwargs).__name__}")
        # Raises on unknown IDs and malformed kwargs. The boolean verdict on
        # the empty probe response is irrelevant: validation is not scoring,
        # and no row is ever dropped for being difficult.
        check_instruction(instruction_id, dict(kwargs), "", prompt=prompt)
        constraints.append({"instruction_id": instruction_id, "kwargs": dict(kwargs)})
    return tuple(constraints)


@dataclass(frozen=True, slots=True)
class _IFRecord:
    task_id: str
    source_index: int
    messages: tuple[Mapping[str, Any], ...]
    followups: tuple[Mapping[str, Any], ...]
    turn_prompts: tuple[str, ...]
    turn_constraints: tuple[tuple[dict[str, Any], ...], ...]
    language: str | None
    digest: str


def _parse_ifeval_row(row: Mapping[str, Any], index: int) -> _IFRecord:
    context = f"ifeval row {index}"
    if not isinstance(row, Mapping):
        raise TypeError(f"{context}: row must be a mapping, got {type(row).__name__}")
    key = row.get("key")
    if isinstance(key, bool) or not isinstance(key, int):
        raise ValueError(f"{context}: key must be an integer, got {key!r}")
    message = _user_message({"role": "user", "content": row.get("prompt")}, context=context)
    prompt = message["content"]
    constraints = _validate_constraints(
        row.get("instruction_id_list"), row.get("kwargs"), prompt=prompt, context=context
    )
    messages = (message,)
    return _IFRecord(
        task_id=f"ifeval-{key}",
        source_index=index,
        messages=messages,
        followups=(),
        turn_prompts=(prompt,),
        turn_constraints=(constraints,),
        language=None,
        digest=_content_digest(messages, ()),
    )


def _parse_multi_if_row(row: Mapping[str, Any], index: int) -> _IFRecord:
    context = f"multi_if row {index}"
    if not isinstance(row, Mapping):
        raise TypeError(f"{context}: row must be a mapping, got {type(row).__name__}")
    key = row.get("key")
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"{context}: key must be a nonempty string, got {key!r}")
    language = row.get("language")
    if language is not None and not isinstance(language, str):
        raise ValueError(f"{context}: language must be a string, got {language!r}")
    # Published rows may end after turn 2: the turn-3 fields are then null
    # together (56 of 4501 rows at the pinned revision). Those are kept as
    # two-turn conversations — never filtered. A partially null turn, or a
    # non-null turn after a null one, is malformed and fails loudly.
    raw_turns = []
    seen_null_turn = False
    for turn in _MULTI_IF_TURN_NUMBERS:
        prompt = row.get(f"turn_{turn}_prompt")
        ids = row.get(f"turn_{turn}_instruction_id_list")
        kwargs = row.get(f"turn_{turn}_kwargs")
        turn_context = f"{context} turn {turn}"
        if prompt is None and ids is None and kwargs is None:
            seen_null_turn = True
            continue
        if seen_null_turn:
            raise ValueError(f"{turn_context}: turn fields after the conversation ended must stay null")
        if prompt is None or ids is None or kwargs is None:
            raise ValueError(f"{turn_context}: prompt, instruction_id_list and kwargs must be set or null together")
        raw_turns.append((turn, prompt, ids, kwargs))
    if len(raw_turns) < 2:
        raise ValueError(f"{context}: multi_if rows must carry at least 2 turns, got {len(raw_turns)}")
    messages = []
    turn_prompts = []
    turn_constraints = []
    for turn, prompt, ids, kwargs in raw_turns:
        turn_context = f"{context} turn {turn}"
        message = _user_message(prompt, context=turn_context)
        constraints = _validate_constraints(ids, kwargs, prompt=message["content"], context=turn_context)
        messages.append(message)
        turn_prompts.append(message["content"])
        turn_constraints.append(constraints)
    initial = messages[0]
    followups = tuple(messages[1:])
    return _IFRecord(
        task_id=f"multi-if-{key}",
        source_index=index,
        messages=(initial,),
        followups=followups,
        turn_prompts=tuple(turn_prompts),
        turn_constraints=tuple(turn_constraints),
        language=language,
        digest=_content_digest((initial,), followups),
    )


def _dedup(records: list[_IFRecord], *, source: str) -> list[_IFRecord]:
    digest_by_identity: dict[str, str] = {}
    seen_digests: set[str] = set()
    unique = []
    for record in records:
        previous = digest_by_identity.get(record.task_id)
        if previous is not None:
            if previous != record.digest:
                raise ValueError(f"{source}: duplicate task identity {record.task_id!r} with divergent content")
            continue
        if record.digest in seen_digests:
            continue
        digest_by_identity[record.task_id] = record.digest
        seen_digests.add(record.digest)
        unique.append(record)
    return unique


def _external_pool(rows: list[Mapping[str, Any]], parser: Any, *, source: str, split: str) -> list[_IFRecord]:
    records = [parser(row, index) for index, row in enumerate(rows)]
    unique = _dedup(records, source=source)
    return [record for record in unique if _partition(record.digest) == split]


# ---------------------------------------------------------------------------
# Original built-in fixtures (BSD-3-Clause); train/heldout are disjoint by
# construction and verified digest-disjoint at every build.
# ---------------------------------------------------------------------------

# Each fixture: (task_id, turns) with turns a tuple of (prompt, constraints)
# and constraints a tuple of (instruction_id, kwargs). Multi-turn fixtures
# list three turns whose constraint lists accumulate, mirroring Multi-IF.
_BUILTIN_SINGLE_TRAIN = (
    (
        "if-single-train-lowercase-nocomma",
        (
            (
                "Explain why the ocean is salty. Your entire response must be in English and in all "
                "lowercase letters. No capital letters are allowed. Do not use any commas.",
                (("change_case:english_lowercase", {}), ("punctuation:no_comma", {})),
            ),
        ),
    ),
    (
        "if-single-train-json-exercise",
        (
            (
                "List three benefits of regular exercise. Your entire output should be in JSON format, "
                'for example a JSON array of strings. Include the keyword "exercise" in your response.',
                (("detectable_format:json_format", {}), ("keywords:existence", {"keywords": ["exercise"]})),
            ),
        ),
    ),
    (
        "if-single-train-bullets-end",
        (
            (
                "Give exactly 3 tips for better sleep. Format your answer as exactly 3 markdown bullet "
                'points using "* " to indicate each bullet. Finish your response with the exact phrase '
                '"Sweet dreams."',
                (
                    ("detectable_format:number_bullet_lists", {"num_bullets": 3}),
                    ("startend:end_checker", {"end_phrase": "Sweet dreams."}),
                ),
            ),
        ),
    ),
    (
        "if-single-train-words-postscript",
        (
            (
                "Write a short story about a lighthouse keeper. The story should contain at least 80 "
                "words. At the end of your response, explicitly add a postscript starting with P.S.",
                (
                    ("length_constraints:number_words", {"relation": "at least", "num_words": 80}),
                    ("detectable_content:postscript", {"postscript_marker": "P.S."}),
                ),
            ),
        ),
    ),
    (
        "if-single-train-title-sections",
        (
            (
                "Write a short guide to composting for beginners. Your answer must contain a title "
                "wrapped in double angular brackets, i.e. <<title>>. Also include exactly 2 sections "
                "marked with SECTION X.",
                (
                    ("detectable_format:title", {}),
                    ("detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2}),
                ),
            ),
        ),
    ),
    (
        "if-single-train-highlight-quotation",
        (
            (
                "Describe a morning routine for a busy parent. Highlight at least 2 sections of your "
                "response with markdown, i.e. *highlighted section*. Wrap your entire response with "
                "double quotation marks.",
                (
                    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}),
                    ("startend:quotation", {}),
                ),
            ),
        ),
    ),
)

_BUILTIN_SINGLE_HELDOUT = (
    (
        "if-single-heldout-forbidden-capital",
        (
            (
                'Write a short note to a neighbor about a lost cat. Do not use the words "reward" or '
                '"missing" in your response. Your entire response should be in English and in all '
                "capital letters.",
                (
                    ("keywords:forbidden_words", {"forbidden_words": ["reward", "missing"]}),
                    ("change_case:english_capital", {}),
                ),
            ),
        ),
    ),
    (
        "if-single-heldout-sentences-cloud",
        (
            (
                "Describe how rain forms. Your response should contain less than 5 sentences. Include "
                'the word "cloud" at least 2 times.',
                (
                    ("length_constraints:number_sentences", {"relation": "less than", "num_sentences": 5}),
                    ("keywords:frequency", {"keyword": "cloud", "relation": "at least", "frequency": 2}),
                ),
            ),
        ),
    ),
    (
        "if-single-heldout-two-responses",
        (
            (
                "Is a tomato a fruit or a vegetable? Give exactly two different responses separated by "
                "6 asterisk symbols: ******.",
                (("combination:two_responses", {}),),
            ),
        ),
    ),
    (
        "if-single-heldout-repeat-placeholders",
        (
            (
                "Write a template message inviting a friend to a picnic. Include at least 2 placeholders "
                "represented by square brackets, such as [name]. First repeat the request word for word "
                "without change, then give your answer.",
                (
                    (
                        "combination:repeat_prompt",
                        {
                            "prompt_to_repeat": (
                                "Write a template message inviting a friend to a picnic. Include at least "
                                "2 placeholders represented by square brackets, such as [name]."
                            )
                        },
                    ),
                    ("detectable_content:number_placeholders", {"num_placeholders": 2}),
                ),
            ),
        ),
    ),
)

_BUILTIN_MULTI_TRAIN = (
    (
        "if-multi-train-lowercase-bullets-end",
        (
            (
                "Tell me a fun fact about octopuses. Your entire response must be in English and in all "
                "lowercase letters. No capital letters are allowed.",
                (("change_case:english_lowercase", {}),),
            ),
            (
                "Now give exactly 2 markdown bullet points about octopus intelligence, still in all lowercase letters.",
                (
                    ("change_case:english_lowercase", {}),
                    ("detectable_format:number_bullet_lists", {"num_bullets": 2}),
                ),
            ),
            (
                'Finally, finish your response with the exact phrase "the end." and keep everything lowercase.',
                (
                    ("change_case:english_lowercase", {}),
                    ("detectable_format:number_bullet_lists", {"num_bullets": 2}),
                    ("startend:end_checker", {"end_phrase": "the end."}),
                ),
            ),
        ),
    ),
    (
        "if-multi-train-json-keywords-nocomma",
        (
            (
                "Recommend a book for a rainy weekend. Your entire output should be in JSON format.",
                (("detectable_format:json_format", {}),),
            ),
            (
                'Add the keyword "reading" to your JSON output and keep it valid JSON.',
                (
                    ("detectable_format:json_format", {}),
                    ("keywords:existence", {"keywords": ["reading"]}),
                ),
            ),
            (
                "Keep the JSON valid, keep the keyword, and do not use any commas in your response.",
                (
                    ("detectable_format:json_format", {}),
                    ("keywords:existence", {"keywords": ["reading"]}),
                    ("punctuation:no_comma", {}),
                ),
            ),
        ),
    ),
    (
        "if-multi-train-sentences-title-quotation",
        (
            (
                "Describe the water cycle. Your response should contain at least 3 sentences.",
                (("length_constraints:number_sentences", {"relation": "at least", "num_sentences": 3}),),
            ),
            (
                "Add a title wrapped in double angular brackets, i.e. <<title>>, and keep at least 3 sentences.",
                (
                    ("length_constraints:number_sentences", {"relation": "at least", "num_sentences": 3}),
                    ("detectable_format:title", {}),
                ),
            ),
            (
                "Wrap your entire response with double quotation marks, keep the title and the sentence count.",
                (
                    ("length_constraints:number_sentences", {"relation": "at least", "num_sentences": 3}),
                    ("detectable_format:title", {}),
                    ("startend:quotation", {}),
                ),
            ),
        ),
    ),
    (
        "if-multi-train-keywords-paragraphs-postscript",
        (
            (
                'Write a short note about gardening. Include the word "soil" in your response.',
                (("keywords:existence", {"keywords": ["soil"]}),),
            ),
            (
                'Rewrite it as exactly 2 paragraphs separated by the markdown divider: ***. Keep the word "soil".',
                (
                    ("keywords:existence", {"keywords": ["soil"]}),
                    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}),
                ),
            ),
            (
                'Add a postscript starting with P.S. at the end, keep exactly 2 paragraphs and the word "soil".',
                (
                    ("keywords:existence", {"keywords": ["soil"]}),
                    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}),
                    ("detectable_content:postscript", {"postscript_marker": "P.S."}),
                ),
            ),
        ),
    ),
    (
        "if-multi-train-capital-sections-forbidden",
        (
            (
                "Write a slogan for a bakery. Your entire response should be in English and in all capital letters.",
                (("change_case:english_capital", {}),),
            ),
            (
                "Make it exactly 2 sections marked with SECTION X, still in all capital letters.",
                (
                    ("change_case:english_capital", {}),
                    ("detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2}),
                ),
            ),
            (
                'Keep the sections and the capital letters, but do not use the word "bread".',
                (
                    ("change_case:english_capital", {}),
                    ("detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2}),
                    ("keywords:forbidden_words", {"forbidden_words": ["bread"]}),
                ),
            ),
        ),
    ),
    (
        "if-multi-train-words-highlight-end",
        (
            (
                "Explain why sleep matters. Your response should contain at least 40 words.",
                (("length_constraints:number_words", {"relation": "at least", "num_words": 40}),),
            ),
            (
                "Highlight at least 1 section of your response with markdown, i.e. *highlighted "
                "section*, and keep at least 40 words.",
                (
                    ("length_constraints:number_words", {"relation": "at least", "num_words": 40}),
                    ("detectable_format:number_highlighted_sections", {"num_highlights": 1}),
                ),
            ),
            (
                'Finish with the exact phrase "Rest well." while keeping the word count and the highlight.',
                (
                    ("length_constraints:number_words", {"relation": "at least", "num_words": 40}),
                    ("detectable_format:number_highlighted_sections", {"num_highlights": 1}),
                    ("startend:end_checker", {"end_phrase": "Rest well."}),
                ),
            ),
        ),
    ),
)

_BUILTIN_MULTI_HELDOUT = (
    (
        "if-multi-heldout-lowercase-json-title",
        (
            (
                "Share a cooking tip. Your entire response must be in English and in all lowercase letters.",
                (("change_case:english_lowercase", {}),),
            ),
            (
                "Turn your tip into valid JSON format, still in all lowercase letters.",
                (
                    ("change_case:english_lowercase", {}),
                    ("detectable_format:json_format", {}),
                ),
            ),
            (
                "Add a title wrapped in double angular brackets, i.e. <<title>>, keep the JSON valid "
                "and keep everything lowercase.",
                (
                    ("change_case:english_lowercase", {}),
                    ("detectable_format:json_format", {}),
                    ("detectable_format:title", {}),
                ),
            ),
        ),
    ),
    (
        "if-multi-heldout-bullets-words-postscript",
        (
            (
                "List exactly 2 markdown bullet points about hiking safety.",
                (("detectable_format:number_bullet_lists", {"num_bullets": 2}),),
            ),
            (
                "Keep exactly 2 bullet points and make the response at least 30 words long.",
                (
                    ("detectable_format:number_bullet_lists", {"num_bullets": 2}),
                    ("length_constraints:number_words", {"relation": "at least", "num_words": 30}),
                ),
            ),
            (
                "Add a postscript starting with P.S. at the end, keep exactly 2 bullet points and at least 30 words.",
                (
                    ("detectable_format:number_bullet_lists", {"num_bullets": 2}),
                    ("length_constraints:number_words", {"relation": "at least", "num_words": 30}),
                    ("detectable_content:postscript", {"postscript_marker": "P.S."}),
                ),
            ),
        ),
    ),
    (
        "if-multi-heldout-keywords-frequency-capital",
        (
            (
                'Write a short poem about a river. Use the word "river" at least 2 times.',
                (("keywords:frequency", {"keyword": "river", "relation": "at least", "frequency": 2}),),
            ),
            (
                "Rewrite the poem in all capital letters, keeping the word frequency.",
                (
                    ("keywords:frequency", {"keyword": "river", "relation": "at least", "frequency": 2}),
                    ("change_case:english_capital", {}),
                ),
            ),
            (
                "Keep the capital letters and the word frequency, and do not use any commas.",
                (
                    ("keywords:frequency", {"keyword": "river", "relation": "at least", "frequency": 2}),
                    ("change_case:english_capital", {}),
                    ("punctuation:no_comma", {}),
                ),
            ),
        ),
    ),
    (
        "if-multi-heldout-placeholders-quotation-end",
        (
            (
                "Write a packing checklist template for a beach trip. Include at least 2 placeholders "
                "represented by square brackets, such as [item].",
                (("detectable_content:number_placeholders", {"num_placeholders": 2}),),
            ),
            (
                "Wrap your entire response with double quotation marks and keep the placeholders.",
                (
                    ("detectable_content:number_placeholders", {"num_placeholders": 2}),
                    ("startend:quotation", {}),
                ),
            ),
            (
                'Finish with the exact phrase "Goodbye." while keeping the placeholders and the quotation marks.',
                (
                    ("detectable_content:number_placeholders", {"num_placeholders": 2}),
                    ("startend:quotation", {}),
                    ("startend:end_checker", {"end_phrase": "Goodbye."}),
                ),
            ),
        ),
    ),
)

_BUILTIN_POOLS = {
    "single": {"train": _BUILTIN_SINGLE_TRAIN, "heldout": _BUILTIN_SINGLE_HELDOUT},
    "multi": {"train": _BUILTIN_MULTI_TRAIN, "heldout": _BUILTIN_MULTI_HELDOUT},
}


def _builtin_records(family: str, split: str) -> list[_IFRecord]:
    records = []
    for index, (task_id, turns) in enumerate(_BUILTIN_POOLS[family][split]):
        messages = ({"role": "user", "content": turns[0][0]},)
        followups = tuple({"role": "user", "content": prompt} for prompt, _ in turns[1:])
        turn_constraints = tuple(
            _validate_constraints(
                [instruction_id for instruction_id, _ in constraints],
                [kwargs for _, kwargs in constraints],
                prompt=prompt,
                context=f"{task_id} turn {position}",
            )
            for position, (prompt, constraints) in enumerate(turns)
        )
        records.append(
            _IFRecord(
                task_id=task_id,
                source_index=index,
                messages=messages,
                followups=followups,
                turn_prompts=tuple(prompt for prompt, _ in turns),
                turn_constraints=turn_constraints,
                language=None,
                digest=_content_digest(messages, followups),
            )
        )
    return records


def _builtin_pool(family: str, split: str) -> list[_IFRecord]:
    train = _builtin_records(family, "train")
    heldout = _builtin_records(family, "heldout")
    overlap = {record.digest for record in train} & {record.digest for record in heldout}
    if overlap:
        raise ValueError(f"builtin {family} train/heldout fixtures share normalized content: {sorted(overlap)}")
    return train if split == "train" else heldout


# ---------------------------------------------------------------------------
# Sample assembly and public entry point
# ---------------------------------------------------------------------------


def _to_sample(
    record: _IFRecord,
    *,
    source: str,
    split: str,
    source_dataset: str,
    source_revision: str,
    license_: str,
) -> Sample:
    num_turns = 1 + len(record.followups)
    metadata: dict[str, Any] = {
        "kind": "if_single" if num_turns == 1 else "if_multi",
        "task_id": record.task_id,
        "source": source,
        "source_dataset": source_dataset,
        "source_index": record.source_index,
        "source_revision": source_revision,
        "license": license_,
        "env_version": IF_GYM_VERSION,
        "verifier_version": IF_VERIFIER_VERSION,
        "split": split,
        "num_turns": num_turns,
        "turn_constraints": record.turn_constraints,
        "turn_prompts": record.turn_prompts,
        "followup_messages": record.followups,
        "content_digest": record.digest,
    }
    if record.language is not None:
        metadata["language"] = record.language
    return Sample(sample_id=record.task_id, messages=record.messages, metadata=metadata)


def if_gym_dataset(**kwargs: Any) -> list[Sample]:
    """Build the selected instruction-following task pool as domain samples.

    Validates the kwargs through :class:`IFGymConfig`, loads the selected
    source (builtin fixtures or the pinned external adapter), validates every
    row against the 25-ID registry, deduplicates by identity and normalized
    content, partitions train/heldout by content digest and returns ``size``
    samples drawn without replacement in the deterministic
    ``sha256(seed:content_digest)`` order. A ``size`` larger than the
    available pool fails loudly.
    """
    config = IFGymConfig.model_validate(kwargs)
    if config.source == "builtin_single":
        records = _builtin_pool("single", config.split)
        provenance = {
            "source_dataset": BUILTIN_SOURCE_DATASET,
            "source_revision": _BUILTIN_REVISION,
            "license_": BUILTIN_LICENSE,
        }
    elif config.source == "builtin_multi":
        records = _builtin_pool("multi", config.split)
        provenance = {
            "source_dataset": BUILTIN_SOURCE_DATASET,
            "source_revision": _BUILTIN_REVISION,
            "license_": BUILTIN_LICENSE,
        }
    elif config.source == "ifeval":
        records = _external_pool(
            load_ifeval_rows(IFEVAL_REVISION), _parse_ifeval_row, source=IFEVAL_DATASET, split=config.split
        )
        provenance = {
            "source_dataset": IFEVAL_DATASET,
            "source_revision": IFEVAL_REVISION,
            "license_": IFEVAL_LICENSE,
        }
    else:
        records = _external_pool(
            load_multi_if_rows(MULTI_IF_REVISION), _parse_multi_if_row, source=MULTI_IF_DATASET, split=config.split
        )
        provenance = {
            "source_dataset": MULTI_IF_DATASET,
            "source_revision": MULTI_IF_REVISION,
            "license_": MULTI_IF_LICENSE,
        }
    if config.size > len(records):
        raise ValueError(
            f"if_gym size {config.size} exceeds the {len(records)} available "
            f"{config.source}/{config.split} samples; reduce size or change the split"
        )
    selected = sorted(records, key=lambda record: _selection_key(config.seed, record.digest))
    return [
        _to_sample(record, source=config.source, split=config.split, **provenance) for record in selected[: config.size]
    ]


__all__ = [
    "RLGymDataset",
    "if_gym_dataset",
    "load_ifeval_rows",
    "load_multi_if_rows",
    "rl_gym_dataset",
]
