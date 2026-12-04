"""Two-turn SQuAD QA with deterministic local lexical retrieval.

The first assistant turn issues one strict JSON ``search`` call. The tool uses
only the small pinned sample corpus; no external search service or answer field
is consulted. The second turn returns the final answer text, without a boxed
wrapper, and the canonical QA outcome rubric scores that original completion.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from typing import Any

from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.rl import RLConfig
from titaninfra.rl.datasets.squad_search import SQuADSearchDataset
from titaninfra.rl.environments import LocalToolEnv, MessageEnv, ToolCallError
from titaninfra.rl.types import Sample

DATASET_PATH = "examples.rl.kimi_search_qa:search_qa_dataset"
FACTORY_PATH = "examples.rl.kimi_search_qa:make_environment"
REWARD_FN_PATH = "titaninfra.rl.rubrics.qa:qa_reward"
TOOL_NAME = "search"

SYSTEM_PROMPT = """You are a careful question-answering agent with one search tool.
Each task takes exactly two turns. First reply with one strict JSON object naming
the search tool and a focused query, then end your turn immediately. Never write
the Observation yourself and never answer in the first turn. After the user's
Observation, reply with only the exact answer text and end your turn. Do not use
a boxed wrapper and do not call the tool again."""

_FEWSHOT_QUESTION = "Which city contains the Eiffel Tower?"
_FEWSHOT_QUERY = "Eiffel Tower city"
_FEWSHOT_CONTEXT = "The Eiffel Tower is a landmark in Paris."
_FEWSHOT_ANSWER = "Paris"
_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
        "to", "was", "were", "what", "when", "where", "which", "who", "why",
    }
)


def _resolve_few_shot(few_shot: Mapping[str, Any] | None) -> tuple[str, str, str, str]:
    """Resolve the few-shot dialog fields, keeping the pinned legacy default.

    ``None`` reproduces the original Eiffel Tower dialog verbatim. An explicit
    mapping must carry a nonempty ``question``, a nonempty ``context`` and a
    nonempty ``references`` sequence whose first entry is the final answer;
    ``query`` defaults to the question. Anything else is a loud error — an
    explicit few-shot is never silently replaced.
    """
    if few_shot is None:
        return _FEWSHOT_QUESTION, _FEWSHOT_QUERY, _FEWSHOT_CONTEXT, _FEWSHOT_ANSWER
    if not isinstance(few_shot, Mapping):
        raise ValueError(
            f"few_shot must be a mapping or None, got {type(few_shot).__name__}"
        )
    question = few_shot.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("few_shot must provide a nonempty 'question' string")
    query = few_shot.get("query")
    if query is None:
        query = question
    elif not isinstance(query, str) or not query.strip():
        raise ValueError("few_shot 'query' must be a nonempty string when provided")
    context = few_shot.get("context")
    if not isinstance(context, str) or not context.strip():
        raise ValueError("few_shot must provide a nonempty 'context' string")
    references = few_shot.get("references")
    if not isinstance(references, (list, tuple)) or not references:
        raise ValueError("few_shot must provide a nonempty 'references' sequence")
    answer = references[0]
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("few_shot 'references' first entry must be a nonempty answer string")
    return question, query, context, answer


def search_qa_messages(
    question: str, *, few_shot: Mapping[str, Any] | None = None
) -> tuple[Mapping[str, Any], ...]:
    """Render the shared search instructions and one terminated few-shot dialog.

    ``few_shot=None`` keeps the pinned Eiffel Tower few-shot and the legacy
    dataset/recipe rendering byte-identical; an explicit mapping renders the
    same dialog shape around the supplied example.
    """
    example_question, example_query, example_context, example_answer = _resolve_few_shot(
        few_shot
    )
    return (
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example_question},
        {
            "role": "assistant",
            "content": json.dumps(
                {"name": "search", "arguments": {"query": example_query}},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
        {"role": "user", "content": f"Observation: {example_context}"},
        {"role": "assistant", "content": example_answer},
        {"role": "user", "content": question},
    )


def search_qa_dataset() -> Iterator[Sample]:
    """Download two bounded, answerable SQuAD train samples and render prompts."""
    samples = SQuADSearchDataset.Config(split="train", max_samples=2).build()
    for sample in samples:
        yield Sample(
            sample_id=sample.sample_id,
            messages=search_qa_messages(sample.messages[0]["content"]),
            metadata=sample.metadata,
        )


def _terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in _STOP_WORDS
    }


def make_search_tool(samples: Iterator[Sample] | list[Sample] | tuple[Sample, ...]):
    """Build a deterministic lexical search function over question/context pairs."""
    corpus = tuple(
        (
            sample.sample_id,
            sample.messages[0]["content"],
            str(sample.metadata["context"]),
        )
        for sample in samples
    )

    def search(arguments: Mapping[str, Any]) -> str:
        if not isinstance(arguments, Mapping):
            raise ToolCallError("search arguments must be a mapping")
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip() or len(query.strip()) > 512:
            raise ToolCallError("search requires a nonempty query of at most 512 characters")
        query_terms = _terms(query)
        if not query_terms:
            raise ToolCallError("search query must contain meaningful alphanumeric terms")
        best_score = 0
        best_context: str | None = None
        for _sample_id, question, context in corpus:
            score = len(query_terms & _terms(f"{question}\n{context}"))
            if score > best_score:
                best_score = score
                best_context = context
        return best_context if best_context is not None else "No matching documents."

    return search


def make_environment() -> MessageEnv:
    """Create a fresh two-turn search environment over the pinned sample corpus."""
    samples = tuple(search_qa_dataset())
    return LocalToolEnv(TOOL_NAME, make_search_tool(samples))


def make_kimi_search_qa_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
) -> RLConfig:
    """Reuse the two-turn GRPO topology with SQuAD search and QA outcome reward."""
    base = make_kimi_tool_math_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
    )
    environment = base.environment.model_copy(
        update={"dataset": DATASET_PATH, "factory": FACTORY_PATH}
    )
    rubric = base.rubric.model_copy(update={"fn": REWARD_FN_PATH})
    data = base.model_dump(mode="python")
    data["environment"] = environment.model_dump(mode="python")
    data["rubric"] = rubric.model_dump(mode="python")
    return RLConfig(**data)


__all__ = [
    "make_environment",
    "make_kimi_search_qa_config",
    "make_search_tool",
    "search_qa_dataset",
    "search_qa_messages",
]
