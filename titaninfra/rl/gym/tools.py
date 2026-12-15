"""Bounded arithmetic and deterministic local search for message environments."""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Iterator, Mapping
from typing import Any

from titaninfra.rl.environments.message import ToolCallError
from titaninfra.rl.types import Sample

__all__ = [
    "SEARCH_SYSTEM_PROMPT",
    "TOOL_MATH_SYSTEM_PROMPT",
    "calculator",
    "make_search_tool",
    "search_qa_messages",
    "tool_math_messages",
]

# Calculator safety limits: expression text, parsed node count and the
# magnitude bound applied to constants and every intermediate result.
_MAX_EXPRESSION_CHARS = 128
_MAX_AST_NODES = 64
_MAX_ABS_VALUE = 1e100
_BIN_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_UNARY_OPS = (ast.UAdd, ast.USub)


def calculator(arguments: Mapping[str, Any]) -> str:
    """Evaluate one whitelisted arithmetic expression from tool ``arguments``.

    ``arguments`` must be a mapping whose ``"expression"`` entry is a string
    of at most 128 characters parsing to at most 64 AST nodes; surrounding
    whitespace is tolerated. Only numeric constants, parentheses, unary
    ``+``/``-`` and binary ``+ - * /`` are admitted; there is no ``eval`` and
    no name resolution. Constants and every
    intermediate result must be finite with magnitude at most ``1e100``, and
    division by zero is rejected. Integer results are rendered as integers;
    finite non-integral floats render in round-trip ``repr`` form. Every
    violation raises :class:`ToolCallError`, which the environment surfaces as
    the model-negative ``ERROR_PARSE`` status.
    """
    if not isinstance(arguments, Mapping):
        raise ToolCallError(f"calculator arguments must be a mapping, got {type(arguments).__name__}")
    expression = arguments.get("expression")
    if not isinstance(expression, str):
        raise ToolCallError(f"calculator requires a string 'expression' argument, got {expression!r}")
    # Sampled tool arguments often carry surrounding whitespace; the parsed
    # content, not the padding, is what the limits apply to.
    expression = expression.strip()
    if len(expression) > _MAX_EXPRESSION_CHARS:
        raise ToolCallError(f"expression is too long ({len(expression)} characters > {_MAX_EXPRESSION_CHARS})")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ToolCallError(f"expression is not valid arithmetic: {exc}") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        raise ToolCallError(f"expression has too many operations (more than {_MAX_AST_NODES} AST nodes)")
    return _format_result(_eval_node(tree.body))


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant):
        # bool is an int subclass: True/False literals must not slip through.
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolCallError(f"only numeric constants are allowed, got {node.value!r}")
        return _check(node.value, "constant")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, _UNARY_OPS):
        operand = _eval_node(node.operand)
        value = -operand if isinstance(node.op, ast.USub) else +operand
        return _check(value, "intermediate result")
    if isinstance(node, ast.BinOp) and isinstance(node.op, _BIN_OPS):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        try:
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            else:
                value = left / right
        except ZeroDivisionError as exc:
            raise ToolCallError("division by zero") from exc
        return _check(value, "intermediate result")
    raise ToolCallError(
        f"unsupported expression element: {type(node).__name__} "
        "(only numbers, parentheses, unary +/- and binary + - * / are allowed)"
    )


def _check(value: int | float, what: str) -> int | float:
    if isinstance(value, float) and not math.isfinite(value):
        raise ToolCallError(f"{what} is not finite")
    if abs(value) > _MAX_ABS_VALUE:
        raise ToolCallError(f"{what} magnitude exceeds {_MAX_ABS_VALUE:g} ({value!r})")
    return value


def _format_result(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ToolCallError("result is not finite")
    if value.is_integer():
        return str(int(value))
    return repr(value)


_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
    }
)


def _terms(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token not in _STOP_WORDS}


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


TOOL_MATH_SYSTEM_PROMPT = """You are a careful arithmetic agent with access to one tool: the calculator.

Each calculator task takes exactly two turns. First reply with one strict
JSON object naming the tool call, then end your turn immediately; never
write the Observation yourself and never answer in the first turn. After
the user's Observation line, reply with the single final answer
\\boxed{<number>} and end your turn. The conversation below shows the exact
pattern."""
_TOOL_MATH_FEWSHOT_QUESTION = "What is 12 * 3 + 7?"
_TOOL_MATH_FEWSHOT_EXPRESSION = "12 * 3 + 7"


def tool_math_messages(question: str) -> tuple[Mapping[str, Any], ...]:
    """Render the shared calculator system/few-shot context for one question."""
    fewshot_answer = calculator({"expression": _TOOL_MATH_FEWSHOT_EXPRESSION})
    fewshot = (
        {"role": "user", "content": _TOOL_MATH_FEWSHOT_QUESTION},
        {
            "role": "assistant",
            "content": ('{"name": "calculator", "arguments": {"expression": "' + _TOOL_MATH_FEWSHOT_EXPRESSION + '"}}'),
        },
        {"role": "user", "content": f"Observation: {fewshot_answer}"},
        {"role": "assistant", "content": f"\\boxed{{{fewshot_answer}}}"},
    )
    return (
        {"role": "system", "content": TOOL_MATH_SYSTEM_PROMPT},
        *fewshot,
        {"role": "user", "content": question},
    )


SEARCH_SYSTEM_PROMPT = """You are a careful question-answering agent with one search tool.
Each task takes exactly two turns. First reply with one strict JSON object naming
the search tool and a focused query, then end your turn immediately. Never write
the Observation yourself and never answer in the first turn. After the user's
Observation, reply with only the exact answer text and end your turn. Do not use
a boxed wrapper and do not call the tool again."""
_SEARCH_FEWSHOT_QUESTION = "Which city contains the Eiffel Tower?"
_SEARCH_FEWSHOT_QUERY = "Eiffel Tower city"
_SEARCH_FEWSHOT_CONTEXT = "The Eiffel Tower is a landmark in Paris."
_SEARCH_FEWSHOT_ANSWER = "Paris"


def _resolve_few_shot(few_shot: Mapping[str, Any] | None) -> tuple[str, str, str, str]:
    """Resolve the few-shot dialog fields, keeping the pinned legacy default.

    ``None`` reproduces the original Eiffel Tower dialog verbatim. An explicit
    mapping must carry a nonempty ``question``, a nonempty ``context`` and a
    nonempty ``references`` sequence whose first entry is the final answer;
    ``query`` defaults to the question. Anything else is a loud error — an
    explicit few-shot is never silently replaced.
    """
    if few_shot is None:
        return _SEARCH_FEWSHOT_QUESTION, _SEARCH_FEWSHOT_QUERY, _SEARCH_FEWSHOT_CONTEXT, _SEARCH_FEWSHOT_ANSWER
    if not isinstance(few_shot, Mapping):
        raise ValueError(f"few_shot must be a mapping or None, got {type(few_shot).__name__}")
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


def search_qa_messages(question: str, *, few_shot: Mapping[str, Any] | None = None) -> tuple[Mapping[str, Any], ...]:
    """Render the shared search instructions and one terminated few-shot dialog.

    ``few_shot=None`` keeps the pinned Eiffel Tower few-shot and the legacy
    dataset/recipe rendering byte-identical; an explicit mapping renders the
    same dialog shape around the supplied example.
    """
    example_question, example_query, example_context, example_answer = _resolve_few_shot(few_shot)
    return (
        {"role": "system", "content": SEARCH_SYSTEM_PROMPT},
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
