"""Minimal two-turn calculator-math recipe over the message environment.

The first production recipe for the explicitly two-turn message environment
(plan Task 3): the upstream ``kimi_k2_7/Kimi-VL-A3B`` model block, the AdamW
numerics, the GRPO ``token_mean`` loss, the controlled sampling point, the
nccl weight transfer and the Monarch 2-trainer + 2-generator topology are
reused from :func:`examples.rl.kimi_math16.make_kimi_math16_config`; this
recipe only narrows the sibling dimension to eight, widens to two fixed unique
prompts per update (global batch 16, two updates, ``fixed_batch`` traversal)
and swaps the environment for the two-turn message protocol.

Each rollout runs exactly two assistant turns against
:class:`~titaninfra.rl.environments.message.LocalToolEnv`: the system prompt
demands a strict JSON calculator call first; after the ``Observation:`` user
message the model must answer with one final ``\\boxed{...}``. The reward is
the canonical math rubric scored on the final completion. The budget is a
512-token prompt, a 256-token response per turn and a 1024-token per-sibling
context, which fits the 2048-token training sequence and the 2048-token served
context. Evaluation and expert replay (R3) stay disabled; raw rollout records
and the served-weight ULP diagnostics are on.

The ``calculator`` tool itself is safe by construction: it never evaluates
Python source. Expressions are parsed with :mod:`ast` and evaluated against a
whitelist of numeric constants, parentheses, unary ``+``/``-`` and binary
``+ - * /``; anything else — names, attribute access, calls, strings,
booleans, powers, comparisons, every other node type — raises
:class:`~titaninfra.rl.environments.message.ToolCallError`, which the
environment converts into the model-negative ``ERROR_PARSE`` status.
Expressions are capped at 128 characters and 64 AST nodes, and every constant
and intermediate result must be finite with magnitude at most ``1e100``;
division by zero is a ``ToolCallError`` as well.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Iterator, Mapping
from typing import Any

from examples.rl.kimi_math16 import make_kimi_math16_config
from titaninfra.rl import (
    DiagnosticsConfig,
    FunctionRubricConfig,
    MessageEnvironmentConfig,
    RLConfig,
)
from titaninfra.rl.environments import LocalToolEnv, MessageEnv, ToolCallError
from titaninfra.rl.types import Sample

# Trusted import paths: this module's own environment factory and dataset, and
# the canonical math reward reused by every math recipe.
FACTORY_PATH = "examples.rl.kimi_tool_math:make_environment"
DATASET_PATH = "examples.rl.kimi_tool_math:tool_math_dataset"
REWARD_FN_PATH = "examples.rl.math_env:reward"

TOOL_NAME = "calculator"

# Batch invariants: eight siblings from each of two fixed unique prompts per
# update, two updates, global batch 16, fixed-batch traversal.
_GROUP_SIZE = 8
_NUM_PROMPTS_PER_STEP = 2
_TOOL_MATH_STEPS = 2

# Two-turn token budgets: a 512-token prompt, a 256-token response per turn
# and a 1024-token per-sibling context; both the training sequence and the
# served context stay at 2048 (1024 context + 256 next response fits both).
_MAX_PROMPT_TOKENS = 512
_MAX_RESPONSE_TOKENS = 256
_MAX_CONTEXT_TOKENS = 1024
_SERVER_CONTEXT = 2048
# Two generations share the per-rollout timeout; 60s mirrors the math16
# convergence recipe's single-turn budget doubled for the second turn.
_TIMEOUT_SECONDS = 60.0
# The strict two-turn protocol excludes a whole group of eight on one
# model-negative parse, so early policy versions can legitimately commit
# empty steps; the synchronous schedule cap matches the math16 convergence
# recipe's 32. The smoke default (8) aborted the first H20 acceptance run
# (rl_run_20261201_145643) before any optimizer update could land.
_MAX_CONSECUTIVE_EMPTY_STEPS = 32

# Calculator safety limits: expression text, parsed node count and the
# magnitude bound applied to constants and every intermediate result.
_MAX_EXPRESSION_CHARS = 128
_MAX_AST_NODES = 64
_MAX_ABS_VALUE = 1e100

SYSTEM_PROMPT = """You are a careful arithmetic agent with access to one tool: the calculator.

Each calculator task takes exactly two turns. First reply with one strict
JSON object naming the tool call, then end your turn immediately; never
write the Observation yourself and never answer in the first turn. After
the user's Observation line, reply with the single final answer
\\boxed{<number>} and end your turn. The conversation below shows the exact
pattern."""

# Fixed unique problems: (sample id, user question, reference expression,
# reference answer). The reference answers are what the safe calculator
# returns for the reference expressions and what the math rubric expects.
# Both are exact non-terminating decimal divisions: the controller admits a
# group only on reward variance, and with the strict two-turn prompt the born
# policy copies integer answers essentially perfectly (zero variance, no
# reachable second update — run rl_run_20261201_162530); copying a ~17-char
# decimal verbatim sustains the variance GRPO needs at the pinned
# temperature-1.0 sampling point.
_PROBLEMS = (
    (
        "tool-math-0001",
        "Compute (1000 - 24) / 7.",
        "(1000-24)/7",
        "139.42857142857142",
    ),
    (
        "tool-math-0002",
        "Compute (500 - 13) / 3.",
        "(500-13)/3",
        "162.33333333333334",
    ),
)

# In-context few-shot dialog prepended to every sample (real chat roles, so
# the model sees properly terminated assistant turns instead of echoing
# transcript labels from the system text — the v2 in-prompt "User:"/
# "Assistant:" example was literally echoed into first-turn completions on
# the H20 runs). The values are derived from the safe calculator below so
# the pattern is tool-consistent by construction.
_FEWSHOT_QUESTION = "What is 12 * 3 + 7?"
_FEWSHOT_EXPRESSION = "12 * 3 + 7"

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
        raise ToolCallError(
            f"calculator arguments must be a mapping, got {type(arguments).__name__}"
        )
    expression = arguments.get("expression")
    if not isinstance(expression, str):
        raise ToolCallError(
            f"calculator requires a string 'expression' argument, got {expression!r}"
        )
    # Sampled tool arguments often carry surrounding whitespace; the parsed
    # content, not the padding, is what the limits apply to.
    expression = expression.strip()
    if len(expression) > _MAX_EXPRESSION_CHARS:
        raise ToolCallError(
            f"expression is too long ({len(expression)} characters > {_MAX_EXPRESSION_CHARS})"
        )
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ToolCallError(f"expression is not valid arithmetic: {exc}") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        raise ToolCallError(
            f"expression has too many operations (more than {_MAX_AST_NODES} AST nodes)"
        )
    return _format_result(_eval_node(tree.body))


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant):
        # bool is an int subclass: True/False literals must not slip through.
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolCallError(
                f"only numeric constants are allowed, got {node.value!r}"
            )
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
        raise ToolCallError(
            f"{what} magnitude exceeds {_MAX_ABS_VALUE:g} ({value!r})"
        )
    return value


def _format_result(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ToolCallError("result is not finite")
    if value.is_integer():
        return str(int(value))
    return repr(value)


def make_environment() -> MessageEnv:
    """Fresh two-turn ``LocalToolEnv`` wired to the safe calculator.

    Resolved through ``environment.factory`` on the rollout worker once per
    sibling rollout.
    """
    return LocalToolEnv(TOOL_NAME, calculator)


def tool_math_messages(question: str) -> tuple[Mapping[str, Any], ...]:
    """Render the shared calculator system/few-shot context for one question."""
    fewshot_answer = calculator({"expression": _FEWSHOT_EXPRESSION})
    fewshot = (
        {"role": "user", "content": _FEWSHOT_QUESTION},
        {
            "role": "assistant",
            "content": (
                '{"name": "calculator", "arguments": {"expression": "'
                + _FEWSHOT_EXPRESSION
                + '"}}'
            ),
        },
        {"role": "user", "content": f"Observation: {fewshot_answer}"},
        {"role": "assistant", "content": f"\\boxed{{{fewshot_answer}}}"},
    )
    return (
        {"role": "system", "content": SYSTEM_PROMPT},
        *fewshot,
        {"role": "user", "content": question},
    )


def tool_math_dataset() -> Iterator[Sample]:
    """The two fixed unique tool-math problems, in a stable order.

    Every sample carries the two-turn system prompt, one tool-consistent
    few-shot exchange (JSON call, Observation, boxed answer), the user
    question and the reference answer (plus the reference expression) in its
    metadata; the fixed-batch traversal reuses exactly these two prompts for
    every update.
    """
    for sample_id, question, expression, expected in _PROBLEMS:
        yield Sample(
            sample_id=sample_id,
            messages=tool_math_messages(question),
            metadata={
                "expected": expected,
                "answer": expected,
                "expression": expression,
            },
        )


def make_kimi_tool_math_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
) -> RLConfig:
    """Build the minimal two-turn calculator-math recipe.

    Reuses :func:`examples.rl.kimi_math16.make_kimi_math16_config` for every
    model/train-numeric/rubric/sampling/stability field and the Monarch
    2-trainer + 2-generator topology, then swaps exactly what the two-turn
    tool-math run needs: eight siblings from each of two fixed unique prompts
    per update (global batch 16, two updates), the ``fixed_batch`` message
    environment over :func:`tool_math_dataset` with the 512/256/1024 two-turn
    budgets, the 2048-token served context, and diagnostics with raw rollout
    records and the served-weight ULP sample on. Evaluation and expert replay
    (R3) stay disabled; the controlled sampling point is untouched.

    Args:
        dump_folder: run artifact directory (the facade creates a fresh
            ``rl_run_*`` directory below it).
        ckpt_subdir: checkpoint subdirectory under ``dump_folder``.
        base_url: root URL of the native vLLM generate server.

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe, revalidated at
        the root so the message-environment context/R3 invariants hold.
    """
    base = make_kimi_math16_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
    )
    return RLConfig(
        model=base.model,
        train=base.train.model_copy(
            update={
                "global_batch_size": _GROUP_SIZE * _NUM_PROMPTS_PER_STEP,
                "steps": _TOOL_MATH_STEPS,
            }
        ),
        renderer=base.renderer,
        algorithm=base.algorithm.model_copy(
            update={
                "group_size": _GROUP_SIZE,
                "num_prompts_per_step": _NUM_PROMPTS_PER_STEP,
            }
        ),
        environment=MessageEnvironmentConfig(
            dataset=DATASET_PATH,
            dataset_mode="fixed_batch",
            factory=FACTORY_PATH,
            timeout_seconds=_TIMEOUT_SECONDS,
            max_context_tokens=_MAX_CONTEXT_TOKENS,
        ),
        rubric=FunctionRubricConfig(fn=REWARD_FN_PATH),
        rollout=base.rollout.model_copy(
            update={
                "max_prompt_tokens": _MAX_PROMPT_TOKENS,
                "max_response_tokens": _MAX_RESPONSE_TOKENS,
            }
        ),
        resources=base.resources,
        generator=base.generator.model_copy(
            update={
                "max_tokens": _MAX_RESPONSE_TOKENS,
                "max_model_len": _SERVER_CONTEXT,
            }
        ),
        weights=base.weights,
        schedule=base.schedule.model_copy(
            update={"max_consecutive_empty_steps": _MAX_CONSECUTIVE_EMPTY_STEPS}
        ),
        stability=base.stability,
        evaluation=None,
        diagnostics=DiagnosticsConfig(
            record_rollouts=True,
            weight_ulp_sample_size=1024,
        ),
    )
