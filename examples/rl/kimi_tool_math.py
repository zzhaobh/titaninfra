"""Minimal two-turn calculator-math recipe over the message environment.

The first production recipe for the explicitly two-turn message environment
(plan Task 3): the upstream ``kimi_k2_7/Kimi-VL-A3B`` model block, the AdamW
numerics, the GRPO ``token_mean`` loss, the controlled sampling point, the
nccl weight transfer and the Monarch 2-trainer + 2-generator topology are
reused from :func:`examples.rl.kimi_math16.make_kimi_math16_config`; this
recipe only narrows the sibling dimension to eight, widens to two fixed unique
prompts per update (global batch 16, two updates, ``fixed_batch`` traversal)
and swaps the environment for the two-turn message protocol. An optional
four-question panel uses word problems that require constructing the calculator
expression before calling the same tool.

Each rollout runs exactly two assistant turns against
:class:`~titaninfra.rl.environments.message.LocalToolEnv`: the system prompt
demands a strict JSON calculator call first; after the ``Observation:`` user
message the model must answer with one final ``\\boxed{...}``. With
``require_tool=True`` a successful call and a correct boxed answer are both
required. The original answer-only mode is available for replay. The budget is a
512-token prompt, a 256-token response per turn and a 1024-token per-sibling
context. The server allows 2048 tokens. Training inherits the math16 pack
width unless overridden with ``train_seq_len``. Expert replay (R3) defaults to enabled. Raw rollout records
and the served-weight ULP diagnostics are on.

This recipe re-exports :func:`titaninfra.rl.gym.tools.calculator`. Invalid
expressions produce the model-negative ``ERROR_PARSE`` status.

For longer production runs, override train.ckpt_interval=10 and train.keep_latest_k=2.
Preserve the recipe cadence for acceptance and matched comparisons.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Literal

from examples.rl.kimi_math16 import make_kimi_math16_config
from titaninfra.config import (
    CompositeRubricConfig,
    FunctionRubricConfig,
    GroupTermConfig,
    MessageEnvironmentConfig,
    RLConfig,
    RLDiagnosticsConfig,
)
from titaninfra.data.schema import HistoryPolicy
from titaninfra.rl.environments import LocalToolEnv, MessageEnv
from titaninfra.rl.gym.tools import TOOL_MATH_SYSTEM_PROMPT, calculator, tool_math_messages
from titaninfra.rl.rubrics.composed import is_scoreable
from titaninfra.rl.rubrics.math import boxed_math_reward
from titaninfra.rl.types import Rollout, RolloutStatus, RubricOutput, Sample

# Trusted import paths: this module's own environment factory and dataset, and
# the canonical math reward reused by every math recipe.
FACTORY_PATH = "examples.rl.kimi_tool_math:make_environment"
DATASET_PATH = "examples.rl.kimi_tool_math:tool_math_dataset"
REWARD_FN_PATH = "examples.rl.math_env:reward"

TOOL_NAME = "calculator"
TOOL_INSTRUCTIONS = (
    "First reply with a JSON tool call in this exact structure: "
    '{"name":"calculator","arguments":{"expression":"12*3+7"}}. '
    "Use the expression for the current question. End your turn. "
    r"After the Observation line, reply with just one \boxed{number}."
)

# Default number of fresh siblings drawn from each prompt on every pass.
_GROUP_SIZE = 8
_TOOL_MATH_STEPS = 2

# Two-turn token budgets: a 512-token prompt, a 256-token response per turn
# and a 1024-token per-sibling context. The 2048-token server cap and the
# inherited training sequence must each leave room for the next response.
_MAX_PROMPT_TOKENS = 512
_MAX_RESPONSE_TOKENS = 256
_MAX_CONTEXT_TOKENS = 1024
_SERVER_CONTEXT = 2048
# Two generations share the per-rollout timeout; 60s mirrors the math16
# convergence recipe's single-turn budget doubled for the second turn.
_TIMEOUT_SECONDS = 60.0
# Parse failures stay in the group as negatives. Uniform rewards can
# still lead to empty steps; the synchronous schedule cap matches the math16 convergence
# recipe's 32. The smoke default (8) aborted the first real acceptance
# run before any optimizer update could land.
_MAX_CONSECUTIVE_EMPTY_STEPS = 32

SYSTEM_PROMPT = TOOL_MATH_SYSTEM_PROMPT

# Fixed unique problems: (sample id, user question, reference expression,
# reference answer). The reference answers are what the safe calculator
# returns for the reference expressions and what the math rubric expects.
# Keep the original two decimal divisions for replay of the arithmetic smoke.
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


# These questions require translating quantities and constraints into one
# arithmetic expression. The reference expression stays out of the prompt.
_WORD_PROBLEMS = (
    (
        "tool-math-word-0001",
        "A theater sells 18 tickets at $6.75 and 12 at $9.25. It also "
        "collects $8.40 at the door, then refunds $13.90. It donates 15% of "
        "the remaining receipts. How many cents does it donate?",
        "(18*675+12*925+840-1390)*3/20",
        "3405",
    ),
    (
        "tool-math-word-0002",
        "Mix 16 liters of a solution containing 12 grams of salt per liter "
        "with 32 liters of a solution containing 30 grams per liter. After "
        "the mixture is uniform, remove 8 liters and replace them with pure "
        "water. What is the final concentration in grams per liter?",
        "(16*12+32*30)*(48-8)/(48*48)",
        "20",
    ),
    (
        "tool-math-word-0003",
        "A workshop has four expenses of $13.75, $11.25, $9.50 and $8.12 per "
        "unit on its first run. On the second run it pays $37.50 less per unit. "
        "It makes 2,880 units on the first run and 4,320 on the second. Add a "
        "one-time $3,125 setup fee and subtract a $9,725 rebate. What is the "
        "total cost in dollars?",
        "((1375+1125+950+812)*2880+(1375+1125+950+812-3750)*4320)/100+3125-9725",
        "138264",
    ),
    (
        "tool-math-word-0004",
        "A shop receives 27 bags from one supplier and 21 from another. It "
        "sets aside 8 defective bags, then sells all the others for 15% off "
        "the $48 list price. Two partners divide the receipts in a 7-to-1 "
        "ratio. What is the smaller share in dollars? Do not round.",
        "(27+21-8)*48*85/(100*(7+1))",
        "204",
    ),
)

ToolMathPanel = Literal["arithmetic", "word_problems"]
_PANELS = {"arithmetic": _PROBLEMS, "word_problems": _WORD_PROBLEMS}


def _panel_problems(panel: ToolMathPanel) -> tuple[tuple[str, str, str, str], ...]:
    try:
        return _PANELS[panel]
    except KeyError as exc:
        raise ValueError(f"unknown calculator panel {panel!r}. Choose from {tuple(_PANELS)}.") from exc


def make_environment() -> MessageEnv:
    """Fresh two-turn ``LocalToolEnv`` wired to the safe calculator.

    Resolved through ``environment.factory`` on the rollout worker once per
    sibling rollout.
    """
    return LocalToolEnv(TOOL_NAME, calculator)


def calculator_rewards(sample: Sample, rollouts: Sequence[Rollout]) -> tuple[RubricOutput | None, ...]:
    """Score the last query after LocalToolEnv has accepted its calculator call.

    A parse failure can itself end in the correct number. Keep it as a
    negative sibling. The service filters budget cuts before group scoring.
    """
    results: list[RubricOutput | None] = []
    for rollout in rollouts:
        if not is_scoreable(rollout):
            results.append(None)
            continue
        answer = rollout.turns[-1]
        # A rewritten conversation can also have two turns when the tool
        # call fails. Count from the latest user query, not the whole episode.
        complete = (
            rollout.status is RolloutStatus.COMPLETED
            and not rollout.has_length_finish
            and len(rollout.turns) == answer.query_start + 2
        )
        value = boxed_math_reward(sample, answer.completion).reward if complete else 0.0
        results.append(RubricOutput(value, {"tool_completed": complete}, success=bool(value)))
    return tuple(results)


def calculator_rubric() -> CompositeRubricConfig:
    """Use the group hook for trajectory access, with no second reward term."""
    return CompositeRubricConfig(
        group=GroupTermConfig(fn="examples.rl.kimi_tool_math:calculator_rewards", weight=1.0),
        normalize="weight_sum",
    )


def tool_math_dataset(
    *, panel: ToolMathPanel = "arithmetic", remind_tool: bool = False,
) -> Iterator[Sample]:
    """Yield the selected fixed calculator panel in stable order."""
    for sample_id, question, expression, expected in _panel_problems(panel):
        if remind_tool:
            question = f"{question} {TOOL_INSTRUCTIONS} Include every step of the calculation in one expression."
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
    expert_replay: bool = True,
    panel: ToolMathPanel = "arithmetic",
    group_size: int = _GROUP_SIZE,
    temperature: float | None = None,
    train_seq_len: int | None = None,
    require_tool: bool = False,
    history_policy: HistoryPolicy | None = None,
) -> RLConfig:
    """Build the minimal two-turn calculator-math recipe.

    Reuses :func:`examples.rl.kimi_math16.make_kimi_math16_config` for every
    model/train-numeric/rubric/sampling/stability field and the Monarch
    2-trainer + 2-generator topology, then swaps exactly what the two-turn
    tool-math run needs: fresh siblings from each prompt in the selected
    panel on each of two updates, the ``fixed_batch`` message
    environment over :func:`tool_math_dataset` with the 512/256/1024 two-turn
    budgets, the 2048-token served context, and diagnostics with raw rollout
    records and the served-weight ULP sample on. Expert replay (R3) defaults
    to enabled for both turns.

    Args:
        dump_folder: run artifact directory (the facade creates a fresh
            ``rl_run_*`` directory below it).
        ckpt_subdir: checkpoint subdirectory under ``dump_folder``.
        base_url: root URL of the native vLLM generate server.
        expert_replay: replay the rollout's expert IDs during training.
        panel: fixed arithmetic or word-problem prompt panel.
        group_size: fresh responses per prompt, with eight by default.
        temperature: shared sampling and scoring temperature, inherited if unset.
        train_seq_len: packed training width, independent of the generation budgets.
            Omit to retain the math16 training shape.
        require_tool: repeat the JSON protocol in the question and only
            reward a completed tool interaction with a correct boxed answer.
            False preserves the original recipe shared by the PPO examples.
        history_policy: optional shared message history policy.

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe, revalidated at
        the root so the message-environment context/R3 invariants hold.
    """
    num_prompts = len(_panel_problems(panel))
    base = make_kimi_math16_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
        expert_replay=expert_replay,
    )
    rl_diagnostics = RLDiagnosticsConfig(
        record_rollouts=True,
        weight_ulp_sample_size=1024,
    )
    sampling_temperature = base.rollout.temperature if temperature is None else temperature
    return RLConfig(
        model=base.model,
        train=base.train.model_copy(
            update={
                "logging": base.train.logging.model_copy(update={"rl": rl_diagnostics}),
                "global_batch_size": group_size * num_prompts,
                "seq_len": base.train.seq_len if train_seq_len is None else train_seq_len,
                "steps": _TOOL_MATH_STEPS,
            }
        ),
        renderer=base.renderer,
        algorithm=base.algorithm.model_copy(
            update={
                "group_size": group_size,
                "num_prompts_per_step": num_prompts,
            }
        ),
        environment=MessageEnvironmentConfig(
            dataset=DATASET_PATH,
            dataset_kwargs={
                **({"panel": panel} if panel != "arithmetic" else {}),
                **({"remind_tool": True} if require_tool else {}),
            },
            dataset_mode="fixed_batch",
            factory=FACTORY_PATH,
            timeout_seconds=_TIMEOUT_SECONDS,
            max_context_tokens=_MAX_CONTEXT_TOKENS,
            history_policy=history_policy,
        ),
        rubric=calculator_rubric() if require_tool else FunctionRubricConfig(fn=REWARD_FN_PATH),
        rollout=base.rollout.model_copy(
            update={
                "temperature": sampling_temperature,
                "max_prompt_tokens": _MAX_PROMPT_TOKENS,
                "max_response_tokens": _MAX_RESPONSE_TOKENS,
            }
        ),
        resources=base.resources,
        generator=base.generator.model_copy(
            update={
                "temperature": sampling_temperature,
                "max_tokens": _MAX_RESPONSE_TOKENS,
                "max_model_len": _SERVER_CONTEXT,
            }
        ),
        weights=base.weights,
        schedule=base.schedule.model_copy(update={"max_consecutive_empty_steps": _MAX_CONSECUTIVE_EMPTY_STEPS}),
        stability=base.stability,
        evaluation=None,
    )
