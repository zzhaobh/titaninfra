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
context. Expert replay (R3) defaults to enabled. Raw rollout records
and the served-weight ULP diagnostics are on.

This recipe re-exports :func:`titaninfra.rl.gym.tools.calculator`. Invalid
expressions produce the model-negative ``ERROR_PARSE`` status.

For longer production runs, override train.ckpt_interval=10 and train.keep_latest_k=2.
Preserve the recipe cadence for acceptance and matched comparisons.
"""

from __future__ import annotations

from collections.abc import Iterator

from examples.rl.kimi_math16 import make_kimi_math16_config
from titaninfra.config import (
    FunctionRubricConfig,
    MessageEnvironmentConfig,
    RLConfig,
    RLDiagnosticsConfig,
)
from titaninfra.rl.environments import LocalToolEnv, MessageEnv
from titaninfra.rl.gym.tools import TOOL_MATH_SYSTEM_PROMPT, calculator, tool_math_messages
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
# and a 1024-token per-sibling context. The 2048-token server cap and the
# inherited training sequence must each leave room for the next response.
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
# recipe's 32. The smoke default (8) aborted the first real acceptance
# run before any optimizer update could land.
_MAX_CONSECUTIVE_EMPTY_STEPS = 32

SYSTEM_PROMPT = TOOL_MATH_SYSTEM_PROMPT

# Fixed unique problems: (sample id, user question, reference expression,
# reference answer). The reference answers are what the safe calculator
# returns for the reference expressions and what the math rubric expects.
# Both are exact non-terminating decimal divisions: the controller admits a
# group only on reward variance, and with the strict two-turn prompt the born
# policy copies integer answers essentially perfectly (zero variance, no
# reachable second update in the observed run); copying a ~17-char
# decimal verbatim sustains the variance GRPO needs at the pinned
# temperature-0.5 sampling point.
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


def make_environment() -> MessageEnv:
    """Fresh two-turn ``LocalToolEnv`` wired to the safe calculator.

    Resolved through ``environment.factory`` on the rollout worker once per
    sibling rollout.
    """
    return LocalToolEnv(TOOL_NAME, calculator)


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
    expert_replay: bool = True,
) -> RLConfig:
    """Build the minimal two-turn calculator-math recipe.

    Reuses :func:`examples.rl.kimi_math16.make_kimi_math16_config` for every
    model/train-numeric/rubric/sampling/stability field and the Monarch
    2-trainer + 2-generator topology, then swaps exactly what the two-turn
    tool-math run needs: eight siblings from each of two fixed unique prompts
    per update (global batch 16, two updates), the ``fixed_batch`` message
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

    Returns:
        The frozen, fully explicit :class:`RLConfig` recipe, revalidated at
        the root so the message-environment context/R3 invariants hold.
    """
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
    return RLConfig(
        model=base.model,
        train=base.train.model_copy(
            update={
                "logging": base.train.logging.model_copy(update={"rl": rl_diagnostics}),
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
        schedule=base.schedule.model_copy(update={"max_consecutive_empty_steps": _MAX_CONSECUTIVE_EMPTY_STEPS}),
        stability=base.stability,
        evaluation=None,
    )
