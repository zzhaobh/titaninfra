"""Slime-style single-turn function environment.

This module is the narrow async adapter between an injected completion
backend (``generate_fn``) and the canonical RL domain records. It contains no
inference-backend imports; the backend is always injected as a callable.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.gym.config import normalize_trusted_path
from titaninfra.rl.repetition import RepetitionDetectionConfig, valid_finish
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, RubricOutput, Turn

logger = logging.getLogger(__name__)

Message = dict[str, Any]
GenerateFn = Callable[[tuple[Message, ...]], Awaitable[Completion]]

_FINISHED = "stop"
_LENGTH_TRUNCATED = "length"
_PARSE_FAILURE_FINISH_REASONS = frozenset({"parse_error", "error_parse"})


class FunctionEnvConfig(BaseModel):
    """Tunables and trusted import paths for the single-turn function environment.

    ``dataset`` and ``rollout_fn`` stay optional so runtime-only callers keep
    working with the default ``FunctionEnvConfig()``; the root
    ``titaninfra.rl.config.RLConfig`` requires both for a production recipe.
    The type parses ``max_turns >= 1``, but any value other than 1 is
    rejected — by ``RLConfig`` at recipe level and by
    ``run_function_rollout`` at runtime — because the function environment
    is strictly single-turn in this phase.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    dataset: str | None = Field(default=None, min_length=1)
    rollout_fn: str | None = Field(default=None, min_length=1)
    max_turns: int = Field(default=1, ge=1)
    dataset_mode: Literal["stream", "fixed_batch"] = "stream"
    """Dataset traversal policy. ``stream`` consumes each sample once in order.
    ``fixed_batch`` reuses the first ``num_prompts_per_step`` unique samples for
    every update, including after resume; the persisted cursor counts presented
    prompt slots rather than unique samples skipped from the dataset.
    """
    dataset_kwargs: dict[str, Any] = Field(default_factory=dict)
    """Keyword arguments handed exactly once to the trusted dataset config or
    factory when the facade instantiates it (e.g. ``split`` / ``seed`` /
    ``max_samples`` for ``GSM8KDataset.Config``).

    Keys must be strings and the mapping must be JSON-serializable because the
    recipe dump — kwargs included — is hashed into the resolved config. The
    default empty mapping keeps the legacy default-construction semantics.
    """

    @field_validator("dataset", "rollout_fn", mode="before")
    @classmethod
    def _normalize_gym_trusted_paths(cls, value: Any) -> Any:
        # Legacy titaninfra.rl.{rl_gym,if_gym} gym paths in historical recipes
        # normalize to the canonical titaninfra.rl.gym home before any Literal
        # or trusted-path validation runs.
        return normalize_trusted_path(value)

    @field_validator("dataset_kwargs", mode="before")
    @classmethod
    def _validate_dataset_kwargs(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            raise ValueError(f"dataset_kwargs must be a mapping, got {value!r}")
        for key in value:
            # bool first: True is an int subclass and json.dumps would
            # silently stringify it.
            if isinstance(key, bool) or not isinstance(key, str):
                raise ValueError(f"dataset_kwargs keys must be strings, got {key!r}")
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"dataset_kwargs must be JSON-serializable: {exc}"
            ) from exc
        return value


@dataclass(frozen=True, slots=True)
class FunctionEnvResult:
    """Optional structured return value from a rollout function."""

    completion: Completion
    done: bool = True


class GenerateContext:
    """Generation handle handed to rollout functions.

    ``generate`` requests one completion from the injected backend and
    enforces that the completion was produced by the requested policy
    version. A mismatch raises ``ValueError`` and aborts the rollout instead
    of being silently scored.
    """

    def __init__(self, generate_fn: GenerateFn, policy_version: int) -> None:
        self._generate_fn = generate_fn
        self.policy_version = policy_version

    async def generate(self, messages: tuple[Message, ...]) -> Completion:
        completion = await self._generate_fn(messages)
        if not isinstance(completion, Completion):
            raise TypeError(
                f"generate_fn must return Completion, got {type(completion).__name__}"
            )
        if completion.policy_version != self.policy_version:
            raise RolloutPolicyError(
                "policy_version mismatch: requested "
                f"{self.policy_version}, completion has {completion.policy_version}"
            )
        return completion


def _status_for_completion(
    completion: Completion, detector: RepetitionDetectionConfig | None = None
) -> RolloutStatus:
    finish_reason = completion.finish_reason
    if finish_reason in _PARSE_FAILURE_FINISH_REASONS and completion.stop_reason is None:
        return RolloutStatus.ERROR_PARSE
    if not valid_finish(finish_reason, completion.stop_reason, detector):
        return RolloutStatus.ERROR_INFRA
    if finish_reason == _FINISHED:
        return RolloutStatus.COMPLETED
    if finish_reason == _LENGTH_TRUNCATED:
        return RolloutStatus.TRUNCATED_MAX_LENGTH
    return RolloutStatus.REPETITION


def _repetition_reward(detector: RepetitionDetectionConfig) -> RubricOutput:
    return RubricOutput(
        detector.reward,
        breakdown={"stop_reason": "repetition_detected", "repetition_detection": detector.sampling_params()},
    )


def _coerce_reward(reward: float | RubricOutput) -> RubricOutput:
    if isinstance(reward, RubricOutput):
        return reward
    return RubricOutput(reward=float(reward))


def _infra_error(exc: BaseException) -> str:
    """Record safe failure identifiers without reading arbitrary exception text."""
    name = type(exc).__name__
    name = name[:64] if name.isascii() and name.isidentifier() else "Exception"
    status = getattr(exc, "status_code", None)
    if type(status) is int and 100 <= status <= 599:
        return f"{name} (HTTP {status})"
    os_error = exc if isinstance(exc, OSError) else exc.__cause__
    if isinstance(os_error, OSError) and type(os_error.errno) is int and 0 <= os_error.errno <= 65535:
        return f"{name} (errno {os_error.errno})"
    return name


def _infra_failure(sample: Any, policy_version: int, reason: str) -> Rollout:
    return Rollout(
        sample_id=sample.sample_id,
        policy_version=policy_version,
        status=RolloutStatus.ERROR_INFRA,
        turns=(),
        infra_error=reason,
    )


async def run_function_rollout(
    sample: Any,
    generate_fn: GenerateFn,
    rollout_fn: RolloutFn | None = None,
    reward_fn: RewardFn | None = None,
    policy_version: int = 0,
    config: FunctionEnvConfig | None = None,
    prompt_token_ids: tuple[int, ...] | None = None,
    repetition_detection: RepetitionDetectionConfig | None = None,
) -> Rollout:
    """Run one single-turn rollout for ``sample`` and return a completed ``Rollout``.

    ``rollout_fn`` receives the sample and a ``GenerateContext`` and may
    return either a ``Completion`` or a ``FunctionEnvResult``. The adapter
    creates exactly one ``Turn`` holding the original, unmodified
    ``Completion`` — token ids and behavior logprobs are never re-rendered.
    Confirmed repetition has a fixed reward. Other trainable outcomes use ``reward_fn``.

    Policy-version mismatches raise ``ValueError`` — both for completions
    obtained through ``GenerateContext.generate`` and for completions a
    custom rollout function returns directly. A ``config`` whose
    ``max_turns`` is not exactly 1 raises ``ValueError`` before any
    generation: the function environment is strictly single-turn and
    multi-turn budgets must go through a message environment instead.
    Generator, rollout and timeout failures are logged with their cause and
    produce
    ``RolloutStatus.ERROR_INFRA`` with no reward; external cancellation is
    re-raised, never rewritten into a rollout status. Parse failures
    signalled by the backend through the completion's ``finish_reason`` keep
    their policy statuses. Reward (rubric) exceptions are never swallowed:
    reward evaluation happens outside the infra-error handler so rubric bugs
    propagate to the caller.

    ``prompt_token_ids`` are the renderer's actual prompt input ids; when
    given they are validated up front — before the backend is called — and
    stored verbatim on the single produced ``Turn``. ``None`` keeps the
    default path with an empty prompt on the turn.
    """
    config = config or FunctionEnvConfig()
    if config.max_turns != 1:
        raise ValueError(
            "run_function_rollout is strictly single-turn and requires "
            f"config.max_turns=1, got {config.max_turns}"
        )
    prompt_ids: tuple[int, ...] = ()
    if prompt_token_ids is not None:
        prompt_ids = tuple(prompt_token_ids)
        for token_id in prompt_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError(f"prompt_token_ids must contain integers, got {token_id!r}")
    ctx = GenerateContext(generate_fn=generate_fn, policy_version=policy_version)
    rollout_fn = rollout_fn or _default_rollout

    async def _run() -> Completion | FunctionEnvResult:
        return await rollout_fn(sample, ctx)

    try:
        if config.timeout_seconds is not None:
            outcome = await asyncio.wait_for(_run(), timeout=config.timeout_seconds)
        else:
            outcome = await _run()
    except ValueError:
        raise
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        reason = _infra_error(exc)
        logger.error("function rollout infrastructure failure for sample %s (%s)", sample.sample_id, reason)
        return _infra_failure(sample, policy_version, reason)

    completion = outcome.completion if isinstance(outcome, FunctionEnvResult) else outcome
    if not isinstance(completion, Completion):
        raise TypeError(f"rollout_fn must return Completion or FunctionEnvResult, got {type(completion).__name__}")
    if completion.policy_version != policy_version:
        raise RolloutPolicyError(
            "policy_version mismatch: requested "
            f"{policy_version}, completion has {completion.policy_version}"
        )

    turn = Turn(completion=completion, prompt_token_ids=prompt_ids)
    status = _status_for_completion(completion, repetition_detection)
    reward = None
    if status is RolloutStatus.REPETITION:
        assert repetition_detection is not None
        reward = _repetition_reward(repetition_detection)
    elif status.is_trainable and reward_fn is not None:
        reward = _coerce_reward(reward_fn(sample, completion))
    return Rollout(
        sample_id=sample.sample_id,
        policy_version=policy_version,
        status=status,
        turns=(turn,),
        reward=reward,
        infra_error="invalid generation finish or stop reason" if status is RolloutStatus.ERROR_INFRA else None,
    )


async def _default_rollout(sample: Any, ctx: GenerateContext) -> Completion:
    return await ctx.generate(sample.messages)


RolloutFn = Callable[[Any, GenerateContext], Awaitable[Completion | FunctionEnvResult]]
RewardFn = Callable[[Any, Completion], float | RubricOutput]
