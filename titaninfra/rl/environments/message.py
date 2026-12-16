"""Pure-domain bounded N-turn MessageEnv rollout over original sampled tokens.

The environment owns message interaction; the runner owns rendering, generation,
budgets and token-prefix bridging. This module deliberately has no backend or
actor-framework imports. It produces canonical ``Rollout`` records only; the
training-sample bridge packs a continuous multi-turn ``EXTEND`` rollout into
ONE ``TrainingSample`` (every intermediate turn bridges with
``BridgeAction.EXTEND``), so the whole sampled trajectory — not just the final
assistant turn — is the training fact.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from titaninfra.data.schema import HistoryPolicy
from titaninfra.data.sft.history import Summarizer, require_history
from titaninfra.monitoring.resources import observe_event, observed, phase
from titaninfra.rl.agent.compaction import compact
from titaninfra.rl.agent.config import CompactionConfig, PartialRolloutConfig
from titaninfra.rl.agent.trajectory import require_current_turn, validate_completion_versions, version_counts
from titaninfra.rl.environments.function import (
    _coerce_reward,
    _infra_failure,
    _status_for_completion,
)
from titaninfra.rl.types import (
    BridgeAction,
    Completion,
    Rollout,
    RolloutStatus,
    RubricOutput,
    Sample,
    Turn,
)

__all__ = [
    "EnvInit",
    "EnvStep",
    "LocalToolEnv",
    "MessageEnv",
    "MessageRolloutConfig",
    "ToolCallError",
    "run_message_rollout",
]

logger = logging.getLogger(__name__)

Message = Mapping[str, Any]
GenerateIdsFn = Callable[..., Awaitable[Completion]]
RewardFn = Callable[[Sample, Completion], float | RubricOutput]


class ToolCallError(Exception):
    """The assistant's tool arguments were rejected by the tool itself.

    ``LocalToolEnv`` converts only this exception into
    ``RolloutStatus.ERROR_PARSE`` — a model-negative signal the trajectory is
    still trained on. Any other exception out of ``tool_fn`` stays an
    unexpected infrastructure failure and never becomes a reward signal.
    """


@dataclass(frozen=True, slots=True)
class EnvInit:
    messages: tuple[Message, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "messages", tuple(self.messages))


@dataclass(frozen=True, slots=True)
class EnvStep:
    messages: tuple[Message, ...] = ()
    done: bool = False
    status: RolloutStatus | str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "messages", tuple(self.messages))
        status = self.status
        if isinstance(status, str):
            status = RolloutStatus(status)
        object.__setattr__(self, "status", status)


class MessageEnv(Protocol):
    """Message-only interaction contract.

    A non-terminal step must append environment observations and leave the
    conversation ending in a user message. Invalid transitions are
    infrastructure failures, not model-negative rewards.
    """

    async def init(self, env_input: Sample) -> EnvInit: ...

    async def step(self, assistant_message: Message) -> EnvStep: ...

    async def close(self) -> None: ...


class MessageRolloutConfig(BaseModel):
    """Infrastructure budgets for the bounded multi-turn message environment.

    ``max_turns`` is a strict integer in ``[1, 8]`` (default 2): pydantic's
    lax int coercion would silently accept ``True``/``1.0``/``"3"``, so only
    actual integers inside the bound are admitted.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_turns: int = Field(default=2, strict=True, ge=1, le=8)
    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_context_tokens: int | None = Field(default=None, ge=1, strict=True)
    compaction: CompactionConfig | None = None
    partial_rollout: PartialRolloutConfig = PartialRolloutConfig()

    @model_validator(mode="after")
    def _validate_budget(self) -> MessageRolloutConfig:
        if self.compaction is not None:
            self.compaction.check_budget(self.max_turns, self.max_context_tokens)
        return self


class LocalToolEnv:
    """One strict JSON tool call followed by one final assistant answer."""

    def __init__(
        self,
        tool_name: str,
        tool_fn: Callable[[Mapping[str, Any]], str],
        observation_prefix: str = "Observation:",
    ) -> None:
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("tool_name must be a nonempty string")
        if not callable(tool_fn):
            raise TypeError("tool_fn must be callable")
        if not isinstance(observation_prefix, str):
            raise TypeError("observation_prefix must be a string")
        self._tool_name = tool_name
        self._tool_fn = tool_fn
        self._observation_prefix = observation_prefix
        self._messages: tuple[Message, ...] = ()
        self._step_count = 0
        self._closed = False

    async def init(self, env_input: Sample) -> EnvInit:
        if self._closed:
            raise ValueError("environment is closed")
        self._messages = tuple(env_input.messages)
        self._step_count = 0
        return EnvInit(messages=self._messages)

    async def step(self, assistant_message: Message) -> EnvStep:
        if self._closed:
            raise ValueError("environment is closed")
        if not self._messages:
            raise RuntimeError("environment.init must run before step")
        self._step_count += 1
        if self._step_count > 1:
            return EnvStep(done=True)

        try:
            call = json.loads(assistant_message.get("content", ""))
        except (json.JSONDecodeError, TypeError):
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
        if not isinstance(call, Mapping):
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
        arguments = call.get("arguments")
        if call.get("name") != self._tool_name or not isinstance(arguments, Mapping):
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)

        try:
            with phase("tool.call", tool=self._tool_name, tool_calls=1):
                result = self._tool_fn(arguments)
        except ToolCallError:
            # The model's arguments were rejected by the tool: a model-negative
            # parse signal, not an infrastructure failure.
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
        observation = {
            "role": "user",
            "content": f"{self._observation_prefix} {result}",
        }
        return EnvStep(messages=(observation,))

    async def close(self) -> None:
        self._closed = True


@dataclass(frozen=True, slots=True)
class MessageRollout(Rollout):
    """Carry explicit version admission across the rollout-to-trainer boundary."""

    partial_rollout: PartialRolloutConfig = PartialRolloutConfig()


def _terminal_rollout(
    sample: Sample,
    policy_version: int,
    status: RolloutStatus,
    turns: Sequence[Turn],
) -> Rollout:
    return Rollout(
        sample_id=sample.sample_id,
        policy_version=policy_version,
        status=status,
        turns=tuple(turns),
    )


@observed("rollout.message")
async def run_message_rollout(
    sample: Sample,
    *,
    environment: MessageEnv,
    renderer: Any,
    generate_ids_fn: GenerateIdsFn,
    reward_fn: RewardFn | None = None,
    request_id_prefix: str,
    policy_version: int,
    config: MessageRolloutConfig,
    prompt_token_ids: tuple[int, ...] | None = None,
    summarize: Summarizer | None = None,
) -> Rollout:
    """Run at most ``config.max_turns`` assistant turns while preserving sampled token history.

    Generation and environment work share ``timeout_seconds``; reward evaluation
    follows the existing function-environment convention and runs outside that
    budget. Rubric exceptions and external cancellation propagate unchanged.
    Every trainable policy outcome, including parse errors and truncations, is
    scored by the supplied rubric. Infrastructure, unknown and prompt-budget
    failures carry no reward.
    """

    async def execute() -> Rollout:
        try:
            if not isinstance(request_id_prefix, str) or not request_id_prefix:
                raise ValueError("request_id_prefix must be a nonempty string")
            with phase("env.init"):
                initialized = await environment.init(sample)
            if not isinstance(initialized, EnvInit):
                raise TypeError("environment.init must return EnvInit")
            messages = initialized.messages
            prompt_ids = (
                tuple(prompt_token_ids)
                if prompt_token_ids is not None
                else renderer.render_prompt(messages)
            )
            for token_id in prompt_ids:
                if isinstance(token_id, bool) or not isinstance(token_id, int):
                    raise ValueError(
                        f"prompt_token_ids must contain integers, got {token_id!r}"
                    )
            prefix_len: int | None = None
            bridge_action: BridgeAction | None = None
            turns: list[Turn] = []
            starts: list[int] = []
            history = None
            event = None
            epoch = 0
            salt = None
            budget = config.compaction
            if summarize is not None and budget is None:
                raise ValueError("summarize requires compaction")
            if budget is not None:
                if not getattr(renderer, "family", None):
                    raise ValueError("compaction requires a family renderer")
                if summarize is None:
                    require_history(renderer.family, HistoryPolicy(keep_last_n=1), set())
                else:
                    require_history(renderer.family, HistoryPolicy(insert_summary=True), {"system_prefix"})

            for turn_index in range(config.max_turns):
                if (
                    config.max_context_tokens is not None
                    and len(prompt_ids) > config.max_context_tokens
                ):
                    status = (
                        RolloutStatus.FIRST_PROMPT_TOO_LONG
                        if turn_index == 0
                        else RolloutStatus.TRUNCATED_PROMPT_TOO_LONG
                    )
                    return _terminal_rollout(sample, policy_version, status, turns)

                completion = await generate_ids_fn(
                    f"{request_id_prefix}-turn-{turn_index}",
                    prompt_ids,
                    **({"cache_salt": salt} if salt else {}),
                )
                if not isinstance(completion, Completion):
                    raise TypeError("generate_ids_fn must return Completion")
                if config.partial_rollout.mixed_version_policy == "latest_only":
                    validate_completion_versions(completion)
                    if completion.policy_version > policy_version:
                        raise ValueError("completion exceeds rollout policy_version")
                elif completion.policy_version != policy_version:
                    if config.partial_rollout.mixed_version_policy == "audit":
                        counts = version_counts((*turns, Turn(completion)), config.partial_rollout)
                        logger.error("agent/1 request=%s sampled_tokens_by_version=%s", request_id_prefix, counts)
                    raise ValueError(
                        "policy_version mismatch: requested "
                        f"{policy_version}, completion has {completion.policy_version}"
                    )
                turns.append(
                    Turn(
                        completion=completion,
                        prompt_token_ids=prompt_ids,
                        prompt_prefix_len=prefix_len,
                        bridge_action=bridge_action,
                        compaction_event=event,
                    )
                )
                if completion.finish_reason != "stop":
                    return _terminal_rollout(
                        sample,
                        policy_version,
                        _status_for_completion(completion),
                        turns,
                    )

                parsed = renderer.parse_completion(
                    completion.token_ids,
                    completion.finish_reason,
                )
                assistant_message = {
                    "role": "assistant",
                    "content": parsed.content,
                }
                try:
                    with phase("env.step", turn_index=turn_index):
                        step = await environment.step(assistant_message)
                except ValueError:
                    logger.exception(
                        "environment transition failed (sample_id=%s)",
                        sample.sample_id,
                    )
                    return _terminal_rollout(
                        sample,
                        policy_version,
                        RolloutStatus.ERROR_INFRA,
                        turns,
                    )
                if not isinstance(step, EnvStep):
                    raise TypeError("environment.step must return EnvStep")
                if budget is not None:
                    starts.append(len(messages))
                messages = (*messages, assistant_message, *step.messages)
                if step.done:
                    return _terminal_rollout(
                        sample,
                        policy_version,
                        step.status or RolloutStatus.COMPLETED,
                        turns,
                    )
                if turn_index + 1 >= config.max_turns:
                    return _terminal_rollout(
                        sample,
                        policy_version,
                        RolloutStatus.TRUNCATED_MAX_TURNS,
                        turns,
                    )

                try:
                    bridged = renderer.bridge(
                        prompt_ids,
                        completion.token_ids,
                        messages,
                        allow_full_render=False,
                        **({"history": history} if history else {}),
                    )
                except ValueError:
                    logger.exception(
                        "environment produced an invalid next-turn prompt (sample_id=%s)",
                        sample.sample_id,
                    )
                    return _terminal_rollout(
                        sample,
                        policy_version,
                        RolloutStatus.ERROR_INFRA,
                        turns,
                    )
                if bridged.action is not BridgeAction.EXTEND:
                    return _terminal_rollout(
                        sample,
                        policy_version,
                        RolloutStatus.ERROR_INFRA,
                        turns,
                    )
                if bridged.prompt is None:
                    raise RuntimeError("EXTEND bridge returned no prompt")
                prompt_ids = bridged.prompt.token_ids
                prefix_len = bridged.prefix_len
                bridge_action = bridged.action
                event = None
                if budget is not None and len(prompt_ids) > budget.trigger_tokens:
                    result = None
                    if epoch < budget.max_compactions:
                        result = compact(
                            renderer, messages, tuple(starts), prompt_ids, budget.trigger_tokens,
                            previous=history, summarize=summarize,
                        )
                    if result is None:
                        return _terminal_rollout(
                            sample, policy_version, RolloutStatus.TRUNCATED_PROMPT_TOO_LONG, turns
                        )
                    history, event = result
                    prompt_ids = event.after_tokens
                    prefix_len = 0
                    bridge_action = BridgeAction.FULL_RENDER
                    epoch += 1
                    salt = f"rl:{request_id_prefix}:v{policy_version}:seg-{epoch}"

            raise AssertionError("message rollout exhausted without a terminal state")
        finally:
            with phase("env.close"):
                await environment.close()

    inner_timeout = False

    async def execute_identified():
        nonlocal inner_timeout
        try:
            return await execute()
        except asyncio.TimeoutError:
            inner_timeout = True
            raise

    started = time.monotonic()
    try:
        if config.timeout_seconds is None:
            rollout = await execute_identified()
        else:
            rollout = await asyncio.wait_for(
                execute_identified(),
                timeout=config.timeout_seconds,
            )
    except asyncio.TimeoutError:
        observe_event(event="environment", timeout_count=1,
                      timeout_scope="inner_operation" if inner_timeout else "message_rollout_budget",
                      elapsed_seconds=time.monotonic() - started, status="timeout", unsynchronized=True)
        return _infra_failure(sample, policy_version)
    except ValueError:
        raise
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception(
            "message rollout hit an infra error (sample_id=%s)",
            sample.sample_id,
        )
        return _infra_failure(sample, policy_version)

    if rollout.turns and config.partial_rollout.mixed_version_policy == "latest_only":
        require_current_turn(rollout.turns[-1].completion, policy_version)
        rollout = MessageRollout(
            rollout.sample_id, policy_version, rollout.status, rollout.turns,
            partial_rollout=config.partial_rollout,
        )
    if rollout.turns and (config.compaction or config.partial_rollout.mixed_version_policy == "audit"):
        counts = version_counts(rollout.turns, config.partial_rollout)
        if config.partial_rollout.mixed_version_policy == "audit":
            logger.info("agent/1 request=%s sampled_tokens_by_version=%s", request_id_prefix, counts)
        if config.compaction:
            if not rollout.segments:
                raise ValueError("missing trajectory segments")
    if (
        reward_fn is not None
        and rollout.turns
        and rollout.status.is_trainable
    ):
        with phase("reward"):
            reward = _coerce_reward(reward_fn(sample, rollout.turns[-1].completion))
        rollout = dataclasses.replace(rollout, reward=reward)
    return rollout
