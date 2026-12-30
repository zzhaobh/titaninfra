"""Pure-domain bounded N-turn MessageEnv rollout over original sampled tokens.

The environment owns message interaction; the runner owns rendering, generation,
budgets and token-prefix bridging. This module deliberately has no backend or
actor-framework imports. It produces canonical ``Rollout`` records only; the
training-sample bridge packs exact extensions into one document. Verified
history rewrites start a separate document at a new user query. Original
sampled actions in both documents remain eligible for the training loss.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import math
import sqlite3
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

import msgspec

import titaninfra.config.agent as agent_config
import titaninfra.config.environment as env_config
from titaninfra.data.schema import ActionBlock, HistoryPolicy, ToolResultBlock, ToolUseBlock
from titaninfra.data.sft.history import Summarizer, require_history, summary_style
from titaninfra.monitoring.resources import observe_event, observed, phase
from titaninfra.rl.agent.compaction import compact
from titaninfra.rl.agent.policy_compactor import compact_with_policy
from titaninfra.rl.agent.trajectory import require_current_turn, validate_completion_versions, version_counts
from titaninfra.rl.environments.function import (
    _coerce_reward,
    _infra_error,
    _infra_failure,
    _repetition_reward,
    _status_for_completion,
)
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.types import (
    BridgeAction,
    Completion,
    Rollout,
    RolloutStatus,
    RubricOutput,
    Sample,
    SessionScore,
    Turn,
)

__all__ = [
    "EnvInit",
    "EnvStep",
    "LocalToolEnv",
    "MessageEnv",
    "ToolCallError",
    "run_message_rollout",
]

logger = logging.getLogger(__name__)

Message = Mapping[str, Any]
GenerateIdsFn = Callable[..., Awaitable[Completion]]
RewardFn = Callable[[Sample, Completion], float | RubricOutput | Awaitable[float | RubricOutput]]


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
    # Private reset evidence. Render only messages, never the simulator state.
    initial_state_digest: str | None = dataclasses.field(default=None, kw_only=True, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "messages", tuple(self.messages))


@dataclass(frozen=True, slots=True)
class EnvStep:
    messages: tuple[Message, ...] = ()
    done: bool = False
    status: RolloutStatus | str | None = None
    user_query: bool | None = None
    infra_error: str | None = dataclasses.field(default=None, kw_only=True)
    tool_event: str | None = dataclasses.field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "messages", tuple(self.messages))
        if self.tool_event not in (None, "success", "failure", "parse", "schema"):
            raise ValueError("invalid tool event")
        status = self.status
        if isinstance(status, str):
            status = RolloutStatus(status)
        if status is RolloutStatus.REPETITION:
            raise ValueError("only generation can report a repetition stop")
        object.__setattr__(self, "status", status)


def _step_messages(step: EnvStep) -> tuple[tuple[Message, ...], bool]:
    """Keep the rendered user-query boundary in sync with the trajectory cursor."""
    messages = []
    new_query = False
    for message in step.messages:
        if message.get("role") == "user":
            tool_result = any(
                isinstance(block, ToolResultBlock)
                or isinstance(block, Mapping) and block.get("type") == "tool_result"
                for block in message.get("blocks", ())
            )
            query = step.user_query if step.user_query is not None else message.get("user_query", not tool_result)
            if type(query) is not bool:
                raise ValueError("user_query must be a boolean")
            if not query or "user_query" in message:
                message = {**message, "user_query": query}
            new_query |= query
        messages.append(message)
    return tuple(messages), new_query


class MessageEnv(Protocol):
    """Message-only interaction contract.

    Optional score_session(session_id, policy_version) returns a private SessionScore before close.
    A non-terminal step must append environment observations and leave the
    conversation accepted by the renderer. Invalid transitions are
    infrastructure failures, not model-negative rewards.
    """

    async def init(self, env_input: Sample) -> EnvInit: ...

    async def step(self, assistant_message: Message) -> EnvStep: ...

    async def close(self) -> None: ...


class LocalToolEnv:
    """One JSON call or native parallel batch, followed by a final answer.

    Synchronous tools run in bounded threads for batches. Use SubprocessToolSandbox
    for hard execution limits: cancelling a thread only stops waiting for it.
    """

    def __init__(
        self,
        tool_name: str,
        tool_fn: Callable[[Mapping[str, Any]], str | Awaitable[str]] | None = None,
        observation_prefix: str = "Observation:",
        *,
        tool_factory: Callable[[], Callable[[Mapping[str, Any]], str | Awaitable[str]]] | None = None,
        max_parallel_tools: int = 4,
        tool_timeout_seconds: float = 30.0,
    ) -> None:
        if type(max_parallel_tools) is not int or max_parallel_tools < 1:
            raise ValueError('max_parallel_tools must be a positive integer')
        if (type(tool_timeout_seconds) not in (int, float) or not math.isfinite(tool_timeout_seconds)
                or tool_timeout_seconds <= 0):
            raise ValueError('tool_timeout_seconds must be finite and positive')
        self._slots = asyncio.Semaphore(max_parallel_tools)
        self._timeout = tool_timeout_seconds
        self._pool = ThreadPoolExecutor(max_workers=max_parallel_tools)
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("tool_name must be a nonempty string")
        if tool_fn is not None and not callable(tool_fn):
            raise TypeError("tool_fn must be callable")
        if tool_factory is not None and not callable(tool_factory):
            raise TypeError("tool_factory must be callable")
        if tool_fn is None and tool_factory is None:
            raise TypeError("tool_fn or tool_factory is required")
        if not isinstance(observation_prefix, str):
            raise TypeError("observation_prefix must be a string")
        self._tool_name = tool_name
        self._tool_fn = tool_fn
        self._tool_factory = tool_factory
        self._observation_prefix = observation_prefix
        self._messages: tuple[Message, ...] = ()
        self._step_count = 0
        self._recovery_pending = False
        self._closed = False

    def _create_tool(self) -> None:
        if self._tool_factory is None:
            return
        self._tool_fn = self._tool_factory()
        if not callable(self._tool_fn):
            raise TypeError("tool_factory must return a callable")

    async def init(self, env_input: Sample) -> EnvInit:
        if self._closed:
            raise ValueError("environment is closed")
        self._messages = tuple(env_input.messages)
        self._step_count = 0
        self._recovery_pending = False
        self._create_tool()
        return EnvInit(messages=self._messages)

    async def resume_turn(self, sample: Sample, messages: tuple[Message, ...], index: int) -> None:
        self._messages = messages
        self._step_count = index
        self._recovery_pending = False
        self._create_tool()

    def _restore_tool_correction(self, pending: bool) -> None:
        if type(pending) is not bool or (pending and self._tool_factory is None):
            raise ValueError("invalid saved tool correction state")
        self._recovery_pending = pending

    tool_events: list[str] | None = None

    def _event(self, outcome):
        if self.tool_events is not None:
            self.tool_events.append(outcome)

    async def step(self, assistant_message: Message) -> EnvStep:
        if self._closed:
            raise ValueError("environment is closed")
        if not self._messages:
            raise RuntimeError("environment.init must run before step")
        self._step_count += 1
        max_tool_steps = 2 if self._recovery_pending else 1
        if self._step_count > max_tool_steps:
            return EnvStep(done=True)

        calls = [b for b in assistant_message.get('blocks', ()) if isinstance(b, ToolUseBlock)]
        if calls:
            if len({c.id for c in calls}) != len(calls) or any(not c.id for c in calls):
                self._event("schema")
                return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
            results = await asyncio.gather(*(self._call(c) for c in calls), return_exceptions=True)
            messages = []
            failure = None
            for call, result in zip(calls, results, strict=True):
                if call.name != self._tool_name or not isinstance(call.input, Mapping):
                    self._event("schema")
                else:
                    self._event("failure" if isinstance(result, BaseException) or result.is_error else "success")
                if isinstance(result, asyncio.CancelledError):
                    raise result
                if isinstance(result, BaseException):
                    reason = _infra_error(result)
                    logger.error("tool infrastructure failure (%s)", reason)
                    failure = failure or reason
                    result = ToolResultBlock(call.id, 'tool infrastructure error', is_error=True)
                messages.append({'role': 'tool', 'tool_call_id': call.id, 'blocks': [result]})
            # Keep the user-role observation for renderers that require a user-ending prompt.
            messages.append({'role': 'user', 'content': self._observation_prefix})
            return EnvStep(
                tuple(messages),
                user_query=False,
                done=failure is not None,
                status=RolloutStatus.ERROR_INFRA if failure is not None else None,
                infra_error=failure,
            )

        try:
            call = json.loads(assistant_message.get("content", ""))
        except (json.JSONDecodeError, TypeError):
            self._event("parse")
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
        if not isinstance(call, Mapping):
            self._event("schema")
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
        arguments = call.get("arguments")
        if call.get("name") != self._tool_name or not isinstance(arguments, Mapping):
            self._event("schema")
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)

        try:
            with phase("tool.call", tool=self._tool_name, tool_calls=1):
                result = self._tool_fn(arguments)
                if inspect.isawaitable(result):
                    result = await asyncio.wait_for(result, self._timeout)
        except ToolCallError as exc:
            self._event("failure")
            # The model's arguments were rejected by the tool: a model-negative
            # parse signal, not an infrastructure failure.
            if self._tool_factory is not None:
                self._recovery_pending = True
                observation = {
                    "role": "user",
                    "content": f"{self._observation_prefix} {exc}",
                }
                return EnvStep(messages=(observation,), user_query=False)
            return EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
        except Exception:
            self._event("failure")
            raise
        self._event("success")
        self._recovery_pending = False
        observation = {
            "role": "user",
            "content": f"{self._observation_prefix} {result}",
        }
        return EnvStep(messages=(observation,), user_query=False)

    async def _call(self, call: ToolUseBlock) -> ToolResultBlock:
        async def invoke():
            if call.name != self._tool_name or not isinstance(call.input, Mapping):
                raise ToolCallError('invalid tool or arguments')
            if inspect.iscoroutinefunction(self._tool_fn):
                return await self._tool_fn(call.input)
            value = await asyncio.get_running_loop().run_in_executor(self._pool, self._tool_fn, call.input)
            return await value if inspect.isawaitable(value) else value

        async with self._slots:
            with phase('tool.call', tool=self._tool_name, tool_calls=1):
                try:
                    text = await asyncio.wait_for(invoke(), self._timeout)
                except ToolCallError as exc:
                    return ToolResultBlock(call.id, str(exc), is_error=True)
                except TimeoutError:
                    return ToolResultBlock(call.id, 'tool timed out', is_error=True)
                if not isinstance(text, str):
                    raise TypeError('tool must return text')
                return ToolResultBlock(call.id, text)

    async def close(self) -> None:
        self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)


@dataclass(frozen=True, slots=True)
class MessageRollout(Rollout):
    """Carry explicit version admission across the rollout-to-trainer boundary."""

    partial_rollout: agent_config.PartialRolloutConfig = agent_config.PartialRolloutConfig()


def _continuation_policy(
    policy: HistoryPolicy | None, messages: tuple[Message, ...], sampled_turns: int,
) -> HistoryPolicy | None:
    """Freeze the SFT history boundary until a real user query arrives."""
    if policy is None or policy.keep_last_n is None:
        return policy
    # The renderer counts assistant messages backwards. Within this query
    # each tool call adds one assistant without advancing the history cutoff.
    if sum(m.get("role") == "assistant" for m in messages) <= policy.keep_last_n:
        return policy
    return msgspec.structs.replace(policy, keep_last_n=policy.keep_last_n + sampled_turns)


def _verify_query_rewrite(
    renderer: Any,
    bridge: Any,
    messages: tuple[Message, ...],
    observations: tuple[Message, ...],
    parent: tuple[int, ...],
    policy: HistoryPolicy | None,
    sampled_turns: int,
) -> None:
    """Reject prefix drift that also occurs without a change of query."""
    proof = getattr(bridge, "history_rewrite", None)
    if (
        policy is None or proof is None or proof.policy != policy
        or bridge.prompt is None or bridge.prefix_len != 0
    ):
        raise ValueError("unverified history rewrite")
    # Only the divergent path needs this extra render. Treating the new inputs
    # as observations must keep the original sampled tokens byte-for-byte.
    continued = (
        *messages[:-len(observations)],
        *({**m, "user_query": False} if m.get("role") == "user" else m for m in observations),
    )
    pinned = _continuation_policy(policy, continued, sampled_turns)
    check_ids = renderer.render(continued, history_policy=pinned).token_ids
    if tuple(check_ids[:len(parent)]) != parent:
        raise ValueError("history rewrite does not reproduce the sampled parent")
    proof.validate_for(parent, bridge.prompt.token_ids)


def _has_image_blocks(messages: Sequence[Mapping[str, Any]]) -> bool:
    for message in messages:
        blocks = message.get('blocks') or message.get('content')
        if isinstance(blocks, (list, tuple)) and any(
            isinstance(block, Mapping) and block.get('type') == 'image' for block in blocks
        ):
            return True
    return False


def _terminal_rollout(
    sample: Sample,
    policy_version: int,
    status: RolloutStatus,
    turns: Sequence[Turn],
    *,
    infra_error: str | None = None,
) -> Rollout:
    return Rollout(
        sample_id=sample.sample_id,
        policy_version=policy_version,
        status=status,
        turns=tuple(turns),
        infra_error=infra_error,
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
    config: env_config.MessageRolloutConfig,
    prompt_token_ids: tuple[int, ...] | None = None,
    max_prompt_tokens: int | None = None,
    images: tuple = (),
    summarize: Summarizer | None = None,
) -> Rollout:
    """Run at most ``config.max_turns`` assistant turns while preserving sampled token history.

    Generation and environment work share ``timeout_seconds``; reward evaluation
    follows the existing function-environment convention and runs outside that
    budget. Rubric exceptions and external cancellation propagate unchanged.
    Detector stops use their fixed reward without invoking task scorers.
    Infrastructure, unknown and prompt-budget failures carry no reward.
    """

    from titaninfra.rl.environments.actor import VectorActorMessageEnv

    vector_session = isinstance(environment, VectorActorMessageEnv)
    base_images = getattr(renderer, "uses_base_images", False) is True
    ledger = None
    boundary = None
    previous = ()
    if config.turn_ledger:
        from titaninfra.rl.agent.ledger import TurnLedger

        ledger = TurnLedger(config.turn_ledger)
        ledger.plan(request_id_prefix, sample.sample_id, policy_version,
                    latest_only=config.partial_rollout.mixed_version_policy == 'latest_only')
        cached, previous, boundary, version = ledger.read(request_id_prefix)
        if cached or version != policy_version:
            await environment.close()
            if version != policy_version:
                ledger.exclude(request_id_prefix, 'policy version changed')
                return _infra_failure(sample, policy_version, "turn ledger policy version changed")
            if cached.status is RolloutStatus.REPETITION:
                detector = config.repetition_detection
                if (
                    detector is None
                    or not cached.turns
                    or _status_for_completion(cached.turns[-1].completion, detector) is not RolloutStatus.REPETITION
                    or cached.reward != _repetition_reward(detector)
                ):
                    raise ValueError("cached repetition evidence disagrees with rollout.repetition_detection")
            if config.partial_rollout.mixed_version_policy == 'latest_only' and cached.status.is_trainable:
                return MessageRollout(cached.sample_id, version, cached.status, cached.turns, cached.reward,
                                      partial_rollout=config.partial_rollout)
            return cached

    user_start = 0
    tool_events: tuple[str, ...] = ()

    async def interact() -> Rollout:
        nonlocal user_start, tool_events
        if not isinstance(request_id_prefix, str) or not request_id_prefix:
            raise ValueError("request_id_prefix must be a nonempty string")
        if ledger and not boundary:
            ledger.claim(request_id_prefix, 0, f'{request_id_prefix}-turn-0')
        if boundary:
            resume = getattr(environment, 'resume_turn', None)
            if resume is None:
                ledger.exclude(request_id_prefix, 'environment cannot restore without replay')
                return _infra_failure(sample, policy_version, "environment cannot restore without replay")
            messages = tuple(boundary['messages'])
            await resume(sample, messages, len(previous))
            if isinstance(environment, LocalToolEnv):
                environment._restore_tool_correction(boundary.get('tool_correction_pending', False))
            prompt_ids = tuple(boundary['prompt_ids'])
            prompt_images = boundary.get('images', ())
        else:
            with phase("env.init"):
                initialized = await environment.init(sample)
            if not isinstance(initialized, EnvInit):
                raise TypeError("environment.init must return EnvInit")
            messages = initialized.messages
            prompt_images = images
            if base_images:
                rendered = renderer.render(messages, history_policy=config.history_policy)
                prompt_ids = rendered.token_ids
                prompt_images = rendered.multimodal
                if (
                    not prompt_images
                    or len(prompt_images) != 1
                    or prompt_images[0].family != "inkling2_loop"
                    or (prompt_token_ids is not None and tuple(prompt_token_ids) != prompt_ids)
                    or (images and tuple(images) != prompt_images)
                ):
                    raise ValueError("Mini Base image or prompt differs from the group input")
            elif (
                (images or _has_image_blocks(messages))
                and getattr(renderer, 'family', None) == 'kimi_vl'
                and hasattr(renderer, 'render')
            ):
                rendered = renderer.render(
                    messages, history=None,
                    **({"history_policy": config.history_policy} if config.history_policy is not None else {}),
                )
                prompt_ids = rendered.token_ids
                prompt_images = getattr(rendered, 'multimodal', None) or ()
            elif prompt_token_ids is not None:
                prompt_ids = tuple(prompt_token_ids)
            else:
                prompt_ids = renderer.render_prompt(
                    messages,
                    **({"history_policy": config.history_policy} if config.history_policy is not None else {}),
                )
            if prompt_images and config.compaction:
                raise ValueError('image inputs conflict with compaction')
        for token_id in prompt_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError(
                    f"prompt_token_ids must contain integers, got {token_id!r}"
                )
        if not previous and max_prompt_tokens is not None and len(prompt_ids) > max_prompt_tokens:
            return _terminal_rollout(sample, policy_version, RolloutStatus.FIRST_PROMPT_TOO_LONG, ())
        prefix_len: int | None = None
        bridge_action: BridgeAction | None = None
        turns: list[Turn] = []
        starts: list[int] = []
        history = None
        event = None
        history_rewrite = None
        epoch = 0
        salt = None
        budget = config.compaction
        policy = budget.policy if isinstance(budget, agent_config.CompactionConfig) and budget.policy.enabled else None
        if policy and summarize is not None:
            raise ValueError("policy compaction conflicts with a supplied summarizer")
        if summarize is not None and budget is None:
            raise ValueError("summarize requires compaction")
        if budget is not None:
            if not getattr(renderer, "family", None):
                raise ValueError("compaction requires a family renderer")
            if summarize is None and policy is None:
                require_history(renderer.family, HistoryPolicy(keep_last_n=1), set())
            else:
                summary_style(renderer.family)

        if boundary:
            turns.extend(previous)
            starts = boundary['starts']
            # New ledgers persist this cursor explicitly. Older sidecars can
            # recover it from the last completed turn without a schema change.
            user_start = boundary.get('query_start', previous[-1].query_start if previous else 0) or 0
            prefix_len, bridge_action = boundary['prefix_len'], BridgeAction(boundary['bridge_action'])
            history, event = boundary['history'], boundary['event']
            history_rewrite = boundary.get('history_rewrite')
            epoch, salt = boundary['epoch'], boundary['salt']
        for turn_index in range(len(previous), config.max_turns):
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

            key = f'{request_id_prefix}-turn-{turn_index}'
            if ledger and turn_index:
                ledger.claim(request_id_prefix, turn_index, key)
            completion = await generate_ids_fn(
                key,
                prompt_ids,
                **({"cache_salt": salt} if salt else {}),
                **({"images": prompt_images} if prompt_images else {}),
            )
            if not isinstance(completion, Completion):
                raise TypeError("generate_ids_fn must return Completion")
            if ledger and completion.request_id != key:
                raise ValueError('completion does not match turn idempotency key')
            if event and (completion.cached_tokens or completion.cache_salt not in (None, salt)):
                raise ValueError('compaction cache boundary violated')
            if config.partial_rollout.mixed_version_policy == "latest_only":
                try:
                    validate_completion_versions(completion)
                except ValueError as exc:
                    raise RolloutPolicyError(str(exc)) from exc
                if completion.policy_version > policy_version:
                    raise RolloutPolicyError("completion exceeds rollout policy_version")
            elif completion.policy_version != policy_version:
                if config.partial_rollout.mixed_version_policy == "audit":
                    counts = version_counts((*turns, Turn(completion)), config.partial_rollout)
                    logger.error("agent/1 request=%s sampled_tokens_by_version=%s", request_id_prefix, counts)
                raise RolloutPolicyError(
                    "policy_version mismatch: requested "
                    f"{policy_version}, completion has {completion.policy_version}"
                )
            turns.append(
                Turn(
                    completion=completion,
                    query_start=user_start,
                    prompt_token_ids=prompt_ids,
                    prompt_prefix_len=prefix_len,
                    bridge_action=bridge_action,
                    compaction_event=event,
                    history_rewrite=history_rewrite,
                    images=prompt_images,
                )
            )
            status = _status_for_completion(completion, config.repetition_detection)
            if status is not RolloutStatus.COMPLETED:
                return _terminal_rollout(
                    sample, policy_version, status, turns,
                    infra_error=(
                        "invalid generation finish or stop reason" if status is RolloutStatus.ERROR_INFRA else None
                    ),
                )

            parsed = renderer.parse_completion(
                completion.token_ids,
                completion.finish_reason,
            )
            assistant_message = {
                "role": "assistant",
                "content": parsed.content,
            }
            # The rubric consumes the stored completion, while the environment consumes the parsed answer.
            if base_images and (
                parsed.stop_token_id is None
                or completion.stop_reason not in (None, parsed.stop_token_id)
                or completion.message != assistant_message
            ):
                raise ValueError("Mini Base generation and final-answer evidence disagree")
            blocks = getattr(getattr(parsed, 'message', None), 'blocks', ())
            if any(isinstance(b, (ActionBlock, ToolUseBlock)) for b in blocks):
                assistant_message['blocks'] = list(blocks)
            try:
                with phase("env.step", turn_index=turn_index):
                    step = await environment.step(assistant_message)
            except ValueError as exc:
                reason = f"environment transition failed ({_infra_error(exc)})"
                logger.error("%s for sample %s", reason, sample.sample_id)
                return _terminal_rollout(
                    sample, policy_version, RolloutStatus.ERROR_INFRA, turns, infra_error=reason,
                )
            if not isinstance(step, EnvStep):
                raise TypeError("environment.step must return EnvStep")
            if step.tool_event is not None:
                tool_events += (step.tool_event,)
            if budget is not None:
                starts.append(len(messages))
            observations, new_query = _step_messages(step)
            sampled_turns = len(turns) - user_start
            if new_query:
                user_start = len(turns)
            messages = (*messages, assistant_message, *observations)
            if step.done:
                return _terminal_rollout(
                    sample,
                    policy_version,
                    step.status or RolloutStatus.COMPLETED,
                    turns,
                    infra_error=step.infra_error,
                )
            if turn_index + 1 >= config.max_turns:
                return _terminal_rollout(
                    sample,
                    policy_version,
                    RolloutStatus.TRUNCATED_MAX_TURNS,
                    turns,
                )

            try:
                bridge_policy = config.history_policy if history is None else None
                rewrite_allowed = new_query and bridge_policy is not None
                if not new_query:
                    bridge_policy = _continuation_policy(bridge_policy, messages, sampled_turns)
                bridged = renderer.bridge(
                    prompt_ids,
                    completion.token_ids,
                    messages,
                    allow_full_render=rewrite_allowed,
                    **({"previous_images": prompt_images} if prompt_images else {}),
                    **({"history": history} if history else {}),
                    **({"history_policy": bridge_policy} if bridge_policy is not None else {}),
                )
                if bridged.action is BridgeAction.FULL_RENDER:
                    _verify_query_rewrite(
                        renderer, bridged, messages, observations,
                        (*prompt_ids, *completion.token_ids), bridge_policy if rewrite_allowed else None,
                        sampled_turns,
                    )
            except ValueError as exc:
                reason = f"invalid next-turn prompt ({_infra_error(exc)})"
                logger.error("%s for sample %s", reason, sample.sample_id)
                return _terminal_rollout(
                    sample, policy_version, RolloutStatus.ERROR_INFRA, turns, infra_error=reason,
                )
            if bridged.action not in (BridgeAction.EXTEND, BridgeAction.FULL_RENDER):
                return _terminal_rollout(
                    sample, policy_version, RolloutStatus.ERROR_INFRA, turns,
                    infra_error="next-turn prompt did not extend the previous prompt",
                )
            if bridged.prompt is None:
                raise RuntimeError("accepted bridge returned no prompt")
            prompt_images = getattr(bridged.prompt, 'multimodal', None) or ()
            if prompt_images and budget:
                raise ValueError('image inputs conflict with compaction')
            prompt_ids = bridged.prompt.token_ids
            prefix_len = bridged.prefix_len
            bridge_action = bridged.action
            event = None
            history_rewrite = getattr(bridged, 'history_rewrite', None)
            if budget is not None and len(prompt_ids) > budget.trigger_tokens:
                result = None
                if epoch < budget.max_compactions and policy:
                    result = await compact_with_policy(
                        renderer, messages, tuple(starts), prompt_ids, budget, previous=history,
                        generate=generate_ids_fn, request_id=f"{request_id_prefix}-summary-{epoch}",
                        policy_version=policy_version, context_limit=config.max_context_tokens,
                    )
                elif epoch < budget.max_compactions:
                    result = compact(
                        renderer, messages, tuple(starts), prompt_ids, budget.trigger_tokens,
                        previous=history, summarize=summarize,
                    )
                if result is None:
                    return _terminal_rollout(
                        sample, policy_version, RolloutStatus.TRUNCATED_PROMPT_TOO_LONG, turns
                    )
                history, event = result
                history_rewrite = None
                prompt_ids = event.after_tokens
                prefix_len = 0
                bridge_action = BridgeAction.FULL_RENDER
                epoch += 1
                salt = f"rl:{request_id_prefix}:v{policy_version}:seg-{epoch}"
            if ledger:
                next_boundary = dict(
                    messages=messages, starts=starts, prompt_ids=prompt_ids, images=prompt_images,
                    query_start=user_start,
                    prefix_len=prefix_len,
                    bridge_action=bridge_action, history=history, event=event,
                    history_rewrite=history_rewrite, epoch=epoch, salt=salt,
                )
                if isinstance(environment, LocalToolEnv):
                    next_boundary['tool_correction_pending'] = environment._recovery_pending
                ledger.commit(request_id_prefix, turns[-1], boundary=next_boundary)

        raise AssertionError("message rollout exhausted without a terminal state")

    async def execute() -> Rollout:
        try:
            result = await interact()
            if tool_events:
                result = dataclasses.replace(result, tool_events=tool_events)
            if result.status is RolloutStatus.REPETITION:
                assert config.repetition_detection is not None
                return dataclasses.replace(result, reward=_repetition_reward(config.repetition_detection))
            if not result.status.is_trainable:
                return result
            if not vector_session and config.require_session_score and result.is_truncated:
                # The final sampled turn may never have reached the private verifier.
                return result
            if vector_session and result.status not in (RolloutStatus.COMPLETED, RolloutStatus.TRUNCATED_MAX_TURNS):
                # An unexecuted action (including a length finish) cannot
                # validate against the simulator's count of physical steps.
                return result
            hook = getattr(environment, 'score_session', None)
            receipt = await hook(request_id_prefix, policy_version) if hook else None
            if receipt is None and not config.require_session_score:
                return result
            if (
                not isinstance(receipt, SessionScore)
                or receipt.session_id != request_id_prefix
                or receipt.sample_id != sample.sample_id
                or type(receipt.policy_version) is not int or receipt.policy_version != policy_version
                or type(receipt.turn_count) is not int or receipt.turn_count != len(result.turns)
                or not isinstance(receipt.state_digest, str) or not receipt.state_digest.strip()
                or type(receipt.score) not in (int, float) or not math.isfinite(receipt.score)
            ):
                logger.error('invalid session score for %s', request_id_prefix)
                return dataclasses.replace(
                    result, status=RolloutStatus.ERROR_INFRA, infra_error="invalid session score receipt",
                )
            return dataclasses.replace(result, environment_score=receipt, reward=RubricOutput(receipt.score))
        finally:
            with phase("env.close"):
                await environment.close()

    inner_timeout = False

    async def execute_identified():
        nonlocal inner_timeout
        try:
            return await execute()
        except TimeoutError:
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
    except TimeoutError:
        observe_event(event="environment", timeout_count=1,
                      timeout_scope="inner_operation" if inner_timeout else "message_rollout_budget",
                      elapsed_seconds=time.monotonic() - started, status="timeout", unsynchronized=True)
        if ledger:
            ledger.exclude(request_id_prefix, 'timeout')
        scope = "inner operation" if inner_timeout else "message rollout budget"
        return _infra_failure(sample, policy_version, f"TimeoutError ({scope})")
    except (ValueError, sqlite3.Error):
        raise
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        reason = _infra_error(exc)
        logger.error("message rollout infrastructure failure for sample %s (%s)", sample.sample_id, reason)
        if ledger:
            ledger.exclude(request_id_prefix, reason)
        return _infra_failure(sample, policy_version, reason)

    if vector_session and rollout.environment_score is None:
        # Never fall back to a rubric for a rejected, unexecuted action.
        return rollout
    if ledger and not rollout.status.is_trainable:
        ledger.exclude(request_id_prefix, rollout.status.value, rollout.status)
        return rollout
    if rollout.turns and config.partial_rollout.mixed_version_policy == "latest_only":
        try:
            require_current_turn(rollout.turns[-1].completion, policy_version)
        except ValueError as exc:
            raise RolloutPolicyError(str(exc)) from exc
        rollout = MessageRollout(
            rollout.sample_id, policy_version, rollout.status, rollout.turns, rollout.reward,
            environment_score=rollout.environment_score,
            tool_events=rollout.tool_events,
            infra_error=rollout.infra_error,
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
        and not config.require_session_score
        and rollout.status is not RolloutStatus.REPETITION
        and not (base_images and rollout.is_truncated)
        and rollout.environment_score is None
        and rollout.turns
        and rollout.status.is_trainable
    ):
        with phase("reward"):
            value = reward_fn(sample, rollout.turns[-1].completion)
            if inspect.isawaitable(value):
                value = await value
            # Preserve raw scores for audit. A final-answer rubric may abstain on a cutoff.
            if value is not None or not rollout.is_truncated:
                rollout = dataclasses.replace(rollout, reward=_coerce_reward(value))
    from titaninfra.rl.message_mask import apply_message_mask

    rollout = apply_message_mask(rollout, renderer, config.message_mask)
    if ledger:
        ledger.commit(request_id_prefix, rollout.turns[-1], status=rollout.status, reward=rollout.reward)
    return rollout
