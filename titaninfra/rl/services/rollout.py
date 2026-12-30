"""Group rollout service for the synchronous Monarch RL MVP (P2 Task 3 seam).

:class:`RolloutService` drives the environment rollout for one GRPO group:
exactly ``group_size`` siblings of the same sample under one policy
version. The default path uses the existing single-turn function
environment (``titaninfra.rl.environments.function.run_function_rollout``);
a keyword-only ``environment_factory`` switches each sibling onto the
bounded multi-turn message environment (``run_message_rollout``) with a
fresh ``MessageEnv`` per sibling.
``max_concurrent_rollouts`` bounds intra-group
parallelism: ``None`` (or ``1``) keeps the original serial execution in
index order; a positive integer ``N`` fans the siblings out as async tasks
with at most ``N`` of them in flight at any moment (a plain per-group
semaphore -- no queue, no retry). Request ids are allocated in sibling
order before the sibling tasks are created, and ``group.rollouts`` keeps
sibling order no matter the completion order. Every sibling:

* renders the prompt once per group through ``renderer.render_prompt`` and
  hands those exact ids to ``generator.generate(request_id, token_ids)``;
  the same ids are stored verbatim on ``Turn.prompt_token_ids`` via the
  function environment's optional ``prompt_token_ids`` carrier -- message
  text is never re-tokenized on this path;
* keeps the completion object returned by the generator untouched
  (original sampled ``token_ids`` / ``behavior_logprobs``), with the
  group-wide ``policy_version`` stamped on the rollout;
* evaluates the injected ``reward_fn`` independently against that
  original completion; rubric exceptions propagate to the caller.

A keyword-only ``group_reward_fn`` adds post-group scoring: after every
sibling resolved — on the serial and the parallel path alike — it is
called once on the nonempty subset selected by ``is_group_candidate``.
This excludes truncated trajectories and detector-owned repetitions.
Outputs replace only the corresponding rewards in sibling order. Scorer
exceptions propagate like rubric exceptions, and the pre-generation
``FIRST_PROMPT_TOO_LONG`` rejection never calls it.

If any sibling fails -- a rubric exception, a fail-loud policy-version
mismatch or an external ``asyncio.CancelledError`` -- every inflight
sibling task is cancelled and awaited before the original exception
propagates out of :meth:`run_group`; failures are never rewritten into a
rollout status and cleanup never relies on event-loop teardown. A
completion whose ``policy_version`` differs from the requested one fails
loud with ``ValueError`` instead of being silently scored. Invalid
``group_size`` (zero, negative, non-integer) raises ``ValueError`` before
any generator call, as does an invalid ``max_concurrent_rollouts``
(non-``None``, non-positive-integer) at construction time.

Sticky session leases: when the generator exposes the local lease seam
(``active_session_leases`` / ``release_session``, e.g. the rollout-side
generator client over a ``GeneratorPool``), :meth:`run_group` refuses to
start a group while a previous group left leases behind -- the leak check
runs before rendering and before any generator call, raising
``RuntimeError`` naming the stale sessions. Every sibling that actually
starts releases its session lease exactly once in a ``finally`` on every
exit path -- success, policy-version mismatch, rubric or environment
failure, timeout and external cancellation alike; the release is
synchronous, local and never awaited. The pre-generation
``FIRST_PROMPT_TOO_LONG`` rejection starts no sibling and therefore never
acquires or releases a lease, and a configured ``group_reward_fn`` runs
only after every sibling's lease was released. Generators without the
lease seam (raw test fakes) are used exactly as before.

``max_prompt_tokens`` (keyword-only) is a real preflight budget: after the
one render per group, a prompt longer than the budget rejects the whole
group before any generator call -- every sibling comes back as a
``RolloutStatus.FIRST_PROMPT_TOO_LONG`` rollout with no turns and no
reward, so the sample is visibly excluded instead of being silently
dropped after generation, and no request id is allocated on this path.
``None`` (the default) keeps generation unconstrained.

Lifecycle: :meth:`close` is idempotent and terminal -- afterwards
:meth:`run_group` refuses with ``RuntimeError``. The latch covers this
worker only: the generator is shared infrastructure owned by the
GeneratorActor and is deliberately NOT closed here. This module contains
no Monarch, vLLM, TorchStore, torch or external-RL-framework imports.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import re
import time
from typing import Any

from titaninfra.config import (
    FunctionEnvConfig,
    MessageEnvironmentConfig,
    MessageMaskConfig,
    MessageRolloutConfig,
    RepetitionDetectionConfig,
    VectorEnvironmentConfig,
)
from titaninfra.config.task_pair import GEOMETRY_BASE_DATASET_PATH
from titaninfra.monitoring.resources import observed
from titaninfra.rl.environments.actor import VectorActorMessageEnv
from titaninfra.rl.environments.function import run_function_rollout
from titaninfra.rl.environments.message import run_message_rollout
from titaninfra.rl.errors import RolloutPolicyError
from titaninfra.rl.rubrics.composed import GroupRewardCallable, is_group_candidate, is_scoreable
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus

__all__ = ["RolloutService", "evaluation_request_id"]

logger = logging.getLogger(__name__)


def training_request_id(
    group_id: str, index: int, siblings: int, *, prompts: int | None, workers: int
) -> str:
    """Reconstruct worker ordinals from fixed widths or absolute stream positions."""
    match = re.fullmatch(r"g([1-9][0-9]*)-([0-9]+)", group_id)
    if match is None:
        raise ValueError("expected a controller training group")
    serial, position = map(int, match.groups())
    if workers < 1 or (prompts is not None and position >= prompts) or not 0 <= index < siblings:
        raise ValueError("invalid training slot or worker count")
    earlier_groups = position // workers
    if prompts is not None:
        worker = position % workers
        earlier_groups += (serial - 1) * len(range(worker, prompts, workers))
    return f"{group_id}-{index}-{earlier_groups * siblings + index + 1}"


def evaluation_request_id(seed: int, sample_id: str, sibling_index: int) -> str:
    key = json.dumps([seed, sample_id, sibling_index], separators=(",", ":"))
    return f"eval-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:24]}"


class RolloutService:
    """Group rollout over an injected renderer and generator.

    The renderer supplies the prompt token ids; the generator (normally a
    ``GeneratorService`` owned by the GeneratorActor) samples completions
    under the committed policy version. ``rollout_fn`` and ``reward_fn``
    follow the function environment's contracts; both may be ``None`` to
    fall back to the environment's single-turn defaults.
    ``max_concurrent_rollouts`` selects serial (``None`` or ``1``) or
    bounded-parallel (positive integer) sibling execution within one
    group; either way request ids are handed out in sibling order before
    the sibling tasks exist. Keyword-only ``max_prompt_tokens`` bounds the
    rendered prompt length: when set, a prompt over budget rejects the
    whole group before generation (every sibling reported as
    ``RolloutStatus.FIRST_PROMPT_TOO_LONG``, no reward, no request ids);
    ``None`` keeps generation unconstrained. Keyword-only
    ``environment_factory`` selects the message environment: each sibling
    invokes the factory once for a fresh ``MessageEnv`` and runs
    ``run_message_rollout`` under the sibling's own request-id prefix (turn
    ids append ``-turn-{i}``), sharing the group's one rendered initial
    prompt while the per-sibling environments may diverge afterwards.
    ``environment_factory=None`` (the default) keeps the legacy
    single-turn function environment path, which requires a
    ``FunctionEnvConfig``; the message branch requires a
    :class:`~titaninfra.config.MessageEnvironmentConfig` and never reads
    ``rollout_fn``. When the factory-produced environment exposes an
    optional ``bind_session`` hook (the actor-backed
    :class:`~titaninfra.rl.environments.actor.ActorMessageEnv`), it is
    invoked once with the sibling root request id immediately after the
    factory returns, before ``run_message_rollout`` initializes the
    environment; environments without the hook are used exactly as before.
    Keyword-only ``group_reward_fn`` (default ``None``) is
    called at most once per group — after all siblings resolved, in sibling
    order, and only for eligible group candidates. Its outputs replace
    the rewards in those slots. The
    ``FIRST_PROMPT_TOO_LONG`` pre-generation rejection never calls it.
    When the generator exposes the sticky-lease seam, a group is rejected
    up front only while session leases no live sibling of this service
    owns are still active (concurrent groups sharing the service stay
    legal), and every started sibling's lease is released in a ``finally``
    on every exit.
    """

    def __init__(
        self,
        renderer: Any,
        generator: Any,
        rollout_fn: Any | None = None,
        reward_fn: Any | None = None,
        config: FunctionEnvConfig | None = None,
        max_concurrent_rollouts: int | None = None,
        *,
        max_prompt_tokens: int | None = None,
        block_metrics: bool = False,
        log_sessions: bool = True,
        message_mask: MessageMaskConfig | None = None,
        repetition_detection: RepetitionDetectionConfig | None = None,
        request_topology: tuple[int | None, int] | None = None,
        environment_factory: Any | None = None,
        group_reward_fn: GroupRewardCallable | None = None,
    ) -> None:
        self._block_metrics = block_metrics
        self._log_sessions = log_sessions
        self._message_mask = message_mask
        self._repetition_detection = repetition_detection
        self._renderer = renderer
        self._generator = generator
        self._rollout_fn = rollout_fn
        self._reward_fn = reward_fn
        self._config = config if config is not None else FunctionEnvConfig()
        self._max_concurrent_rollouts = self._validate_max_concurrent_rollouts(max_concurrent_rollouts)
        self._max_prompt_tokens = self._validate_max_prompt_tokens(max_prompt_tokens)
        if environment_factory is not None and not isinstance(self._config, MessageEnvironmentConfig):
            raise ValueError(
                "config must be a MessageEnvironmentConfig when environment_factory "
                f"is set, got {type(self._config).__name__}"
            )
        self._environment_factory = environment_factory
        self._group_reward_fn = group_reward_fn
        self._closed = False
        self._request_topology = request_topology
        self._mini_base_images = (
            isinstance(self._config, MessageEnvironmentConfig) and self._config.dataset == GEOMETRY_BASE_DATASET_PATH
        )
        if self._mini_base_images and request_topology is not None and request_topology[0] is not None:
            # Both Mini Base learners number the fixed screen as one global
            # sequence. Only request IDs (and their seeds) use this logical
            # worker count. Actor concurrency and replica leases stay local.
            self._request_topology = (request_topology[0], 1)
        self._request_serial = 0
        self._inflight_request_ids: set[str] = set()

    @observed("rollout.group")
    async def run_group(
        self,
        sample: Any,
        group_id: str,
        group_size: int,
        policy_version: int,
        *,
        request_seed: int | None = None,
    ) -> RolloutGroup:
        """Run ``group_size`` siblings for ``sample`` and return the group.

        Serial when ``max_concurrent_rollouts`` is ``None`` or ``1``;
        otherwise the siblings fan out as tasks with at most that many in
        flight. Request ids are allocated in sibling order before the
        tasks are created on both paths, and the returned group keeps
        sibling order regardless of completion order. When
        ``max_prompt_tokens`` is set and the rendered prompt is longer, the
        whole group is rejected before generation: all siblings come back
        as ``RolloutStatus.FIRST_PROMPT_TOO_LONG`` with empty turns and no
        reward, and no request id is allocated. Once every sibling resolved,
        a configured ``group_reward_fn`` receives the ordered group candidates
        if any remain. Its outputs replace the rewards in those slots. If a sibling
        raises -- a rubric exception, a fail-loud policy-version mismatch --
        or the group is cancelled externally, every inflight sibling task is
        cancelled and awaited before the original exception propagates.
        When the generator exposes the sticky-lease seam, session leases
        that no live in-flight sibling of this service owns reject the
        group with ``RuntimeError`` before rendering or any generator call
        (a concurrent group's live leases are subtracted, so groups sharing
        one service stay legal), and every started sibling releases its
        session lease exactly once in a ``finally`` on every exit path.
        """
        if self._closed:
            raise RuntimeError("rollout service is closed")
        if request_seed is not None and (type(request_seed) is not int or request_seed < 0):
            raise ValueError("request_seed must be a non-negative integer")
        siblings = self._validate_group_size(group_size)
        # Only leases no live sibling of this service owns are stale: a
        # concurrent group's in-flight leases are subtracted, so groups
        # sharing one service stay legal while a genuinely leaked lease
        # (its sibling long gone) still rejects the group before rendering
        # or any generator call. Session keys equal sibling root request
        # ids, so the inflight set subtracts directly.
        active_leases = getattr(self._generator, "active_session_leases", ())
        stale_leases = set(active_leases) - self._inflight_request_ids
        if stale_leases:
            raise RuntimeError(
                f"unreleased generator session leases: {tuple(sorted(stale_leases))!r}"
            )
        # Render once per group: all siblings share the same audited prompt.
        try:
            # Text siblings reuse these token IDs without re-rendering at env.init.
            policy = self._config.history_policy if isinstance(self._config, MessageEnvironmentConfig) else None
            if policy is None:
                rendered = self._renderer.render(sample.messages)
            else:
                rendered = self._renderer.render(sample.messages, history_policy=policy)
        except (TypeError, ValueError) as exc:
            # Only replace plain input errors. Policy and renderer-specific
            # exceptions have their own semantics and constructor contracts.
            if type(exc) not in (TypeError, ValueError):
                raise
            # Renderer diagnostics can include the complete prompt or media.
            raise type(exc)(
                f"rollout group {group_id!r}, sample {sample.sample_id!r}: "
                f"prompt rendering failed ({type(exc).__name__})"
            ) from None
        prompt_ids = rendered.token_ids
        images = getattr(rendered, 'multimodal', None) or ()
        if images and self._environment_factory is None:
            raise ValueError(
                f"rollout group {group_id!r}, sample {sample.sample_id!r}: image inputs require a message environment"
            )
        if self._max_prompt_tokens is not None and len(prompt_ids) > self._max_prompt_tokens:
            # Preflight rejection: the prompt can never fit the budget, so no
            # sibling is generated, scored or assigned a request id. Every
            # sibling is reported as FIRST_PROMPT_TOO_LONG (never trainable,
            # never rewarded) instead of being silently dropped after
            # generation, and the group keeps the full sibling count.
            if self._log_sessions:
                logger.info(
                    "rollout group %s rejected before generation: prompt has %d "
                    "tokens, exceeds max_prompt_tokens=%d (policy_version=%d)",
                    group_id,
                    len(prompt_ids),
                    self._max_prompt_tokens,
                    policy_version,
                )
            rollouts = tuple(
                Rollout(
                    sample_id=sample.sample_id,
                    policy_version=policy_version,
                    status=RolloutStatus.FIRST_PROMPT_TOO_LONG,
                    turns=(),
                    reward=None,
                )
                for _ in range(siblings)
            )
            return RolloutGroup(group_id=group_id, sample_id=sample.sample_id, rollouts=rollouts)
        # Allocate the complete input order before any sibling can await.
        # The vLLM client derives each sampling seed from this logical ID.
        def allocate(index: int) -> str:
            if getattr(self._config, 'turn_ledger', None) and group_id.startswith('g'):
                return f'{group_id}-s{index}'
            if request_seed is not None:
                return evaluation_request_id(request_seed, sample.sample_id, index)
            if self._request_topology is not None and group_id.startswith("g"):
                prompts, workers = self._request_topology
                return training_request_id(group_id, index, siblings, prompts=prompts, workers=workers)
            return self._next_request_id(group_id, index)

        request_ids = tuple(allocate(index) for index in range(siblings))
        if self._inflight_request_ids.intersection(request_ids):
            scope = "evaluation" if request_seed is not None else "training"
            raise RuntimeError(f"{scope} request id already in-flight")
        intervals: list[tuple[float, float]] = []
        rollouts: list[Rollout] = []
        # Keep reset evidence local to this group. Waiting for all resets while
        # holding simulator slots would deadlock groups larger than capacity.
        initial_states: set[str] | None = set() if isinstance(self._config, VectorEnvironmentConfig) else None
        if self._max_concurrent_rollouts == 1:
            for request_id in request_ids:
                rollouts.append(
                    await self._rollout_sibling(
                        sample, request_id, prompt_ids, policy_version, intervals, images, initial_states
                    )
                )
        else:
            semaphore = asyncio.Semaphore(self._max_concurrent_rollouts)

            async def bounded_sibling(request_id: str) -> Rollout:
                async with semaphore:
                    return await self._rollout_sibling(
                        sample, request_id, prompt_ids, policy_version, intervals, images, initial_states
                    )

            tasks = [asyncio.create_task(bounded_sibling(request_id)) for request_id in request_ids]
            try:
                rollouts = list(await asyncio.gather(*tasks))
            except BaseException:
                # Cancel and await every inflight sibling before letting the
                # original exception (rubric error, version mismatch or
                # external cancellation) propagate; cleanup never relies on
                # event-loop teardown.
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        if initial_states is not None:
            prompts = {r.turns[0].prompt_token_ids for r in rollouts if r.turns}
            inconsistent = len(initial_states) > 1 or len(prompts) > 1
            incomplete = any(
                r.status not in (RolloutStatus.COMPLETED, RolloutStatus.TRUNCATED_MAX_TURNS)
                or r.has_length_finish or r.environment_score is None or r.reward is None
                for r in rollouts
            )
            if inconsistent or incomplete:
                # Remove *all* rewards so even a length-filtered subset cannot
                # enter GRPO. A rejected action or budget is model data, not a
                # worker outage. For real outages preserve the first concrete
                # cause instead of inventing an earlier failure on a peer.
                failed = any(r.status is RolloutStatus.ERROR_INFRA for r in rollouts)
                reason = "vector sibling reset mismatch" if inconsistent and not failed else None
                rollouts = [
                    dataclasses.replace(
                        r, environment_score=None, reward=None,
                        status=RolloutStatus.ERROR_INFRA if inconsistent or failed else r.status,
                        infra_error=r.infra_error or reason,
                    )
                    for r in rollouts
                ]
        if self._group_reward_fn is not None and initial_states is None:
            # Preserve infrastructure slots but never rank partial responses
            # or replace a detector's fixed reward.
            indices = [i for i, rollout in enumerate(rollouts) if is_group_candidate(rollout)]
            candidates = tuple(rollouts[i] for i in indices)
            if any(is_scoreable(rollout) for rollout in candidates):
                score_start = time.monotonic()
                outputs = self._group_reward_fn(sample, candidates)
                intervals.append((score_start, time.monotonic()))
                for i, output in zip(indices, outputs, strict=True):
                    rollout = rollouts[i]
                    rollouts[i] = dataclasses.replace(rollout, reward=output if is_scoreable(rollout) else None)
        if isinstance(self._config, MessageEnvironmentConfig) and self._config.compaction:
            for i, rollout in enumerate(rollouts):
                if rollout.reward is None:
                    continue
                breakdown = dict(rollout.reward.breakdown or {})
                if "agent/1" in breakdown:
                    raise ValueError("reserved reward breakdown key agent/1")
                breakdown["agent/1"] = {
                    "segments": [dataclasses.asdict(segment) for segment in rollout.segments],
                    "requests": [
                        {
                            "id": turn.completion.request_id,
                            "salt": turn.completion.cache_salt,
                            "cached_tokens": turn.completion.cached_tokens,
                            "spans": turn.completion.weight_version_spans,
                            "event": dataclasses.asdict(turn.compaction_event) if turn.compaction_event else None,
                        }
                        for turn in rollout.turns
                    ],
                }
                rollouts[i] = dataclasses.replace(
                    rollout, reward=dataclasses.replace(rollout.reward, breakdown=breakdown)
                )
        if self._log_sessions:
            logger.info(
                "rollout group %s finished (%d siblings, policy_version=%d)",
                group_id,
                siblings,
                policy_version,
            )
        return RolloutGroup(group_id=group_id, sample_id=sample.sample_id, rollouts=tuple(rollouts),
                            environment_intervals=tuple(intervals))

    def _next_request_id(self, group_id: str, index: int) -> str:
        self._request_serial += 1
        return f"{group_id}-{index}-{self._request_serial}"

    async def _rollout_sibling(
        self,
        sample: Any,
        request_id: str,
        prompt_ids: tuple[int, ...],
        policy_version: int,
        intervals: list[tuple[float, float]],
        images: tuple = (),
        initial_states: set[str] | None = None,
    ) -> Rollout:
        # Both environment branches share one release path: every sibling
        # that actually started releases its session lease exactly once, on
        # success and on any failure or cancellation alike. The release is
        # synchronous, local and non-throwing by contract, so it is never
        # awaited; generators without the lease seam are left untouched. The
        # inflight marker brackets the whole sibling so the entry guard can
        # tell this service's live leases from genuinely stale ones; the
        # nested finally keeps the discard running even if release raises.
        if request_id in self._inflight_request_ids:
            raise RuntimeError(f"request id {request_id!r} already in-flight")
        self._inflight_request_ids.add(request_id)
        env_start = time.monotonic()

        async def generate(turn_request_id, *args, **kwargs):
            nonlocal env_start
            intervals.append((env_start, time.monotonic()))
            try:
                completion = await self._generator.generate(turn_request_id, *args, **kwargs)
                if isinstance(completion, Completion) and completion.request_id != turn_request_id:
                    raise RolloutPolicyError(
                        f"sample {sample.sample_id!r} completion request mismatch: "
                        f"requested {turn_request_id!r}, received {completion.request_id!r}"
                    )
                if self._mini_base_images:
                    from titaninfra.rl.inkling_base_routes import check_mini_image_capture

                    check_mini_image_capture(completion, prompt_length=len(prompt_ids))
                return completion
            finally:
                env_start = time.monotonic()

        try:
            if self._environment_factory is not None:
                rollout = await self._run_message_sibling(
                    sample, request_id, prompt_ids, policy_version, generate, images, initial_states
                )
            else:
                if images:
                    raise ValueError("image inputs require a message environment")
                rollout = await self._run_function_sibling(sample, request_id, prompt_ids, policy_version, generate)
            if self._block_metrics:
                from titaninfra.rl.diagnostics.blocks import classify

                return classify(rollout, self._renderer)
            return rollout
        finally:
            intervals.append((env_start, time.monotonic()))
            try:
                release = getattr(self._generator, "release_session", None)
                if release is not None:
                    release(request_id)
            finally:
                self._inflight_request_ids.discard(request_id)

    async def _run_function_sibling(
        self,
        sample: Any,
        request_id: str,
        prompt_ids: tuple[int, ...],
        policy_version: int,
        generate: Any,
    ) -> Rollout:
        async def generate_fn(messages: Any) -> Any:
            # The renderer's ids are the only prompt representation on this
            # path; ``messages`` is accepted for the env contract but never
            # re-tokenized.
            return await generate(request_id, prompt_ids)

        from titaninfra.rl.message_mask import apply_message_mask

        rollout = await run_function_rollout(
            sample,
            generate_fn,
            self._rollout_fn,
            self._reward_fn,
            policy_version,
            config=self._config,
            repetition_detection=self._repetition_detection,
            prompt_token_ids=prompt_ids,
        )

        return apply_message_mask(rollout, self._renderer, self._message_mask)

    async def _run_message_sibling(
        self,
        sample: Any,
        request_id: str,
        prompt_ids: tuple[int, ...],
        policy_version: int,
        generate: Any,
        images: tuple = (),
        initial_states: set[str] | None = None,
    ) -> Rollout:
        # The message branch is selected only for a validated
        # MessageEnvironmentConfig (see __init__), so the turn bound, context
        # budget and timeout are present here and forwarded verbatim.
        config = self._config
        assert isinstance(config, MessageEnvironmentConfig)
        environment = self._environment_factory()
        bind = getattr(environment, "bind_session", None)
        if initial_states is not None:
            if not isinstance(environment, VectorActorMessageEnv):
                raise TypeError("a vector recipe requires a VectorActorMessageEnv")
            environment.bind_session(request_id, policy_version, timeout_seconds=config.timeout_seconds)
        elif bind is not None:
            # Actor-backed environments pin the sibling root request id (the
            # remote session key) before init; inline envs have no hook and
            # are used exactly as before.
            bind(request_id)

        async def generate_ids_fn(
            request_id_: str, token_ids: tuple[int, ...], *, max_tokens: int | None = None,
            cache_salt: str | None = None, images: tuple = (),
        ) -> Any:
            return await generate(
                request_id_, tuple(token_ids), **({"max_tokens": max_tokens} if max_tokens is not None else {}),
                **({"cache_salt": cache_salt} if cache_salt else {}),
                **({"images": images} if images else {}),
            )

        from titaninfra.rl.environments.message import LocalToolEnv

        if self._block_metrics and isinstance(environment, LocalToolEnv):
            environment.tool_events = []
        result = await run_message_rollout(
            sample,
            environment=environment,
            renderer=self._renderer,
            generate_ids_fn=generate_ids_fn,
            reward_fn=self._reward_fn,
            request_id_prefix=request_id,
            policy_version=policy_version,
            config=MessageRolloutConfig(
                message_mask=self._message_mask,
                history_policy=config.history_policy,
                repetition_detection=self._repetition_detection,
                max_turns=config.max_turns,
                require_session_score=config.require_session_score,
                timeout_seconds=config.timeout_seconds,
                max_context_tokens=config.max_context_tokens,
                compaction=config.compaction,
                partial_rollout=config.partial_rollout,
                turn_ledger=config.turn_ledger if request_id.startswith('g') else None,
            ),
            # Vector reset adds the first observation after the group prompt was rendered.
            prompt_token_ids=None if initial_states is not None else prompt_ids,
            images=images,
            max_prompt_tokens=self._max_prompt_tokens if initial_states is not None else None,
        )
        if (
            initial_states is not None
            and isinstance(environment, VectorActorMessageEnv)
            and environment.initial_state_digest is not None
        ):
            initial_states.add(environment.initial_state_digest)

        if self._block_metrics and isinstance(environment, LocalToolEnv):
            return dataclasses.replace(result, tool_events=tuple(environment.tool_events))
        return result

    async def close(self) -> None:
        """Idempotent terminal latch on this worker only.

        Performs no generator calls: the generator is shared infrastructure
        owned by the GeneratorActor, whose lifecycle outlives any single
        rollout worker.
        """
        self._closed = True

    @staticmethod
    def _validate_group_size(group_size: Any) -> int:
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
            raise ValueError(f"group_size must be a positive integer, got {group_size!r}")
        return group_size

    @staticmethod
    def _validate_max_concurrent_rollouts(value: Any) -> int:
        """Normalize ``max_concurrent_rollouts``: ``None`` keeps 1-way serial."""
        if value is None:
            return 1
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                "max_concurrent_rollouts must be a positive integer or None, " f"got {value!r}"
            )
        return value

    @staticmethod
    def _validate_max_prompt_tokens(value: Any) -> int | None:
        """Normalize ``max_prompt_tokens``: ``None`` keeps generation unconstrained."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                "max_prompt_tokens must be a positive integer or None, " f"got {value!r}"
            )
        return value
