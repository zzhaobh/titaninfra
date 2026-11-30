"""Group rollout service for the synchronous Monarch RL MVP (P2 Task 3 seam).

:class:`RolloutService` drives the existing single-turn function
environment (``titaninfra.rl.environments.function.run_function_rollout``)
for one GRPO group: exactly ``group_size`` siblings of the same sample
under one policy version. ``max_concurrent_rollouts`` bounds intra-group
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
import logging
from typing import Any

from titaninfra.rl.environments.function import FunctionEnvConfig, run_function_rollout
from titaninfra.rl.types import Rollout, RolloutGroup, RolloutStatus

__all__ = ["RolloutService"]

logger = logging.getLogger(__name__)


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
    ``None`` keeps generation unconstrained.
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
    ) -> None:
        self._renderer = renderer
        self._generator = generator
        self._rollout_fn = rollout_fn
        self._reward_fn = reward_fn
        self._config = config if config is not None else FunctionEnvConfig()
        self._max_concurrent_rollouts = self._validate_max_concurrent_rollouts(max_concurrent_rollouts)
        self._max_prompt_tokens = self._validate_max_prompt_tokens(max_prompt_tokens)
        self._closed = False
        self._request_serial = 0

    async def run_group(
        self,
        sample: Any,
        group_id: str,
        group_size: int,
        policy_version: int,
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
        reward, and no request id is allocated. If a sibling raises
        -- a rubric exception, a fail-loud policy-version mismatch -- or the
        group is cancelled externally, every inflight sibling task is
        cancelled and awaited before the original exception propagates.
        """
        if self._closed:
            raise RuntimeError("rollout service is closed")
        siblings = self._validate_group_size(group_size)
        # Render once per group: all siblings share the same audited prompt.
        rendered = self._renderer.render(sample.messages)
        prompt_ids = rendered.token_ids
        if self._max_prompt_tokens is not None and len(prompt_ids) > self._max_prompt_tokens:
            # Preflight rejection: the prompt can never fit the budget, so no
            # sibling is generated, scored or assigned a request id. Every
            # sibling is reported as FIRST_PROMPT_TOO_LONG (never trainable,
            # never rewarded) instead of being silently dropped after
            # generation, and the group keeps the full sibling count.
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
        rollouts: list[Rollout] = []
        if self._max_concurrent_rollouts == 1:
            for index in range(siblings):
                rollouts.append(
                    await self._rollout_sibling(
                        sample, self._next_request_id(group_id, index), prompt_ids, policy_version
                    )
                )
        else:
            # Allocate every request id up front, in sibling order, before
            # any task exists; the serial counter keeps them unique across
            # groups in allocation order.
            request_ids = [self._next_request_id(group_id, index) for index in range(siblings)]
            semaphore = asyncio.Semaphore(self._max_concurrent_rollouts)

            async def bounded_sibling(request_id: str) -> Rollout:
                async with semaphore:
                    return await self._rollout_sibling(sample, request_id, prompt_ids, policy_version)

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
        logger.info(
            "rollout group %s finished (%d siblings, policy_version=%d)",
            group_id,
            siblings,
            policy_version,
        )
        return RolloutGroup(group_id=group_id, sample_id=sample.sample_id, rollouts=tuple(rollouts))

    def _next_request_id(self, group_id: str, index: int) -> str:
        self._request_serial += 1
        return f"{group_id}-{index}-{self._request_serial}"

    async def _rollout_sibling(
        self,
        sample: Any,
        request_id: str,
        prompt_ids: tuple[int, ...],
        policy_version: int,
    ) -> Rollout:
        async def generate_fn(messages: Any) -> Any:
            # The renderer's ids are the only prompt representation on this
            # path; ``messages`` is accepted for the env contract but never
            # re-tokenized.
            return await self._generator.generate(request_id, prompt_ids)

        return await run_function_rollout(
            sample,
            generate_fn,
            self._rollout_fn,
            self._reward_fn,
            policy_version,
            config=self._config,
            prompt_token_ids=prompt_ids,
        )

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
