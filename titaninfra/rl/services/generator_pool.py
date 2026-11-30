"""Synchronous multi-replica generator pool for the RL controller seam.

:class:`GeneratorPool` fans the narrow generator seam (``generate`` /
``pause`` / ``verify_and_resume`` / ``restore`` / ``probe`` plus the sleep/wake
phase steps ``hibernate`` / ``wake_for_publish`` / ``complete_wakeup``) out over
``N`` generator replicas while preserving the single-generator contracts the
controller was built against:

- ``generate`` routes requests to replicas in deterministic round-robin order
  and returns each replica's :class:`~titaninfra.rl.types.Completion` object
  verbatim (identity is never rebuilt or re-stamped);
- ``pause`` / ``verify_and_resume`` / ``restore`` / ``probe`` are concurrent
  fan-outs: every replica is called and every in-flight call is awaited before
  the pool returns or raises, and the first replica failure is re-raised as a
  :class:`RuntimeError` naming the replica (``generator-<i>``) with the
  original exception chained;
- with a single replica the original return shapes are kept exactly (a bare
  ``WeightVerification`` / ``Completion``), so a one-replica pool is a
  drop-in for the un-pooled generator; with multiple replicas ``probe``
  returns the tuple of per-replica completions and verification returns a
  :class:`~titaninfra.rl.types.PoolWeightVerification` aggregating the
  per-replica evidence (summed counts, ``generator-<i>:``-prefixed keys,
  per-replica records restamped with their ``generator_index``).

``from_actors`` builds a pool from one actor handle or a sequence of them by
wrapping each actor's deterministic rank-0 slice (``flatten("rank")`` then
``slice(rank=0)``) behind the same seam, mirroring the rollout-side
``ServiceHandle.rank0`` ``call_one`` pattern.

This module is pure orchestration: it imports no Monarch, vllm or torch
symbols and only touches the replica objects it is given.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from titaninfra.rl.types import Completion, PoolWeightVerification, WeightVerification

__all__ = [
    "GeneratorPool",
]


class _RankZeroGenerator:
    """One actor's deterministic rank-0 endpoints behind the generator seam.

    The actor handle is sliced once at construction
    (``flatten("rank").slice(rank=0)``) and every method is a thin ``call_one``
    pass-through on the matching endpoint, so a pooled actor behaves exactly
    like a locally held generator service from the pool's point of view.
    """

    def __init__(self, actor: Any) -> None:
        self._rank0 = actor.flatten("rank").slice(rank=0)

    async def generate(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        max_tokens: int | None = None,
    ) -> Completion:
        return await self._rank0.generate.call_one(
            request_id, token_ids, max_tokens=max_tokens
        )

    async def pause(self, mode: str = "abort", *, clear_cache: bool = True) -> None:
        await self._rank0.pause.call_one(mode, clear_cache=clear_cache)

    async def verify_and_resume(self, version: int, receipt: Any) -> WeightVerification:
        return await self._rank0.verify_and_resume.call_one(version, receipt)

    async def restore(self, version: int, receipt: Any) -> WeightVerification:
        return await self._rank0.restore.call_one(version, receipt)

    async def probe(self, version: int) -> Completion:
        return await self._rank0.probe.call_one(version)

    async def hibernate(self) -> None:
        await self._rank0.hibernate.call_one()

    async def wake_for_publish(self) -> None:
        await self._rank0.wake_for_publish.call_one()

    async def complete_wakeup(self) -> None:
        await self._rank0.complete_wakeup.call_one()


class GeneratorPool:
    """Deterministic round-robin pool over the controller's generator replicas."""

    def __init__(self, generators: Sequence[Any]) -> None:
        generators = tuple(generators)
        if not generators:
            raise ValueError(
                "GeneratorPool requires at least one generator replica, got an "
                "empty sequence"
            )
        self._generators = generators
        self._next_index = 0

    @classmethod
    def from_actors(cls, actors: Any) -> GeneratorPool:
        """Build a pool from one actor handle or a sequence of actor handles.

        Each actor is wrapped behind its deterministic rank-0 slice so every
        call goes through the endpoint's ``call_one`` and awaits to the bare
        value, exactly like the rollout-side generator client.
        """
        if isinstance(actors, (list, tuple)):
            actor_list = list(actors)
        else:
            actor_list = [actors]
        return cls([_RankZeroGenerator(actor) for actor in actor_list])

    @property
    def num_generators(self) -> int:
        """Number of generator replicas behind the pool."""
        return len(self._generators)

    async def generate(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        max_tokens: int | None = None,
    ) -> Completion:
        """Sample one completion from the next replica in round-robin order.

        The replica's completion object is returned unchanged (same identity),
        so pooled generation never rebuilds or re-stamps behavior evidence.
        """
        index = self._next_index
        self._next_index = (index + 1) % len(self._generators)
        return await self._generators[index].generate(
            request_id, token_ids, max_tokens=max_tokens
        )

    async def pause(self, mode: str = "abort", *, clear_cache: bool = True) -> None:
        """Quiesce every replica before a weight move; loud on any failure."""
        await self._fan_out("pause", mode, clear_cache=clear_cache)

    async def verify_and_resume(
        self, version: int, receipt: Any
    ) -> WeightVerification:
        """Verify the published version on every replica and resume them all.

        A single replica returns its evidence unchanged; multiple replicas
        return the aggregated :class:`PoolWeightVerification`.
        """
        return self._aggregate(
            await self._fan_out("verify_and_resume", version, receipt)
        )

    async def restore(self, version: int, receipt: Any) -> WeightVerification:
        """Restore a checkpoint version on every replica (recovery twin of
        ``verify_and_resume``); same aggregation contract."""
        return self._aggregate(await self._fan_out("restore", version, receipt))

    async def probe(self, version: int) -> Completion | tuple[Completion, ...]:
        """Born-fresh canary on every replica: one replica returns its bare
        completion, multiple replicas return the tuple in replica order."""
        completions = await self._fan_out("probe", version)
        if len(completions) == 1:
            return completions[0]
        return tuple(completions)

    async def hibernate(self) -> None:
        """Sleep every replica after the pool was paused; loud on any failure."""
        await self._fan_out("hibernate")

    async def wake_for_publish(self) -> None:
        """Wake only the weights on every replica (weights_awake phase)."""
        await self._fan_out("wake_for_publish")

    async def complete_wakeup(self) -> None:
        """Wake the kv cache/scheduler on every replica (ready_to_commit)."""
        await self._fan_out("complete_wakeup")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _fan_out(self, method: str, *args: Any, **kwargs: Any) -> list[Any]:
        """Call ``method`` on every replica concurrently and wait for all calls.

        A failing replica never cancels the others: every in-flight call is
        awaited to completion, then the first failure (in replica order) is
        re-raised as a :class:`RuntimeError` naming the replica with the
        original exception chained. External cancellation follows the
        controller's cancel-and-drain pattern: every replica task is cancelled
        and awaited to its final state before the :class:`asyncio.CancelledError`
        propagates, so no replica observes the pool moving on while its
        cleanup is still running.
        """
        tasks = [
            asyncio.ensure_future(getattr(generator, method)(*args, **kwargs))
            for generator in self._generators
        ]
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        for index, result in enumerate(results):
            if isinstance(result, BaseException):
                raise RuntimeError(
                    f"generator-{index} {method} failed: {result}"
                ) from result
        return results

    def _aggregate(self, verifications: list[WeightVerification]) -> WeightVerification:
        """Reduce per-replica verification evidence to the pool-level record.

        A single replica keeps its exact original record and type. Multiple
        replicas produce a :class:`PoolWeightVerification` whose counts sum the
        replica evidence, whose key tuples carry a ``generator-<i>:`` prefix so
        the drifted replica is identifiable from the keys alone, and whose
        ``replicas`` preserves every original record restamped with its
        ``generator_index``.
        """
        if len(verifications) == 1:
            return verifications[0]
        replicas = tuple(
            replace(verification, generator_index=index)
            for index, verification in enumerate(verifications)
        )

        def prefixed(key_attr: str) -> tuple[str, ...]:
            return tuple(
                f"generator-{index}:{key}"
                for index, verification in enumerate(verifications)
                for key in getattr(verification, key_attr)
            )

        return PoolWeightVerification(
            policy_version=verifications[0].policy_version,
            previous_policy_version=verifications[0].previous_policy_version,
            weight_version=verifications[0].weight_version,
            checksum_count=sum(v.checksum_count for v in verifications),
            changed=sum(v.changed for v in verifications),
            unchanged=sum(v.unchanged for v in verifications),
            changed_keys=prefixed("changed_keys"),
            added=prefixed("added"),
            removed=prefixed("removed"),
            replicas=replicas,
        )
