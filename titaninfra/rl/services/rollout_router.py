"""Deterministic rollout group routing across N rollout workers.

The synchronous controller hands every group a globally unique id whose
trailing index selects exactly one rollout worker (``index % workers``). This
module owns that assignment and the per-group lease: a duplicate in-flight id
is rejected before any worker call, the id is admitted before the single
``run_group`` await, and the lease is released in ``finally`` on every exit
path. Worker exceptions and external cancellation propagate unchanged -- the
router never retries or fails over to another worker.

Data-plane calls go through the Monarch rank slices with
``run_group.call_one``; ``.call`` (fan-out) would duplicate every group on
every rank and is never used here. The log pair
``rl_group assigned|released group=<id> worker=<i>`` is the lifecycle evidence
the routing verifier consumes. When enabled, the router sets up logging
through :func:`~titaninfra.rl.services.worker_logging.configure_worker_logging`
exactly like the other worker services: INFO reaches the driver console once,
never doubled through the root. No Monarch, vLLM, TorchStore, torch or
external-RL-framework imports.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from titaninfra.rl.errors import RolloutPolicyError, RolloutPolicyFailure
from titaninfra.rl.services.worker_logging import configure_worker_logging

__all__ = ["RolloutGroupRouter"]

logger = logging.getLogger(__name__)


def _worker_index(group_id: str, workers: int) -> int:
    """Select the worker for ``group_id`` by its trailing ``-<digits>`` index.

    The controller mints ids as ``{prefix}{serial}-{index}`` (``g1-0``,
    ``diagnostic7-1``); a malformed id fails here, before any worker call.
    A non-string id is malformed too: ``rpartition`` would raise
    ``AttributeError``, so the type is checked explicitly to keep the whole
    malformed-id path a ``ValueError``.
    """
    if not isinstance(group_id, str):
        raise ValueError(f"group_id must be a string ending in '-<digits>', got {group_id!r}")
    prefix, separator, suffix = group_id.rpartition("-")
    if not separator or not prefix or not suffix.isdigit():
        raise ValueError(f"group_id must end in '-<digits>', got {group_id!r}")
    return int(suffix) % workers


class _RankWorker:
    """One rollout rank behind the router: a rank slice + ``run_group.call_one``."""

    # Cancelling the local RPC waiter does not acknowledge remote completion.
    cancellation_confirms_drain = False

    def __init__(self, actor: Any, rank: int) -> None:
        self._rank = actor.flatten("rank").slice(rank=rank)

    async def run_group(
        self,
        sample: Any,
        group_id: str,
        group_size: int,
        policy_version: int,
        *,
        request_seed: int | None = None,
    ) -> Any:
        kwargs = {} if request_seed is None else {"request_seed": request_seed}
        result = await self._rank.run_group.call_one(
            sample, group_id, group_size, policy_version, **kwargs
        )
        if isinstance(result, RolloutPolicyFailure):
            raise RolloutPolicyError(result.reason)
        return result


class RolloutGroupRouter:
    """``SyncController`` rollout seam over an N-rank rollout ActorMesh.

    ``workers`` is a nonempty sequence of duck-typed workers (each exposing
    ``async run_group(sample, group_id, group_size, policy_version)``). Use
    :meth:`from_actor` to build one rank-slice worker per mesh rank. The
    router also accepts any concrete worker sequence directly, which keeps
    the assignment and lease contracts testable without Monarch.
    """

    def __init__(self, workers: Sequence[Any], *, log_sessions: bool = True) -> None:
        workers = tuple(workers)
        if not workers:
            raise ValueError(
                "RolloutGroupRouter requires at least one worker, got an empty sequence"
            )
        self._workers = workers
        self._inflight: set[str] = set()
        self._log_sessions = log_sessions
        if log_sessions:
            configure_worker_logging(logger)

    @classmethod
    def from_actor(cls, actor: Any, workers: int, *, log_sessions: bool = True) -> RolloutGroupRouter:
        """Build one deterministic rank-slice worker per configured rank."""
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError(f"workers must be a positive integer, got {workers!r}")
        return cls(tuple(_RankWorker(actor, rank) for rank in range(workers)), log_sessions=log_sessions)

    @property
    def workers(self) -> int:
        """Number of rollout workers behind the router."""
        return len(self._workers)

    @property
    def active_groups(self) -> tuple[str, ...]:
        """Sorted ids currently holding a routing lease."""
        return tuple(sorted(self._inflight))

    @property
    def cancellation_confirms_drain(self) -> bool:
        """Whether the local tasks own the full lifetime of their workers' calls."""
        return not self._inflight and all(
            getattr(worker, "cancellation_confirms_drain", True) is True for worker in self._workers
        )

    async def run_group(
        self,
        sample: Any,
        group_id: str,
        group_size: int,
        policy_version: int,
        *,
        request_seed: int | None = None,
    ) -> Any:
        """Route one group to ``index % workers`` and await exactly that worker.

        A malformed id raises ``ValueError`` and a duplicate in-flight id
        ``RuntimeError`` -- both before any worker call. Worker errors and
        cancellation propagate unchanged; the lease is released in
        ``finally`` either way.
        """
        index = _worker_index(group_id, len(self._workers))
        if group_id in self._inflight:
            raise RuntimeError(f"rollout group {group_id!r} is already in flight")
        self._inflight.add(group_id)
        if self._log_sessions:
            logger.info("rl_group assigned group=%s worker=%d", group_id, index)
        try:
            kwargs = {} if request_seed is None else {"request_seed": request_seed}
            return await self._workers[index].run_group(
                sample, group_id, group_size, policy_version, **kwargs
            )
        finally:
            self._inflight.discard(group_id)
            if self._log_sessions:
                logger.info("rl_group released group=%s worker=%d", group_id, index)
