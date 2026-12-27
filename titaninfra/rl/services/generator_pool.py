"""Synchronous multi-replica generator pool for the RL controller seam.

:class:`GeneratorPool` fans the narrow generator seam (``generate`` /
``pause`` / ``verify_and_resume`` / ``restore`` / ``probe`` plus the sleep/wake
phase steps ``hibernate`` / ``wake_for_publish`` / ``complete_wakeup``) out over
``N`` generator replicas while preserving the single-generator contracts the
controller was built against:

- ``generate`` routes requests to replicas by per-session round-robin — the
  first request of a session acquires the next replica in round-robin order
  and every later turn of that session reuses it — and returns each
  replica's :class:`~titaninfra.rl.types.Completion` object verbatim
  (identity is never rebuilt or re-stamped);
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

``generate`` is sticky per session: the session key is the request ID with
exactly one trailing ``-turn-<digits>`` suffix removed (anchored at the
strict end of the string, so a trailing newline defeats the strip; every
other character preserved, so probe IDs and suffix-less IDs key to
themselves). The first
request of a session acquires the next replica in round-robin order and every
later turn of that session reuses the same replica; only a new session
advances the counter. Replica errors propagate unchanged — the pool never
reassigns or fails over a session. Every acquisition, reuse and release is
logged as one structured ``rl_session acquired|reused|released`` line.
Rollout workers opt into emission of those lines through
``_configure_session_logging`` (called at ``_GeneratorClient`` construction,
never at import); a process that already has any handler keeps its own
logging setup untouched.

The lease registry is process-local routing state, not engine state: callers
that drive the pool directly (rather than through the rollout service, which
releases on every sibling exit) must call ``release_session`` for every
session they acquire. ``release_session`` is synchronous, local and
idempotent — it never calls a replica, never raises for an unknown or
already-released valid request id (a malformed id — empty or non-string —
still raises ``ValueError``), and releases only the routing lease, never
vLLM KV.
Because turns of one session share a replica, a custom function rollout that
issues several ``generate`` calls under one session key now stays on that one
replica instead of round-robinning per call.

``from_actors`` builds a pool from one actor handle or a sequence of them by
wrapping each actor's deterministic rank-0 slice (``flatten("rank")`` then
``slice(rank=0)``) behind the same seam, mirroring the rollout-side
``ServiceHandle.rank0`` ``call_one`` pattern.

This module is pure orchestration: it imports no Monarch, vllm or torch
symbols and only touches the replica objects it is given.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from titaninfra.config.gpu import replica_request_limit
from titaninfra.rl.errors import RolloutPolicyError, RolloutPolicyFailure
from titaninfra.rl.services.worker_logging import configure_worker_logging
from titaninfra.rl.types import Completion, PoolWeightVerification, WeightVerification

__all__ = [
    "GeneratorPool",
    "session_key_for_request_id",
]

logger = logging.getLogger(__name__)

_REQUEST_ID_SESSION_SUFFIX = re.compile(r"-(?:turn|summary)-\d+\Z")


def session_key_for_request_id(request_id: str) -> str:
    """Return the session key: the request ID minus one trailing turn or summary suffix.

    Exactly one trailing ``-turn-<digits>`` or ``-summary-<digits>`` is
    stripped, anchored at the strict end of the string (``\\Z``), so an ID
    ending in a newline keeps its suffix unstripped; every other character
    is preserved, so IDs without that suffix (including probe IDs) key to
    themselves. Policy-summary sub-requests therefore share their parent
    episode's replica lease and are released with it. An ID that is nothing
    but the suffix (``-turn-3`` or ``-summary-0``) would key to the empty
    string and raises ``ValueError``, as do empty and non-string IDs.
    """
    if not isinstance(request_id, str) or not request_id:
        raise ValueError(f"request_id must be a nonempty string, got {request_id!r}")
    session = _REQUEST_ID_SESSION_SUFFIX.sub("", request_id)
    if not session:
        raise ValueError(
            f"session key must be nonempty after stripping the turn or summary suffix, got {request_id!r}"
        )
    return session


def _configure_session_logging() -> None:
    """Let a rollout worker's ``rl_session`` INFO lines reach stderr exactly once.

    Thin delegation to the shared
    :func:`~titaninfra.rl.services.worker_logging.configure_worker_logging`
    seam with this module's logger — the behavior contract (set INFO,
    preserve any existing logger/root handlers, otherwise attach exactly one
    ``%(message)s`` ``StreamHandler`` with ``propagate=False``) lives there
    so the rollout and environment workers cannot drift apart. Called only
    from the rollout-side ``_GeneratorClient`` construction, never at import
    time.
    """
    configure_worker_logging(logger)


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
        cache_salt: str | None = None,
        images: tuple = (),
    ) -> Completion:
        result = await self._rank0.generate.call_one(
            request_id,
            token_ids,
            max_tokens=max_tokens,
            **({"cache_salt": cache_salt} if cache_salt is not None else {}),
            **({"images": images} if images else {}),
        )
        if isinstance(result, RolloutPolicyFailure):
            raise RolloutPolicyError(result.reason)
        return result

    async def pause(self, mode: str = "abort", *, clear_cache: bool = True) -> None:
        await self._rank0.pause.call_one(mode, clear_cache=clear_cache)

    async def verify_and_resume(
        self, version: int, receipt: Any, *, defer_admission: bool = False
    ) -> WeightVerification:
        if defer_admission:
            return await self._rank0.verify_and_resume.call_one(version, receipt, defer_admission=True)
        return await self._rank0.verify_and_resume.call_one(version, receipt)

    async def restore(
        self, version: int, receipt: Any, *, defer_admission: bool = False
    ) -> WeightVerification:
        if defer_admission:
            return await self._rank0.restore.call_one(version, receipt, defer_admission=True)
        return await self._rank0.restore.call_one(version, receipt)

    async def activate_pair(self, version: int, inventory_sha256: str, draft_resident_sha256: str) -> float:
        return await self._rank0.activate_pair.call_one(version, inventory_sha256, draft_resident_sha256)

    async def checksum(self) -> dict[str, str]:
        return await self._rank0.checksum.call_one()

    async def probe(self, version: int) -> Completion:
        return await self._rank0.probe.call_one(version)

    async def hibernate(self) -> None:
        await self._rank0.hibernate.call_one()

    async def wake_for_publish(self) -> None:
        await self._rank0.wake_for_publish.call_one()

    async def complete_wakeup(self) -> None:
        await self._rank0.complete_wakeup.call_one()


class GeneratorPool:
    """Sticky per-session lease pool over the controller's generator replicas.

    ``generate`` routes by sticky session lease: the first request of a
    session acquires a replica, later turns reuse it, and replica errors
    propagate without failover. Without a capacity limit, new sessions use
    round-robin order. A capacity-limited pool shares request credits across
    its callers on one event loop.
    Callers driving the pool directly must ``release_session`` every session
    they acquire; the lease is local routing state only, never vLLM KV.
    """

    def __init__(
        self,
        generators: Sequence[Any],
        *,
        first_replica: int = 0,
        max_inflight: int | None = None,
        trace_credits: bool = False,
        log_sessions: bool = True,
    ) -> None:
        generators = tuple(generators)
        if not generators:
            raise ValueError(
                "GeneratorPool requires at least one generator replica, got an "
                "empty sequence"
            )
        if type(first_replica) is not int or not 0 <= first_replica < len(generators):
            raise ValueError(f"first_replica must index a generator, got {first_replica!r}")
        if max_inflight is not None and (type(max_inflight) is not int or max_inflight < 1):
            raise ValueError(f"max_inflight must be a positive integer or None, got {max_inflight!r}")
        self._generators = generators
        self._next_index = first_replica
        self._session_replicas: dict[str, int] = {}
        self._max_inflight = max_inflight
        self._log_sessions = log_sessions
        self._trace_credits = log_sessions and max_inflight is not None and trace_credits
        if max_inflight is not None:
            self._replica_limit = replica_request_limit(max_inflight, len(generators))
            self._inflight = [0] * len(generators)
            self._capacity_changed = asyncio.Event()

    @classmethod
    def from_actors(
        cls,
        actors: Any,
        *,
        first_replica: int = 0,
        max_inflight: int | None = None,
        trace_credits: bool = False,
        log_sessions: bool = True,
    ) -> GeneratorPool:
        """Build a pool from one actor handle or a sequence of actor handles.

        Each actor is wrapped behind its deterministic rank-0 slice so every
        call goes through the endpoint's ``call_one`` and awaits to the bare
        value, exactly like the rollout-side generator client.
        """
        if isinstance(actors, (list, tuple)):
            actor_list = list(actors)
        else:
            actor_list = [actors]
        return cls(
            [_RankZeroGenerator(actor) for actor in actor_list],
            first_replica=first_replica,
            max_inflight=max_inflight,
            trace_credits=trace_credits,
            log_sessions=log_sessions,
        )

    @property
    def num_generators(self) -> int:
        """Number of generator replicas behind the pool."""
        return len(self._generators)

    async def _reserve(self, session: str, limit: int) -> int:
        """Wait until this request can reserve its replica and global credit."""
        while True:
            # Re-read the lease after each wait. A sibling turn may have
            # acquired it while this request was waiting for global capacity.
            replica = self._session_replicas.get(session)
            if sum(self._inflight) < limit:
                if replica is None:
                    replica = min(
                        range(self.num_generators),
                        key=lambda index: (self._inflight[index], (index - self._next_index) % self.num_generators),
                    )
                if self._inflight[replica] < self._replica_limit:
                    self._inflight[replica] += 1
                    return replica
            # Each waiter checks its own pinned replica. A blocked sticky turn
            # does not prevent a new session from using a different replica.
            self._capacity_changed.clear()
            await self._capacity_changed.wait()

    def _log_credit(
        self,
        action: str,
        request_id: str,
        replica: int,
        new_session: bool,
        *,
        ready: tuple[int, int] | None = None,
        outcome: str | None = None,
    ) -> None:
        stamp = time.monotonic_ns()
        suffix = f" outcome={outcome}" if ready is None else f" ready_ns={ready[0]} pinned_replica={ready[1]}"
        logger.info(
            "rl_request %s monotonic_ns=%d request=%s replica=%d inflight=%d replica_inflight=%d "
            "limit=%d replica_limit=%d new_session=%d%s",
            action,
            stamp,
            request_id,
            replica,
            sum(self._inflight),
            self._inflight[replica],
            self._max_inflight,
            self._replica_limit,
            new_session,
            suffix,
        )

    async def generate(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        max_tokens: int | None = None,
        cache_salt: str | None = None,
        images: tuple = (),
    ) -> Completion:
        """Sample one completion from the replica holding this session's lease.

        New sessions use the least-loaded replica when credits are enabled.
        The credit reservation and lease assignment have no intervening await.
        The replica's completion and errors propagate unchanged.
        """
        session = session_key_for_request_id(request_id)
        limit = self._max_inflight
        ready = None
        if limit is None:
            index = self._session_replicas.get(session, self._next_index)
        else:
            if self._trace_credits:
                # The environment has supplied the prompt. Do not log before
                # reserving or charge logging time to the credit wait.
                ready = time.monotonic_ns(), self._session_replicas.get(session, -1)
            try:
                index = await self._reserve(session, limit)
            except asyncio.CancelledError:
                if ready is not None:
                    logger.info(
                        "rl_request cancelled_before_admission monotonic_ns=%d request=%s "
                        "ready_ns=%d pinned_replica=%d",
                        time.monotonic_ns(),
                        request_id,
                        *ready,
                    )
                raise
        if session in self._session_replicas:
            event = "reused"
        else:
            self._next_index = (index + 1) % self.num_generators
            self._session_replicas[session] = index
            event = "acquired"
        outcome = "failed"
        try:
            if ready is not None:
                self._log_credit("admitted", request_id, index, event == "acquired", ready=ready)
            if self._log_sessions:
                logger.info("rl_session %s session=%s request=%s replica=%d", event, session, request_id, index)
            completion = await self._generators[index].generate(
                request_id,
                token_ids,
                max_tokens=max_tokens,
                **({"cache_salt": cache_salt} if cache_salt is not None else {}),
                **({"images": images} if images else {}),
            )
            outcome = "ok"
            return completion
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            if limit is not None:
                self._inflight[index] -= 1
                self._capacity_changed.set()
                if ready is not None:
                    self._log_credit("returned", request_id, index, event == "acquired", outcome=outcome)

    @property
    def active_session_leases(self) -> tuple[str, ...]:
        """Sorted session keys currently holding a replica lease."""
        return tuple(sorted(self._session_replicas))

    def release_session(self, request_id: str) -> None:
        """Release the session's routing lease; idempotent, local, non-throwing.

        Only the in-memory lease is dropped: no replica is called and no vLLM
        KV is released. An unknown or already-released *valid* request id is
        a no-op and never raises; a malformed id (empty or non-string) still
        raises ``ValueError`` from the canonical session-key validation.
        """
        session = session_key_for_request_id(request_id)
        index = self._session_replicas.pop(session, None)
        if index is not None:
            if self._log_sessions:
                logger.info("rl_session released session=%s request=%s replica=%d", session, request_id, index)
            if self._max_inflight is not None:
                self._capacity_changed.set()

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
        return await self._verify_transition("verify_and_resume", version, receipt, previous=version - 1)

    async def restore(
        self, version: int, receipt: Any, *, check_pair: Callable[[WeightVerification], None] | None = None
    ) -> WeightVerification:
        """Compare a recovered online pair with its checkpoint before admitting requests."""
        return await self._verify_transition("restore", version, receipt, previous=0, check_pair=check_pair)

    async def _verify_transition(
        self, method: str, version: int, receipt: Any, *, previous: int,
        check_pair: Callable[[WeightVerification], None] | None = None,
    ) -> WeightVerification:
        """Agreement among replicas cannot detect a unanimously stale reply."""
        if type(version) is not int or version < 1:
            raise ValueError(f"{method} requires a positive integer policy version, got {version!r}")
        expected = len(self._generators)
        recipients = getattr(receipt, "num_generators", expected)
        if type(recipients) is not int or recipients != expected:
            raise RuntimeError(f"{method} publish receipt covers {recipients!r} generators, expected {expected}")
        # A locally verified draft cannot serve until all replicas agree on
        # the installed pair and the sender's export. Other paths keep one RPC.
        online = getattr(receipt, "draft_export", None) is not None
        if check_pair is not None and not online:
            raise RuntimeError("checkpoint recovery requires an online draft export")
        defer = online and (expected > 1 or check_pair is not None)
        replies = await self._fan_out(method, version, receipt, **({"defer_admission": True} if defer else {}))
        if len(replies) != expected:
            raise RuntimeError(f"{method} returned {len(replies)} verifications, expected {expected}")
        verified = self._aggregate(replies, transition=(previous, version))
        if hasattr(receipt, "draft_export") or any(hasattr(row, "draft_pair") for row in replies):
            from titaninfra.rl.inkling2_draft_publication import validate_live_draft_replies

            try:
                validate_live_draft_replies(getattr(receipt, "draft_export", None), version, replies)
            except ValueError as error:
                raise RuntimeError(f"{method} failed: {error}") from error
        if check_pair is not None:
            # Only the driver owns the saved DCP evidence. Unanimous replicas
            # could still be running a different pair from that checkpoint.
            check_pair(verified)
        if defer:
            times = await self._fan_out(
                "activate_pair", version, verified.inventory_sha256, replies[0].draft_resident_sha256
            )
            if len(times) != expected or any(
                type(t) not in (int, float) or not 0 <= t < float("inf") for t in times
            ):
                raise RuntimeError(f"{method} received invalid replica activation times")
            if expected == 1:
                return replace(verified, resume_rpc_seconds=times[0])
            assert isinstance(verified, PoolWeightVerification)
            verified = replace(
                verified,
                resume_rpc_seconds=max(times),
                replicas=tuple(
                    replace(row, resume_rpc_seconds=seconds)
                    for row, seconds in zip(verified.replicas, times, strict=True)
                ),
            )
        return verified

    async def verified_checksums(self) -> dict[str, str]:
        """Read back every replica and require exact key and value parity."""
        checksums = await self._fan_out("checksum")
        if not checksums[0]:
            raise RuntimeError("generator-0 returned an empty checksum map")
        for index, current in enumerate(checksums[1:], start=1):
            if current != checksums[0]:
                raise RuntimeError(f"generator-{index} checksums differ from generator-0")
        return checksums[0]

    async def probe(self, version: int) -> Completion | tuple[Completion, ...]:
        """Born-fresh canary on every replica: one replica returns its bare
        completion, multiple replicas return the tuple in replica order."""
        elapsed = [0.0] * len(self._generators)
        completions = await self._fan_out("probe", version, elapsed=elapsed)
        if any(item is None for item in completions):
            raise RuntimeError("missing born-fresh replica probe")
        for index, seconds in enumerate(elapsed):
            logger.info(
                "rl_weight_replica_probe generator_index=%d policy_version=%d probe_rpc_seconds=%.9f",
                index, version, seconds,
            )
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

    async def _fan_out(
        self, method: str, *args: Any, elapsed: list[float] | None = None, **kwargs: Any
    ) -> list[Any]:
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
        async def timed_call(index: int, generator: Any, durations: list[float]) -> Any:
            started = time.perf_counter()
            result = await getattr(generator, method)(*args, **kwargs)
            durations[index] = time.perf_counter() - started
            return result

        tasks = [
            asyncio.ensure_future(
                timed_call(index, generator, elapsed)
                if elapsed is not None
                else getattr(generator, method)(*args, **kwargs)
            )
            for index, generator in enumerate(self._generators)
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

    def _aggregate(
        self, verifications: list[WeightVerification], *, transition: tuple[int, int] | None = None
    ) -> WeightVerification:
        """Reduce per-replica verification evidence to the pool-level record.

        A single replica keeps its exact original record and type. Multiple
        replicas produce a :class:`PoolWeightVerification` whose counts sum the
        replica evidence, whose key tuples carry a ``generator-<i>:`` prefix so
        the drifted replica is identifiable from the keys alone, and whose
        ``replicas`` preserves every original record restamped with its
        ``generator_index``.
        """
        for index, current in enumerate(verifications):
            if not isinstance(current, WeightVerification):
                raise TypeError(
                    f"generator-{index} expected WeightVerification, got {type(current).__name__}"
                )
            if transition is not None:
                previous, version = transition
                if (
                    type(current.policy_version) is not int or current.policy_version != version
                    or type(current.previous_policy_version) is not int or current.previous_policy_version != previous
                    or current.weight_version != str(version)
                ):
                    raise RuntimeError(
                        f"generator-{index} expected policy transition {previous} -> {version}, "
                        f"got {current.previous_policy_version!r} -> {current.policy_version!r} "
                        f"with weight label {current.weight_version!r}"
                    )
        first = verifications[0]
        for index, current in enumerate(verifications):
            if (
                current.verification_mode != first.verification_mode
                or current.policy_version != first.policy_version
                or current.weight_version != first.weight_version
                or current.inventory_sha256 != first.inventory_sha256
                or getattr(current, "draft_pair", None) != getattr(first, "draft_pair", None)
                or getattr(current, "draft_resident_sha256", None) != getattr(first, "draft_resident_sha256", None)
                or (
                    current.verification_mode == "sampled" and (
                        not current.sampled_digests or current.sampled_digests != first.sampled_digests
                        or current.total_tensor_count != first.total_tensor_count
                    )
                )
            ):
                raise RuntimeError(f"generator-{index} verification mismatch across replicas")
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
            verification_mode=first.verification_mode,
            inventory_sha256=first.inventory_sha256,
            total_tensor_count=sum(v.total_tensor_count for v in verifications),
            last_full_verified_version=min(v.last_full_verified_version for v in verifications),
            get_version_rpc_seconds=max(v.get_version_rpc_seconds for v in verifications),
            checksum_rpc_seconds=max(v.checksum_rpc_seconds for v in verifications),
            resume_rpc_seconds=max(v.resume_rpc_seconds for v in verifications),
            checksum_count=sum(v.checksum_count for v in verifications),
            changed=sum(v.changed for v in verifications),
            unchanged=sum(v.unchanged for v in verifications),
            changed_keys=prefixed("changed_keys"),
            added=prefixed("added"),
            removed=prefixed("removed"),
            replicas=replicas,
        )
