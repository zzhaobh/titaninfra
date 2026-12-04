"""Deterministic rollout group routing across N rollout workers.

The controller hands every group a globally unique id whose trailing index
selects exactly one rollout worker (``index % workers``). A group is a lease:
the router rejects a duplicate in-flight id before any worker call, admits the
id, awaits exactly one worker, and releases the lease in ``finally`` so worker
errors and external cancellation propagate unchanged. The log pair
``rl_group assigned|released group=<id> worker=<i>`` is the evidence the Task 3
verifier consumes, and construction configures the worker logger through the
shared :func:`~titaninfra.rl.services.worker_logging.configure_worker_logging`
seam.

RED until ``titaninfra.rl.services.rollout_router`` lands: the module import
lives inside ``_router_cls`` so every test fails as a missing-module failure
instead of a collection error.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from titaninfra.rl.types import Rollout, RolloutGroup, RolloutStatus, Sample

_LOGGER_NAME = "titaninfra.rl.services.rollout_router"

_CLEAN_PROCESS_CODE = """\
import asyncio
import logging

from titaninfra.rl.services import rollout_router
from titaninfra.rl.types import Rollout, RolloutGroup, RolloutStatus


class Worker:
    async def run_group(self, sample, group_id, group_size, policy_version):
        return RolloutGroup(
            group_id=group_id,
            sample_id=sample.sample_id,
            rollouts=tuple(
                Rollout(
                    sample_id=sample.sample_id,
                    policy_version=policy_version,
                    status=RolloutStatus.COMPLETED,
                    turns=(),
                )
                for _ in range(group_size)
            ),
        )


class Sample:
    sample_id = "s-1"


router = rollout_router.RolloutGroupRouter([Worker(), Worker()])
rollout_router.RolloutGroupRouter([Worker(), Worker()])
assert rollout_router.logger.level == logging.INFO
assert len(rollout_router.logger.handlers) == 1
assert rollout_router.logger.propagate is False
asyncio.run(router.run_group(Sample(), "g1-1", 1, 0))
"""


def _router_cls():
    from titaninfra.rl.services.rollout_router import RolloutGroupRouter

    return RolloutGroupRouter


def _sample(sample_id: str = "sample-1") -> Sample:
    return Sample(
        sample_id=sample_id,
        messages=({"role": "user", "content": "hi"},),
    )


def _group(
    group_id: str,
    sample: Sample,
    *,
    group_size: int = 1,
    policy_version: int = 0,
) -> RolloutGroup:
    return RolloutGroup(
        group_id=group_id,
        sample_id=sample.sample_id,
        rollouts=tuple(
            Rollout(
                sample_id=sample.sample_id,
                policy_version=policy_version,
                status=RolloutStatus.COMPLETED,
                turns=(),
            )
            for _ in range(group_size)
        ),
    )


class RecordingWorker:
    """Duck-typed rollout worker: records its calls and returns a real group."""

    def __init__(self, name: str, *, error: BaseException | None = None) -> None:
        self.name = name
        self.group_ids: list[str] = []
        self.calls: list[tuple[object, str, int, int]] = []
        self.started = asyncio.Event()
        self.gate: asyncio.Event | None = None
        self._error = error

    async def run_group(self, sample, group_id, group_size, policy_version):
        self.group_ids.append(group_id)
        self.calls.append((sample, group_id, group_size, policy_version))
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        if self._error is not None:
            raise self._error
        return _group(
            group_id,
            sample,
            group_size=group_size,
            policy_version=policy_version,
        )


class _RankRunGroup:
    """One rank's ``run_group`` endpoint: ``call_one`` only, never ``.call``."""

    def __init__(self, events: list, rank: int) -> None:
        self._events = events
        self.rank = rank
        self.calls: list[tuple[tuple, dict]] = []
        self.call_invocations = 0

    async def call_one(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        self._events.append(("run_group", self.rank))
        sample, group_id, group_size, policy_version = args
        return _group(
            group_id,
            sample,
            group_size=group_size,
            policy_version=policy_version,
        )

    async def call(self, *args, **kwargs):
        self.call_invocations += 1
        raise AssertionError(
            f"data-plane run_group must never fan out with .call() (rank {self.rank})"
        )


class _RankActor:
    def __init__(self, events: list, rank: int) -> None:
        self.rank = rank
        self.run_group = _RankRunGroup(events, rank)


class _FakeActorMesh:
    """Stand-in for a Monarch rollout ActorMesh with N ranks."""

    def __init__(self, workers: int) -> None:
        self.events: list = []
        self.ranks = [_RankActor(self.events, rank) for rank in range(workers)]
        self.flatten_calls: list[str] = []
        self.slice_calls: list[int] = []

    def flatten(self, dimension: str):
        self.flatten_calls.append(dimension)
        return self

    def slice(self, *, rank: int):
        self.slice_calls.append(rank)
        return self.ranks[rank]


# ---------------------------------------------------------------------------
# Deterministic assignment, leases and active-group bookkeeping
# ---------------------------------------------------------------------------


def test_router_assigns_group_index_modulo_workers_and_releases():
    RolloutGroupRouter = _router_cls()

    async def exercise():
        workers = [RecordingWorker("w0"), RecordingWorker("w1")]
        router = RolloutGroupRouter(workers)
        first = await router.run_group(_sample(), "g1-0", 1, 0)
        second = await router.run_group(_sample(), "g1-1", 1, 0)
        assert workers[0].group_ids == ["g1-0"]
        assert workers[1].group_ids == ["g1-1"]
        assert first.group_id == "g1-0"
        assert second.group_id == "g1-1"
        assert router.active_groups == ()

    asyncio.run(exercise())


def test_router_routes_by_the_trailing_index_across_group_prefixes():
    RolloutGroupRouter = _router_cls()

    async def exercise():
        workers = [RecordingWorker("w0"), RecordingWorker("w1")]
        router = RolloutGroupRouter(workers)
        await router.run_group(_sample(), "g1-0", 1, 0)
        await router.run_group(_sample(), "diagnostic7-1", 1, 0)
        assert workers[0].group_ids == ["g1-0"]
        assert workers[1].group_ids == ["diagnostic7-1"]
        assert router.active_groups == ()

    asyncio.run(exercise())


def test_groups_sharing_a_trailing_index_use_one_worker_without_duplication():
    RolloutGroupRouter = _router_cls()

    async def exercise():
        workers = [RecordingWorker("w0"), RecordingWorker("w1")]
        router = RolloutGroupRouter(workers)
        for group_id in ("g1-0", "g2-2", "diagnostic7-4"):
            group = await router.run_group(_sample(), group_id, 1, 0)
            assert group.group_id == group_id
        # Indices 0, 2 and 4 all select worker 0 by ``index % 2``; each group
        # ran exactly once, and worker 1 never saw a call.
        assert workers[0].group_ids == ["g1-0", "g2-2", "diagnostic7-4"]
        assert len(workers[0].calls) == 3
        assert workers[1].group_ids == []
        assert router.active_groups == ()

    asyncio.run(exercise())


def test_active_groups_are_sorted_and_track_reverse_completion():
    RolloutGroupRouter = _router_cls()

    async def exercise():
        workers = [RecordingWorker("w0"), RecordingWorker("w1")]
        for worker in workers:
            worker.gate = asyncio.Event()
        router = RolloutGroupRouter(workers)
        slow = asyncio.create_task(router.run_group(_sample("s-0"), "g2-0", 1, 7))
        fast = asyncio.create_task(router.run_group(_sample("s-1"), "g1-1", 1, 8))
        for worker in workers:
            await worker.started.wait()
        assert router.active_groups == ("g1-1", "g2-0")

        # The higher-index group (worker 1) finishes first; the lease of the
        # still-running group stays active until it resolves.
        workers[1].gate.set()
        second = await fast
        assert second.group_id == "g1-1"
        assert second.rollouts[0].policy_version == 8
        assert not slow.done()
        assert router.active_groups == ("g2-0",)

        workers[0].gate.set()
        first = await slow
        assert first.group_id == "g2-0"
        assert first.rollouts[0].policy_version == 7
        assert workers[0].calls[0][2:] == (1, 7)
        assert router.active_groups == ()

    asyncio.run(exercise())


# ---------------------------------------------------------------------------
# Failure isolation: malformed ids, duplicate leases, worker errors, cancel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "group_id",
    ["g1", "g1-", "-0", "", "g1-x", "g1-1.0", "g1- 1", "g1-+1", "g1-0x"],
    ids=["no-suffix", "empty-suffix", "empty-prefix", "empty", "alpha", "float", "space", "signed", "trailing"],
)
def test_malformed_group_ids_fail_before_any_worker_call(group_id):
    RolloutGroupRouter = _router_cls()

    async def exercise():
        workers = [RecordingWorker("w0"), RecordingWorker("w1")]
        router = RolloutGroupRouter(workers)
        with pytest.raises(ValueError, match="-<digits>"):
            await router.run_group(_sample(), group_id, 1, 0)
        assert workers[0].group_ids == []
        assert workers[1].group_ids == []
        assert router.active_groups == ()

    asyncio.run(exercise())


def test_duplicate_inflight_group_is_rejected_before_any_worker_call():
    RolloutGroupRouter = _router_cls()

    async def exercise():
        worker = RecordingWorker("w0")
        worker.gate = asyncio.Event()
        router = RolloutGroupRouter([worker])
        task = asyncio.create_task(router.run_group(_sample(), "g1-0", 1, 0))
        await worker.started.wait()
        assert router.active_groups == ("g1-0",)
        with pytest.raises(RuntimeError, match="already in flight"):
            await router.run_group(_sample(), "g1-0", 1, 0)
        assert worker.group_ids == ["g1-0"]

        worker.gate.set()
        group = await task
        assert group.group_id == "g1-0"
        assert router.active_groups == ()

    asyncio.run(exercise())


def test_worker_exception_identity_propagates_without_retry_and_releases():
    RolloutGroupRouter = _router_cls()
    boom = RuntimeError("worker exploded")

    async def exercise():
        worker = RecordingWorker("w0", error=boom)
        router = RolloutGroupRouter([worker])
        with pytest.raises(RuntimeError) as excinfo:
            await router.run_group(_sample(), "g1-0", 1, 0)
        assert excinfo.value is boom
        assert worker.group_ids == ["g1-0"]
        assert router.active_groups == ()

    asyncio.run(exercise())


def test_external_cancellation_propagates_and_releases_the_lease():
    RolloutGroupRouter = _router_cls()

    async def exercise():
        worker = RecordingWorker("w0")
        worker.gate = asyncio.Event()
        router = RolloutGroupRouter([worker])
        task = asyncio.create_task(router.run_group(_sample(), "g1-0", 1, 0))
        await worker.started.wait()
        assert router.active_groups == ("g1-0",)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert worker.group_ids == ["g1-0"]
        assert router.active_groups == ()

        # The finally-release leaves the router usable for the same id.
        worker.gate.set()
        group = await router.run_group(_sample(), "g1-0", 1, 0)
        assert group.group_id == "g1-0"
        assert worker.group_ids == ["g1-0", "g1-0"]
        assert router.active_groups == ()

    asyncio.run(exercise())


def test_worker_zero_failure_does_not_fail_over_to_worker_one():
    RolloutGroupRouter = _router_cls()
    boom = RuntimeError("worker 0 exploded")
    module_logger = logging.getLogger(_LOGGER_NAME)
    handler = _RecordingHandler()
    module_logger.addHandler(handler)
    try:
        async def exercise():
            workers = [RecordingWorker("w0", error=boom), RecordingWorker("w1")]
            router = RolloutGroupRouter(workers)
            with pytest.raises(RuntimeError) as excinfo:
                await router.run_group(_sample(), "g1-0", 1, 0)
            assert excinfo.value is boom
            # Worker 0's group is never retried on worker 1.
            assert workers[0].group_ids == ["g1-0"]
            assert workers[1].group_ids == []
            assert router.active_groups == ()

        asyncio.run(exercise())
    finally:
        module_logger.removeHandler(handler)
    # The lease is released on the failure path; the log pair is the evidence.
    assert handler.messages == [
        "rl_group assigned group=g1-0 worker=0",
        "rl_group released group=g1-0 worker=0",
    ]


def test_worker_zero_cancellation_does_not_fail_over_and_releases():
    RolloutGroupRouter = _router_cls()
    module_logger = logging.getLogger(_LOGGER_NAME)
    handler = _RecordingHandler()
    module_logger.addHandler(handler)
    try:
        async def exercise():
            workers = [RecordingWorker("w0"), RecordingWorker("w1")]
            workers[0].gate = asyncio.Event()
            router = RolloutGroupRouter(workers)
            task = asyncio.create_task(router.run_group(_sample(), "g1-0", 1, 0))
            await workers[0].started.wait()
            assert router.active_groups == ("g1-0",)

            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert workers[0].group_ids == ["g1-0"]
            assert workers[1].group_ids == []
            assert router.active_groups == ()

        asyncio.run(exercise())
    finally:
        module_logger.removeHandler(handler)
    assert handler.messages == [
        "rl_group assigned group=g1-0 worker=0",
        "rl_group released group=g1-0 worker=0",
    ]


@pytest.mark.parametrize(
    "group_id",
    [1, None, 0.5, b"g1-0", ("g1-0",)],
    ids=["int", "none", "float", "bytes", "tuple"],
)
def test_non_string_group_ids_fail_before_any_worker_call(group_id):
    RolloutGroupRouter = _router_cls()

    async def exercise():
        workers = [RecordingWorker("w0"), RecordingWorker("w1")]
        router = RolloutGroupRouter(workers)
        with pytest.raises(ValueError, match="string"):
            await router.run_group(_sample(), group_id, 1, 0)
        assert workers[0].group_ids == []
        assert workers[1].group_ids == []
        assert router.active_groups == ()

    asyncio.run(exercise())


# ---------------------------------------------------------------------------
# Evidence logging and rank wiring
# ---------------------------------------------------------------------------


class _RecordingHandler(logging.Handler):
    """Collect sub-threshold INFO lines the default root level would drop."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def test_assignment_and_release_log_pair_is_emitted_exactly_once():
    RolloutGroupRouter = _router_cls()
    module_logger = logging.getLogger(_LOGGER_NAME)
    handler = _RecordingHandler()
    module_logger.addHandler(handler)
    try:
        async def exercise():
            workers = [RecordingWorker("w0"), RecordingWorker("w1")]
            router = RolloutGroupRouter(workers)
            await router.run_group(_sample(), "diagnostic7-1", 1, 0)

        asyncio.run(exercise())
        # The constructor's configure_worker_logging call lifts this module
        # logger to INFO; the default root WARNING level would otherwise drop
        # the pair before any handler sees it.
        assert module_logger.level == logging.INFO
    finally:
        module_logger.removeHandler(handler)
    # Exactly one record per event through one handler: nothing is doubled.
    assert handler.messages == [
        "rl_group assigned group=diagnostic7-1 worker=1",
        "rl_group released group=diagnostic7-1 worker=1",
    ]


def test_construction_configures_worker_logging_once_in_a_clean_process():
    # A driver/worker process has no logging setup: simulate it in a clean
    # subprocess (under pytest the root logger always carries the capture
    # handler, so this path is only reachable out of process). Two router
    # constructions must still leave exactly one handler, and the pair is
    # printed exactly once in the bare-message shape.
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", _CLEAN_PROCESS_CODE],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    lines = [line for line in result.stderr.splitlines() if line.startswith("rl_group")]
    assert lines == [
        "rl_group assigned group=g1-1 worker=1",
        "rl_group released group=g1-1 worker=1",
    ]


def test_from_actor_builds_one_rank_slice_per_worker_and_uses_call_one():
    RolloutGroupRouter = _router_cls()

    async def exercise():
        mesh = _FakeActorMesh(3)
        router = RolloutGroupRouter.from_actor(mesh, 3)
        assert router.workers == 3
        assert mesh.flatten_calls == ["rank", "rank", "rank"]
        assert mesh.slice_calls == [0, 1, 2]

        sample = _sample()
        await router.run_group(sample, "g1-0", 1, 0)
        await router.run_group(sample, "g1-1", 1, 3)
        await router.run_group(sample, "diagnostic7-2", 2, 4)
        await router.run_group(sample, "g1-3", 1, 5)

        assert [len(rank.run_group.calls) for rank in mesh.ranks] == [2, 1, 1]
        assert mesh.ranks[0].run_group.calls[0][0] == (sample, "g1-0", 1, 0)
        assert mesh.ranks[1].run_group.calls[0][0] == (sample, "g1-1", 1, 3)
        assert mesh.ranks[2].run_group.calls[0][0] == (sample, "diagnostic7-2", 2, 4)
        assert mesh.ranks[0].run_group.calls[1][0] == (sample, "g1-3", 1, 5)
        # Every rank endpoint is addressed with call_one; the data-plane
        # broadcast path is never taken.
        assert all(rank.run_group.call_invocations == 0 for rank in mesh.ranks)
        assert router.active_groups == ()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "workers",
    [0, -1, True, False, 1.0, "2", None],
    ids=["zero", "negative", "true", "false", "float", "string", "none"],
)
def test_from_actor_rejects_invalid_worker_counts_before_touching_the_actor(workers):
    RolloutGroupRouter = _router_cls()
    mesh = _FakeActorMesh(2)
    with pytest.raises(ValueError, match="positive integer"):
        RolloutGroupRouter.from_actor(mesh, workers)
    assert mesh.flatten_calls == []
    assert mesh.slice_calls == []


def test_router_rejects_an_empty_worker_sequence():
    RolloutGroupRouter = _router_cls()
    with pytest.raises(ValueError, match="at least one worker"):
        RolloutGroupRouter(())
