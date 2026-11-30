"""Contracts for synchronous multi-replica generation and verification."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field, replace

import pytest

from titaninfra.rl.types import Completion, WeightVerification


def _completion(request_id: str, version: int = 0) -> Completion:
    return Completion(
        token_ids=(11, 12),
        behavior_logprobs=(-0.1, -0.2),
        finish_reason="stop",
        policy_version=version,
        message={"role": "assistant", "content": "ok"},
        request_id=request_id,
    )


def _verification(version: int, *, changed: int = 2) -> WeightVerification:
    return WeightVerification(
        policy_version=version,
        previous_policy_version=version - 1,
        weight_version=str(version),
        checksum_count=4,
        changed=changed,
        unchanged=4 - changed,
        changed_keys=("weight.a", "weight.b")[:changed],
        added=(),
        removed=(),
    )


@dataclass
class _FakeGenerator:
    name: str
    fail_verify: bool = False
    fail_hibernate: Exception | None = None
    calls: list[tuple] = field(default_factory=list)
    completions: list[Completion] = field(default_factory=list)

    async def generate(self, request_id, token_ids, *, max_tokens=None):
        self.calls.append(("generate", request_id, tuple(token_ids), max_tokens))
        completion = _completion(request_id)
        self.completions.append(completion)
        return completion

    async def pause(self, mode="abort", *, clear_cache=True):
        self.calls.append(("pause", mode, clear_cache))

    async def verify_and_resume(self, version, receipt):
        self.calls.append(("verify_and_resume", version, receipt))
        if self.fail_verify:
            raise RuntimeError(f"{self.name} checksum mismatch")
        return _verification(version)

    async def restore(self, version, receipt):
        self.calls.append(("restore", version, receipt))
        return replace(_verification(version), previous_policy_version=0)

    async def probe(self, version):
        request_id = f"{self.name}-probe-v{version}"
        self.calls.append(("probe", version))
        return _completion(request_id, version)

    async def hibernate(self):
        self.calls.append(("hibernate",))
        if self.fail_hibernate is not None:
            raise self.fail_hibernate

    async def wake_for_publish(self):
        self.calls.append(("wake_for_publish",))

    async def complete_wakeup(self):
        self.calls.append(("complete_wakeup",))


def _pool(generators):
    from titaninfra.rl.services.generator_pool import GeneratorPool

    return GeneratorPool(generators)


def test_pool_routes_sixteen_requests_round_robin_without_rebuilding_completions():
    async def exercise():
        generators = [_FakeGenerator("g0"), _FakeGenerator("g1")]
        pool = _pool(generators)
        completions = [
            await pool.generate(f"request-{index}", (100 + index,))
            for index in range(16)
        ]
        return generators, completions

    generators, completions = asyncio.run(exercise())
    assert [len(generator.completions) for generator in generators] == [8, 8]
    assert [
        [completion.request_id for completion in generator.completions]
        for generator in generators
    ] == [
        [f"request-{index}" for index in range(0, 16, 2)],
        [f"request-{index}" for index in range(1, 16, 2)],
    ]
    for index, completion in enumerate(completions):
        assert completion is generators[index % 2].completions[index // 2]


def test_pool_pause_verify_and_probe_cover_every_replica_and_aggregate_evidence():
    async def exercise():
        generators = [_FakeGenerator("g0"), _FakeGenerator("g1")]
        pool = _pool(generators)
        receipt = object()
        await pool.pause(mode="wait", clear_cache=True)
        verification = await pool.verify_and_resume(2, receipt)
        probes = await pool.probe(2)
        return generators, receipt, verification, probes

    generators, receipt, verification, probes = asyncio.run(exercise())
    from titaninfra.rl.types import PoolWeightVerification

    assert isinstance(verification, PoolWeightVerification)
    assert verification.policy_version == 2
    assert verification.previous_policy_version == 1
    assert verification.weight_version == "2"
    assert verification.checksum_count == 8
    assert verification.changed == 4
    assert verification.unchanged == 4
    assert verification.changed_keys == (
        "generator-0:weight.a",
        "generator-0:weight.b",
        "generator-1:weight.a",
        "generator-1:weight.b",
    )
    assert [item.generator_index for item in verification.replicas] == [0, 1]
    assert len(probes) == 2
    assert [probe.request_id for probe in probes] == ["g0-probe-v2", "g1-probe-v2"]
    for index, generator in enumerate(generators):
        assert generator.calls[0] == ("pause", "wait", True)
        assert generator.calls[1] == ("verify_and_resume", 2, receipt)
        assert generator.calls[1][2] is receipt
        assert generator.calls[2] == ("probe", 2)


def test_pool_restore_uses_the_same_per_replica_evidence_contract():
    async def exercise():
        pool = _pool([_FakeGenerator("g0"), _FakeGenerator("g1")])
        return await pool.restore(3, object())

    verification = asyncio.run(exercise())
    assert verification.policy_version == 3
    assert verification.previous_policy_version == 0
    assert len(verification.replicas) == 2


def test_pool_verification_failure_is_terminal_and_names_the_failed_replica():
    generators = [_FakeGenerator("g0"), _FakeGenerator("g1", fail_verify=True)]

    with pytest.raises(RuntimeError, match="generator-1.*checksum mismatch"):
        asyncio.run(_pool(generators).verify_and_resume(1, object()))
    assert [generator.calls[0][0] for generator in generators] == [
        "verify_and_resume",
        "verify_and_resume",
    ]


def test_pool_rejects_an_empty_replica_set():
    with pytest.raises(ValueError, match="at least one"):
        _pool([])


def test_pool_fans_out_sleep_phase_methods_to_every_replica():
    async def exercise():
        generators = [_FakeGenerator(f"g{index}") for index in range(4)]
        pool = _pool(generators)
        await pool.hibernate()
        await pool.wake_for_publish()
        await pool.complete_wakeup()
        return generators

    generators = asyncio.run(exercise())
    for generator in generators:
        assert generator.calls == [
            ("hibernate",),
            ("wake_for_publish",),
            ("complete_wakeup",),
        ]


def test_pool_hibernate_failure_is_aggregated_and_names_the_failed_replica():
    failure = RuntimeError("engine exploded mid hibernate")
    generators = [
        _FakeGenerator("g0"),
        _FakeGenerator("g1"),
        _FakeGenerator("g2", fail_hibernate=failure),
        _FakeGenerator("g3"),
    ]

    with pytest.raises(RuntimeError, match="generator-2 hibernate failed") as exc_info:
        asyncio.run(_pool(generators).hibernate())

    assert exc_info.value.__cause__ is failure
    # The fan-out still waited for every replica before raising.
    assert ("hibernate",) in generators[3].calls


def test_facade_serializes_every_replica_probe_and_verification():
    from titaninfra.rl.controller import RunState, StepResult
    from titaninfra.rl.trainer import _step_record
    from titaninfra.rl.types import PoolWeightVerification

    replica = replace(_verification(1), generator_index=0)
    verification = PoolWeightVerification(
        **asdict(_verification(1)),
        replicas=(replica,),
    )
    result = StepResult(
        state=RunState.COMMITTED,
        committed_version=1,
        accepted=16,
        excluded=0,
        pending=0,
        optimizer_updated=True,
        weight_verification=verification,
        probe=(_completion("g0-probe", 1), _completion("g1-probe", 1)),
    )

    record = _step_record(0, (), result)
    assert record["weight_verification"]["replicas"][0]["generator_index"] == 0
    assert [probe["request_id"] for probe in record["probe"]] == ["g0-probe", "g1-probe"]
    assert all(probe["policy_version"] == 1 for probe in record["probe"])
    assert record["weight_ulp_metrics"] is None  # trailing default, serialized verbatim


def test_single_replica_pool_preserves_existing_return_shapes():
    async def exercise():
        pool = _pool([_FakeGenerator("g0")])
        verification = await pool.verify_and_resume(1, object())
        probe = await pool.probe(1)
        return verification, probe

    verification, probe = asyncio.run(exercise())
    assert type(verification) is WeightVerification
    assert isinstance(probe, Completion)


class _ActorEndpoint:
    def __init__(self, actor, method: str):
        self.actor = actor
        self.method = method

    async def call_one(self, *args, **kwargs):
        return await getattr(self.actor.service, self.method)(*args, **kwargs)


class _ActorHandle:
    def __init__(self, service):
        self.service = service
        self.generate = _ActorEndpoint(self, "generate")
        self.hibernate = _ActorEndpoint(self, "hibernate")
        self.wake_for_publish = _ActorEndpoint(self, "wake_for_publish")
        self.complete_wakeup = _ActorEndpoint(self, "complete_wakeup")

    def flatten(self, dimension):
        assert dimension == "rank"
        return self

    def slice(self, **coordinates):
        assert coordinates == {"rank": 0}
        return self


def test_pool_from_actor_handles_routes_to_rank_zero_endpoints():
    async def exercise():
        from titaninfra.rl.services.generator_pool import GeneratorPool

        actors = [_ActorHandle(_FakeGenerator("g0")), _ActorHandle(_FakeGenerator("g1"))]
        pool = GeneratorPool.from_actors(actors)
        return actors, await pool.generate("request-0", (1,)), await pool.generate("request-1", (2,))

    actors, first, second = asyncio.run(exercise())
    assert first.request_id == "request-0"
    assert second.request_id == "request-1"
    assert [actor.service.completions[0].request_id for actor in actors] == [
        "request-0",
        "request-1",
    ]


def test_pool_from_actor_handles_routes_sleep_methods_to_rank_zero_endpoints():
    async def exercise():
        from titaninfra.rl.services.generator_pool import GeneratorPool

        actors = [_ActorHandle(_FakeGenerator("g0")), _ActorHandle(_FakeGenerator("g1"))]
        pool = GeneratorPool.from_actors(actors)
        await pool.hibernate()
        await pool.wake_for_publish()
        await pool.complete_wakeup()
        return actors

    actors = asyncio.run(exercise())
    for actor in actors:
        assert actor.service.calls == [
            ("hibernate",),
            ("wake_for_publish",),
            ("complete_wakeup",),
        ]


class _CancellingProbeGenerator(_FakeGenerator):
    def __init__(self, name, started_event, started_requests):
        super().__init__(name)
        self.started_event = started_event
        self.started_requests = started_requests
        self.cancelled = []

    async def probe(self, version):
        self.started_requests.append(self.name)
        if len(self.started_requests) == 2:
            self.started_event.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.append(version)
            raise
        return _completion(f"{self.name}-probe", version)


def test_pool_cancellation_waits_for_every_inflight_replica():
    async def exercise():
        started = asyncio.Event()
        started_requests = []
        generators = [
            _CancellingProbeGenerator("g0", started, started_requests),
            _CancellingProbeGenerator("g1", started, started_requests),
        ]
        pool = _pool(generators)
        task = asyncio.create_task(pool.probe(1))
        await started.wait()
        await asyncio.sleep(0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        assert [generator.cancelled for generator in generators] == [[1], [1]]

    asyncio.run(exercise())


class _GatedCleanupProbeGenerator(_FakeGenerator):
    """Probe whose cancellation cleanup spans several extra loop turns.

    Distinguishes "the CancelledError was delivered" (``cancel_received``)
    from "the asynchronous cleanup actually finished" (``cleanup_done``): a
    pool that returns after merely cancelling the replica tasks would leave
    ``cleanup_done`` unset when the caller resumes.
    """

    def __init__(self, name, started_event, started_requests):
        super().__init__(name)
        self.started_event = started_event
        self.started_requests = started_requests
        self.cancel_received = asyncio.Event()
        self.cleanup_done = asyncio.Event()

    async def probe(self, version):
        self.started_requests.append(self.name)
        if len(self.started_requests) == 2:
            self.started_event.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancel_received.set()
            # Async cleanup: several extra loop turns before the replica settles.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.cleanup_done.set()
            raise
        return _completion(f"{self.name}-probe", version)


def test_pool_cancellation_drains_replica_cleanup_before_returning():
    async def exercise():
        started = asyncio.Event()
        started_requests = []
        generators = [
            _GatedCleanupProbeGenerator("g0", started, started_requests),
            _GatedCleanupProbeGenerator("g1", started, started_requests),
        ]
        pool = _pool(generators)
        task = asyncio.create_task(pool.probe(1))
        await started.wait()
        await asyncio.sleep(0)
        task.cancel()
        # The replicas received the cancellation and are mid-cleanup, so the
        # pool must not have returned yet.
        await asyncio.sleep(0)
        assert all(generator.cancel_received.is_set() for generator in generators)
        assert not task.done()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The CancelledError reaches the caller only after every replica's
        # multi-turn cleanup has settled — cancellation delivery and cleanup
        # completion are observably different moments.
        for generator in generators:
            assert generator.cancel_received.is_set()
            assert generator.cleanup_done.is_set()

    asyncio.run(exercise())
