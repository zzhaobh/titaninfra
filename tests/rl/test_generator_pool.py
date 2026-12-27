"""Contracts for synchronous multi-replica generation and verification."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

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


@pytest.mark.parametrize("index", [-1, 2, True, 0.5])
def test_pool_rejects_invalid_initial_replica(index):
    from titaninfra.rl.services.generator_pool import GeneratorPool

    with pytest.raises(ValueError, match="first_replica"):
        GeneratorPool([_FakeGenerator("a"), _FakeGenerator("b")], first_replica=index)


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


def test_pool_pause_verify_and_probe_cover_every_replica_and_aggregate_evidence(caplog):
    async def exercise():
        generators = [_FakeGenerator("g0"), _FakeGenerator("g1")]
        pool = _pool(generators)
        receipt = object()
        await pool.pause(mode="wait", clear_cache=True)
        verification = await pool.verify_and_resume(2, receipt)
        probes = await pool.probe(2)
        return generators, receipt, verification, probes

    with caplog.at_level(logging.INFO, logger="titaninfra.rl.services.generator_pool"):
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
    records = [line.split() for line in caplog.messages if line.startswith("rl_weight_replica_probe ")]
    assert len(records) == len(generators)
    for index, record in enumerate(records):
        fields = dict(field.split("=", 1) for field in record[1:])
        assert fields["generator_index"] == str(index)
        assert fields["policy_version"] == "2"
        assert float(fields["probe_rpc_seconds"]) >= 0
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


@pytest.mark.parametrize("method", ["verify_and_resume", "restore"])
@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize("fault", ["stale", "label", "previous", "bool", "missing"])
def test_pool_binds_even_unanimous_evidence_to_the_requested_transition(method, replicas, fault):
    from unittest.mock import AsyncMock

    version = 1 if fault == "bool" else 3
    previous = version - 1 if method == "verify_and_resume" else 0
    expected = replace(_verification(version), previous_policy_version=previous)
    wrong = {
        "stale": _verification(version - 1),
        "label": replace(expected, weight_version="other"),
        "previous": replace(expected, previous_policy_version=previous + 1),
        "bool": replace(expected, policy_version=True),
        "missing": None,
    }[fault]
    generators = [_FakeGenerator(str(i)) for i in range(replicas)]
    for generator in generators:
        setattr(generator, method, AsyncMock(return_value=wrong))
    with pytest.raises((TypeError, RuntimeError), match="generator-0"):
        asyncio.run(getattr(_pool(generators), method)(version, object()))
    for generator in generators:
        getattr(generator, method).assert_awaited_once()


@pytest.mark.parametrize("method", ["verify_and_resume", "restore"])
def test_pool_rejects_incomplete_publication_before_resuming(method):
    from types import SimpleNamespace

    generators = [_FakeGenerator("a"), _FakeGenerator("b")]
    pool = _pool(generators)
    with pytest.raises(RuntimeError, match="covers 1 generators, expected 2"):
        asyncio.run(getattr(pool, method)(3, SimpleNamespace(num_generators=1)))
    assert all(not generator.calls for generator in generators)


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
    from titaninfra.rl.scheduling.controller import RunState, StepResult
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


def test_session_key_removes_only_a_trailing_numeric_turn_suffix():
    from titaninfra.rl.services.generator_pool import session_key_for_request_id

    assert session_key_for_request_id("g-turn-01-turn-2") == "g-turn-01"
    assert session_key_for_request_id("g-turn-x") == "g-turn-x"
    assert session_key_for_request_id("rl-probe-v1-3") == "rl-probe-v1-3"
    assert session_key_for_request_id("g-0-1-summary-0") == "g-0-1"
    assert session_key_for_request_id("g-0-1-turn-1-summary-2") == "g-0-1-turn-1"
    assert session_key_for_request_id("g-summary-x") == "g-summary-x"
    assert session_key_for_request_id("g-0-1-summary-0\n") == "g-0-1-summary-0\n"
    with pytest.raises(ValueError, match="session key"):
        session_key_for_request_id("-summary-0")


def test_policy_summary_requests_reuse_parent_lease_and_release_with_it():
    async def exercise():
        generators = [_FakeGenerator("g0"), _FakeGenerator("g1")]
        pool = _pool(generators)
        await pool.generate("g-0-1-turn-0", (1,))
        await pool.generate("g-0-1-summary-0", (2,))
        await pool.generate("g-0-1-turn-1", (3,))
        await pool.generate("g-1-2-turn-0", (4,))
        assert [call[1] for call in generators[0].calls] == [
            "g-0-1-turn-0", "g-0-1-summary-0", "g-0-1-turn-1",
        ]
        assert [call[1] for call in generators[1].calls] == ["g-1-2-turn-0"]
        assert pool.active_session_leases == ("g-0-1", "g-1-2")
        pool.release_session("g-0-1")
        pool.release_session("g-1-2")
        assert pool.active_session_leases == ()

    asyncio.run(exercise())


def test_session_key_rejects_empty_and_non_string_request_ids():
    from titaninfra.rl.services.generator_pool import session_key_for_request_id

    for bad_request_id in ("", None, 0, 1.5, b"g-0-1"):
        with pytest.raises(ValueError, match="nonempty string"):
            session_key_for_request_id(bad_request_id)


def test_turns_share_one_lease_and_new_sessions_keep_round_robin_balance():
    async def exercise():
        generators = [_FakeGenerator("g0"), _FakeGenerator("g1")]
        pool = _pool(generators)
        await pool.generate("g-0-1-turn-0", (1,))
        await pool.generate("g-0-1-turn-1", (2,))
        await pool.generate("g-1-2-turn-0", (3,))
        await pool.generate("g-1-2-turn-1", (4,))
        assert [call[1] for call in generators[0].calls] == ["g-0-1-turn-0", "g-0-1-turn-1"]
        assert [call[1] for call in generators[1].calls] == ["g-1-2-turn-0", "g-1-2-turn-1"]
        assert pool.active_session_leases == ("g-0-1", "g-1-2")
        pool.release_session("g-0-1")
        pool.release_session("g-0-1")
        pool.release_session("g-0-1-turn-1")
        pool.release_session("g-1-2")
        assert pool.active_session_leases == ()

    asyncio.run(exercise())


def test_new_sessions_advance_the_counter_only_on_acquire():
    async def exercise():
        generators = [_FakeGenerator("g0"), _FakeGenerator("g1")]
        pool = _pool(generators)
        await pool.generate("s-0-1-turn-0", (1,))
        await pool.generate("s-0-1-turn-1", (2,))
        await pool.generate("s-0-1-turn-2", (3,))
        await pool.generate("s-1-2-turn-0", (4,))
        await pool.generate("s-2-3-turn-0", (5,))
        return generators, pool

    generators, pool = asyncio.run(exercise())
    assert [call[1] for call in generators[0].calls] == [
        "s-0-1-turn-0",
        "s-0-1-turn-1",
        "s-0-1-turn-2",
        "s-2-3-turn-0",
    ]
    assert [call[1] for call in generators[1].calls] == ["s-1-2-turn-0"]
    assert pool.active_session_leases == ("s-0-1", "s-1-2", "s-2-3")


class _FailingGenerateGenerator(_FakeGenerator):
    def __init__(self, name, failure):
        super().__init__(name)
        self.failure = failure

    async def generate(self, request_id, token_ids, *, max_tokens=None):
        self.calls.append(("generate", request_id, tuple(token_ids), max_tokens))
        raise self.failure


def test_replica_failure_keeps_the_session_lease_and_never_fails_over():
    failure = RuntimeError("engine died mid generation")

    async def exercise():
        generators = [_FakeGenerator("g0"), _FailingGenerateGenerator("g1", failure)]
        pool = _pool(generators)
        await pool.generate("s-0-1-turn-0", (1,))
        with pytest.raises(RuntimeError) as first:
            await pool.generate("s-1-2-turn-0", (2,))
        assert first.value is failure
        with pytest.raises(RuntimeError) as second:
            await pool.generate("s-1-2-turn-1", (3,))
        assert second.value is failure
        assert [call[1] for call in generators[0].calls] == ["s-0-1-turn-0"]
        assert [call[1] for call in generators[1].calls] == ["s-1-2-turn-0", "s-1-2-turn-1"]
        assert pool.active_session_leases == ("s-0-1", "s-1-2")
        await pool.generate("s-2-3-turn-0", (4,))
        assert [call[1] for call in generators[0].calls] == ["s-0-1-turn-0", "s-2-3-turn-0"]

    asyncio.run(exercise())


def test_release_session_is_idempotent_local_and_never_calls_replicas():
    async def exercise():
        generators = [_FakeGenerator("g0"), _FakeGenerator("g1")]
        pool = _pool(generators)
        await pool.generate("s-0-1-turn-0", (1,))
        calls_before = [list(generator.calls) for generator in generators]
        pool.release_session("s-0-1")
        pool.release_session("s-0-1")
        pool.release_session("s-0-1-turn-0")
        pool.release_session("never-seen")
        pool.release_session("never-seen-turn-4")
        assert [list(generator.calls) for generator in generators] == calls_before
        assert pool.active_session_leases == ()
        await pool.generate("s-0-1-turn-1", (2,))
        return generators, pool

    generators, pool = asyncio.run(exercise())
    assert [call[1] for call in generators[0].calls] == ["s-0-1-turn-0"]
    assert [call[1] for call in generators[1].calls] == ["s-0-1-turn-1"]
    assert pool.active_session_leases == ("s-0-1",)


def test_single_replica_pool_keeps_sessions_on_the_only_replica():
    async def exercise():
        generator = _FakeGenerator("g0")
        pool = _pool([generator])
        await pool.generate("s-0-1-turn-0", (1,))
        await pool.generate("s-0-1-turn-1", (2,))
        assert pool.active_session_leases == ("s-0-1",)
        pool.release_session("s-0-1-turn-0")
        assert pool.active_session_leases == ()
        return generator

    generator = asyncio.run(exercise())
    assert [call[1] for call in generator.calls] == ["s-0-1-turn-0", "s-0-1-turn-1"]


def test_probe_generations_take_no_session_lease():
    async def exercise():
        generators = [_FakeGenerator("g0"), _FakeGenerator("g1")]
        pool = _pool(generators)
        probes = await pool.probe(2)
        assert pool.active_session_leases == ()
        return probes

    probes = asyncio.run(exercise())
    assert [probe.request_id for probe in probes] == ["g0-probe-v2", "g1-probe-v2"]


def test_session_lifecycle_logs_acquired_reused_and_released_once(caplog):
    logger_name = "titaninfra.rl.services.generator_pool"

    async def exercise():
        generators = [_FakeGenerator("g0"), _FakeGenerator("g1")]
        pool = _pool(generators)
        await pool.generate("s-0-1-turn-0", (1,))
        await pool.generate("s-0-1-turn-1", (2,))
        await pool.generate("s-1-2-turn-0", (3,))
        pool.release_session("s-0-1")
        pool.release_session("s-0-1")
        pool.release_session("never-seen")

    with caplog.at_level(logging.INFO, logger=logger_name):
        asyncio.run(exercise())
    messages = [
        record.getMessage() for record in caplog.records if record.name == logger_name
    ]
    assert messages == [
        "rl_session acquired session=s-0-1 request=s-0-1-turn-0 replica=0",
        "rl_session reused session=s-0-1 request=s-0-1-turn-1 replica=0",
        "rl_session acquired session=s-1-2 request=s-1-2-turn-0 replica=1",
        "rl_session released session=s-0-1 request=s-0-1 replica=0",
    ]


def test_generator_client_delegates_session_leases_to_its_local_pool():
    async def exercise():
        from titaninfra.rl.runtime.actors import _GeneratorClient

        actors = [_ActorHandle(_FakeGenerator("g0")), _ActorHandle(_FakeGenerator("g1"))]
        client = _GeneratorClient(actors)
        await client.generate("s-0-1-turn-0", (1,))
        await client.generate("s-0-1-turn-1", (2,))
        assert client.active_session_leases == ("s-0-1",)
        client.release_session("s-0-1-turn-1")
        client.release_session("s-0-1")
        assert client.active_session_leases == ()
        return actors

    actors = asyncio.run(exercise())
    assert [completion.request_id for completion in actors[0].service.completions] == [
        "s-0-1-turn-0",
        "s-0-1-turn-1",
    ]
    assert actors[1].service.completions == []


def test_session_key_uses_a_strict_string_end_for_the_turn_suffix():
    from titaninfra.rl.services.generator_pool import session_key_for_request_id

    # ``\Z`` anchors at the absolute end of the string: a trailing newline
    # defeats the strip, unlike ``$`` which would match before it.
    assert session_key_for_request_id("s-turn-3\n") == "s-turn-3\n"
    assert session_key_for_request_id("g-0-1-turn-12") == "g-0-1"
    # An ID that is nothing but the turn suffix would key to the empty
    # string; that is a loud error, not a valid session.
    with pytest.raises(ValueError, match="session key"):
        session_key_for_request_id("-turn-3")


def test_release_session_still_rejects_malformed_request_ids():
    pool = _pool([_FakeGenerator("g0")])

    for bad_request_id in ("", None, 1.5):
        with pytest.raises(ValueError, match="nonempty string"):
            pool.release_session(bad_request_id)
    assert pool.active_session_leases == ()


def test_concurrent_first_calls_of_one_session_acquire_one_lease(caplog):
    logger_name = "titaninfra.rl.services.generator_pool"

    async def exercise():
        generators = [_FakeGenerator("g0"), _FakeGenerator("g1")]
        pool = _pool(generators)
        await asyncio.gather(*[pool.generate("s-0-1-turn-0", (index,)) for index in range(8)])
        # The counter advanced exactly once for the contended session, so the
        # next new session lands on the second replica, not back on the first.
        await pool.generate("s-1-2-turn-0", (99,))
        return generators

    with caplog.at_level(logging.INFO, logger=logger_name):
        generators = asyncio.run(exercise())
    assert [call[1] for call in generators[0].calls] == ["s-0-1-turn-0"] * 8
    assert [call[1] for call in generators[1].calls] == ["s-1-2-turn-0"]
    messages = [
        record.getMessage() for record in caplog.records if record.name == logger_name
    ]
    assert messages == [
        "rl_session acquired session=s-0-1 request=s-0-1-turn-0 replica=0",
        *(["rl_session reused session=s-0-1 request=s-0-1-turn-0 replica=0"] * 7),
        "rl_session acquired session=s-1-2 request=s-1-2-turn-0 replica=1",
    ]


def test_configure_session_logging_emits_one_plain_line_in_a_clean_process():
    # A rollout worker is a fresh process with no logging setup: simulate it
    # in a clean subprocess (under pytest the root logger always carries the
    # capture handler, so this path is only reachable out of process).
    root = Path(__file__).resolve().parents[2]
    code = (
        "import logging\n"
        "from titaninfra.rl.services import generator_pool\n"
        "generator_pool._configure_session_logging()\n"
        "generator_pool._configure_session_logging()\n"
        "assert generator_pool.logger.level == logging.INFO\n"
        "assert len(generator_pool.logger.handlers) == 1\n"
        "assert generator_pool.logger.propagate is False\n"
        "generator_pool.logger.info("
        "'rl_session acquired session=s-0-1 request=s-0-1-turn-0 replica=0')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    # Exactly one emitted line, in the bare-message shape the sticky-session
    # verifier parses; a second configure call added no duplicate handler.
    session_lines = [
        line for line in result.stderr.splitlines() if "rl_session" in line
    ]
    assert session_lines == [
        "rl_session acquired session=s-0-1 request=s-0-1-turn-0 replica=0"
    ]


def test_configure_session_logging_leaves_existing_handler_paths_untouched(caplog):
    # With a handler already present (here: pytest's root capture handler,
    # standing in for any application-configured root) the seam must add
    # nothing and leave propagation alone, so caplog keeps working.
    from titaninfra.rl.services import generator_pool

    logger = generator_pool.logger
    with caplog.at_level(logging.INFO, logger=logger.name):
        before_handlers = list(logger.handlers)
        before_propagate = logger.propagate
        generator_pool._configure_session_logging()
        generator_pool._configure_session_logging()
        assert logger.handlers == before_handlers
        assert logger.propagate is before_propagate
        logger.info("rl_session acquired session=s-9-9 request=s-9-9-turn-0 replica=1")
    messages = [
        record.getMessage() for record in caplog.records if record.name == logger.name
    ]
    assert messages == [
        "rl_session acquired session=s-9-9 request=s-9-9-turn-0 replica=1"
    ]


def test_configure_session_logging_delegates_to_the_shared_worker_logging(monkeypatch):
    # The pool's session-logging seam is a thin delegation to the shared
    # worker-logging helper with the pool's own logger — the behavior pins
    # above stay the source of truth; this pins the wiring so the two worker
    # kinds can never drift apart.
    from titaninfra.rl.services import generator_pool

    calls = []
    monkeypatch.setattr(
        generator_pool,
        "configure_worker_logging",
        lambda logger: calls.append(logger),
    )
    generator_pool._configure_session_logging()
    assert calls == [generator_pool.logger]


def test_generator_client_init_configures_session_logging_before_building_pool(
    monkeypatch,
):
    from titaninfra.rl.runtime.actors import _GeneratorClient
    from titaninfra.rl.services import generator_pool

    calls = []
    sentinel_pool = object()
    monkeypatch.setattr(
        generator_pool,
        "_configure_session_logging",
        lambda: calls.append("configure"),
    )

    def fake_from_actors(actors, *, first_replica):
        assert first_replica == 0
        calls.append(("from_actors", actors))
        return sentinel_pool

    monkeypatch.setattr(generator_pool.GeneratorPool, "from_actors", fake_from_actors)
    actor = _ActorHandle(_FakeGenerator("g0"))

    client = _GeneratorClient(actor)

    assert calls == ["configure", ("from_actors", actor)]
    assert client._pool is sentinel_pool


@pytest.mark.parametrize("index", [0, 1])
def test_pool_names_replica_with_missing_verification(index):
    generators = [_FakeGenerator("a"), _FakeGenerator("b")]
    pool = _pool(generators)
    evidence = [_verification(1), _verification(1)]
    evidence[index] = None
    with pytest.raises(TypeError, match=rf"generator-{index}.*WeightVerification"):
        pool._aggregate(evidence)


@pytest.mark.parametrize("field", ["policy_version", "weight_version", "inventory_sha256"])
def test_full_verification_requires_identical_published_inventory(field):
    pool = _pool([_FakeGenerator("a"), _FakeGenerator("b")])
    valid = replace(_verification(1), inventory_sha256="a" * 64)
    assert pool._aggregate([valid, valid]).inventory_sha256 == "a" * 64
    bad = replace(valid, **{field: {"policy_version": 2, "weight_version": "2", "inventory_sha256": "b" * 64}[field]})
    with pytest.raises(RuntimeError, match="generator-1"):
        pool._aggregate([valid, bad])


class _GatedGenerate:
    def __init__(self, replica, starts, routes=None):
        self.replica = replica
        self.starts = starts
        self.routes = routes

    async def generate(self, request_id, token_ids, **kwargs):
        gate = asyncio.get_running_loop().create_future()
        completion = replace(_completion(request_id), routed_experts=self.routes)
        self.starts.put_nowait((self.replica, completion, gate))
        await gate
        return completion


def _capacity_pool(limit, *, first_replica=0, routes=None, via_actors=False):
    from titaninfra.rl.services.generator_pool import GeneratorPool

    starts = asyncio.Queue()
    replicas = [_GatedGenerate(i, starts, routes) for i in range(2)]
    if via_actors:
        pool = GeneratorPool.from_actors(
            [_ActorHandle(replica) for replica in replicas], first_replica=first_replica, max_inflight=limit
        )
    else:
        pool = GeneratorPool(replicas, first_replica=first_replica, max_inflight=limit)
    return pool, starts


async def _started(starts, replica, request):
    index, completion, gate = await asyncio.wait_for(starts.get(), timeout=1)
    assert (index, completion.request_id) == (replica, request)
    return completion, gate


@pytest.mark.parametrize("via_actors", [False, True])
def test_capacity_pool_overlapping_groups_keep_filling_the_fast_replica(via_actors):
    import io

    import numpy as np

    from titaninfra.rl.expert_replay import RoutedExpertsArtifact

    stream = io.BytesIO()
    np.save(stream, np.zeros((2, 1, 1), dtype=np.uint8), allow_pickle=False)
    routes = RoutedExpertsArtifact(stream.getvalue(), (2, 1, 1), "uint8")

    async def exercise():
        pool, starts = _capacity_pool(2, routes=routes, via_actors=via_actors)
        group_a = [asyncio.create_task(pool.generate(f"batch-a-{i}-turn-0", (1,))) for i in range(2)]
        _, slow = await _started(starts, 0, "batch-a-0-turn-0")
        fast, available = await _started(starts, 1, "batch-a-1-turn-0")
        group_b = [asyncio.create_task(pool.generate(f"batch-b-{i}-turn-0", (1,))) for i in range(3)]
        for i, request in enumerate(group_b):
            available.set_result(None)
            selected, available = await _started(starts, 1, f"batch-b-{i}-turn-0")
            assert not request.done()
            assert not slow.done()
        available.set_result(None)
        assert await group_b[-1] is selected
        assert selected.routed_experts is routes
        assert await group_a[1] is fast
        slow.set_result(None)
        await asyncio.gather(*group_a, *group_b)

    asyncio.run(exercise())


@pytest.mark.parametrize("limit", [None, 1])
def test_disabled_session_logging_keeps_routing_and_release(monkeypatch, limit):
    from types import SimpleNamespace

    from titaninfra.rl.runtime.actors import _GeneratorClient
    from titaninfra.rl.services import generator_pool

    def unexpected(*args, **kwargs):
        pytest.fail("logging disabled")

    monkeypatch.setattr(generator_pool, "_configure_session_logging", unexpected)
    monkeypatch.setattr(generator_pool.logger, "info", unexpected)
    monkeypatch.setattr(generator_pool, "time", SimpleNamespace(monotonic_ns=unexpected))
    client = _GeneratorClient(
        _ActorHandle(_FakeGenerator("g0")), max_inflight=limit, trace_credits=True, log_sessions=False
    )
    pool = client._pool
    for turn in range(2):
        request = f"s-0-1-turn-{turn}"
        assert asyncio.run(pool.generate(request, (1,))).request_id == request
        assert pool.active_session_leases == ("s-0-1",)
    pool.release_session("s-0-1")
    assert not pool.active_session_leases
    if limit is not None:
        assert pool._inflight == [0]


def test_credit_tracing_is_opt_in(monkeypatch):
    from types import SimpleNamespace

    from titaninfra.rl.services import generator_pool

    def unexpected(*args, **kwargs):
        raise AssertionError("disabled credit tracing ran")

    reservations = []

    def count(values):
        reservations.append(tuple(values))
        return sum(values)

    monkeypatch.setattr(generator_pool, "time", SimpleNamespace(monotonic_ns=unexpected))
    monkeypatch.setattr(generator_pool, "sum", count, raising=False)
    pool = generator_pool.GeneratorPool([_FakeGenerator("a")], max_inflight=1)
    monkeypatch.setattr(pool, "_log_credit", unexpected)
    assert asyncio.run(pool.generate("g1-0-0-1", (1,))).request_id == "g1-0-0-1"
    assert reservations == [(0,)]
    assert pool._inflight == [0]


def test_request_ready_precedes_sticky_credit_wait_and_records_cancellation(monkeypatch):
    from types import SimpleNamespace

    from titaninfra.rl.services import generator_pool

    events = []
    ticks = iter(range(100, 111))

    def observe(message, *args):
        if message.startswith("rl_request "):
            events.append(message % args)

    monkeypatch.setattr(generator_pool, "time", SimpleNamespace(monotonic_ns=ticks.__next__))
    monkeypatch.setattr(generator_pool.logger, "info", observe)

    async def exercise():
        starts = asyncio.Queue()
        pool = generator_pool.GeneratorPool.from_actors(
            [_ActorHandle(_GatedGenerate(i, starts)) for i in range(2)], max_inflight=2, trace_credits=True
        )
        first = asyncio.create_task(pool.generate("g1-0-0-1-turn-0", (1,)))
        _, gate = await _started(starts, 0, "g1-0-0-1-turn-0")
        waiting = asyncio.create_task(pool.generate("g1-0-0-1-turn-1", (2,)))
        cancelled = asyncio.create_task(pool.generate("g1-0-0-1-summary-0", (3,)))
        await asyncio.sleep(0)
        assert starts.empty() and pool._inflight == [1, 0]
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        gate.set_result(None)
        await first
        completion, next_gate = await _started(starts, 0, "g1-0-0-1-turn-1")
        next_gate.set_result(None)
        assert await waiting is completion
        pool.release_session("g1-0-0-1")
        active = asyncio.create_task(pool.generate("g1-1-0-2", (4,)))
        _, cancelled_gate = await _started(starts, 1, "g1-1-0-2")
        active.cancel()
        with pytest.raises(asyncio.CancelledError):
            await active
        assert cancelled_gate.cancelled()
        pool.release_session("g1-1-0-2")
        assert not pool.active_session_leases and pool._inflight == [0, 0]

    asyncio.run(exercise())
    assert len(events) == 7
    assert events[0] == (
        "rl_request admitted monotonic_ns=101 request=g1-0-0-1-turn-0 replica=0 inflight=1 replica_inflight=1 "
        "limit=2 replica_limit=1 new_session=1 ready_ns=100 pinned_replica=-1"
    )
    assert events[1] == (
        "rl_request cancelled_before_admission monotonic_ns=104 request=g1-0-0-1-summary-0 "
        "ready_ns=103 pinned_replica=0"
    )
    assert events[2].startswith("rl_request returned monotonic_ns=105 request=g1-0-0-1-turn-0 ")
    assert events[3].startswith("rl_request admitted monotonic_ns=106 request=g1-0-0-1-turn-1 replica=0 ")
    assert events[3].endswith("new_session=0 ready_ns=102 pinned_replica=0")
    assert events[4].startswith("rl_request returned monotonic_ns=107 request=g1-0-0-1-turn-1 ")
    assert events[4].endswith(" outcome=ok")
    assert events[6].startswith("rl_request returned monotonic_ns=110 request=g1-1-0-2 ")
    assert events[6].endswith(" outcome=cancelled")


def test_capacity_pool_honors_sticky_waiters_without_blocking_an_idle_replica():
    async def exercise():
        pool, starts = _capacity_pool(2)
        first = asyncio.create_task(pool.generate("sticky-turn-0", (1,)))
        _, initial = await _started(starts, 0, "sticky-turn-0")
        initial.set_result(None)
        await first

        occupied = asyncio.create_task(pool.generate("sticky-turn-1", (1,)))
        _, gate = await _started(starts, 0, "sticky-turn-1")
        blocked = asyncio.create_task(pool.generate("sticky-summary-0", (1,)))
        independent = asyncio.create_task(pool.generate("new-turn-0", (1,)))
        _, other = await _started(starts, 1, "new-turn-0")
        assert not blocked.done()
        other.set_result(None)
        await independent
        assert starts.empty()
        gate.set_result(None)
        _, sticky = await _started(starts, 0, "sticky-summary-0")
        sticky.set_result(None)
        await asyncio.gather(occupied, blocked)
        pool.release_session("sticky-turn-0")
        assert pool.active_session_leases == ("new",)

    asyncio.run(exercise())


def test_capacity_pool_waiting_first_turns_claim_the_same_lease_after_wakeup():
    async def exercise():
        pool, starts = _capacity_pool(2)
        blocker_zero = asyncio.create_task(pool.generate("block-zero-turn-0", (1,)))
        _, zero = await _started(starts, 0, "block-zero-turn-0")
        blocker_one = asyncio.create_task(pool.generate("block-one-turn-0", (1,)))
        _, one = await _started(starts, 1, "block-one-turn-0")
        same = [asyncio.create_task(pool.generate(f"same-turn-{i}", (1,))) for i in range(2)]
        await asyncio.sleep(0)
        assert "same" not in pool.active_session_leases
        one.set_result(None)
        _, first = await _started(starts, 1, "same-turn-0")
        zero.set_result(None)
        await blocker_zero
        assert starts.empty() and not same[1].done()
        first.set_result(None)
        _, second = await _started(starts, 1, "same-turn-1")
        second.set_result(None)
        await asyncio.gather(blocker_one, *same)

    asyncio.run(exercise())


def test_capacity_pool_returns_global_credit_after_error_and_cancellation():
    async def exercise():
        pool, starts = _capacity_pool(3, first_replica=1)
        active = [asyncio.create_task(pool.generate(f"active-{i}", (1,))) for i in range(3)]
        _, first = await _started(starts, 1, "active-0")
        _, second = await _started(starts, 0, "active-1")
        _, third = await _started(starts, 1, "active-2")
        waiting = asyncio.create_task(pool.generate("cancel-before-reserve", (1,)))
        successor = asyncio.create_task(pool.generate("successor", (1,)))
        await asyncio.sleep(0)
        assert starts.empty()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert "cancel-before-reserve" not in pool.active_session_leases

        active[1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await active[1]
        assert second.cancelled()
        _, next_gate = await _started(starts, 0, "successor")
        failure = RuntimeError("generator failed")
        first.set_exception(failure)
        with pytest.raises(RuntimeError) as error:
            await active[0]
        assert error.value is failure

        followup = asyncio.create_task(pool.generate("active-0-turn-1", (1,)))
        _, same_gpu = await _started(starts, 1, "active-0-turn-1")
        for gate in (third, next_gate, same_gpu):
            gate.set_result(None)
        await asyncio.gather(active[2], successor, followup)

    asyncio.run(exercise())


def test_pool_without_capacity_limit_remains_unbounded_round_robin():
    async def exercise():
        pool, starts = _capacity_pool(None, first_replica=1)
        pending = [asyncio.create_task(pool.generate(f"request-{i}", (1,))) for i in range(5)]
        admitted = [await _started(starts, (i + 1) % 2, f"request-{i}") for i in range(5)]
        for _, gate in admitted:
            gate.set_result(None)
        completed = await asyncio.gather(*pending)
        assert all(response is original for response, (original, _) in zip(completed, admitted, strict=True))

    asyncio.run(exercise())


@pytest.mark.parametrize("limit", [True, 0, -1, 1.5, "2"])
def test_pool_rejects_invalid_capacity(limit):
    from titaninfra.rl.services.generator_pool import GeneratorPool

    with pytest.raises(ValueError, match="max_inflight"):
        GeneratorPool([_FakeGenerator("g")], max_inflight=limit)


def test_capacity_pool_prefers_less_loaded_replica_even_when_cursor_has_room():
    async def exercise():
        pool, starts = _capacity_pool(4)
        slow = asyncio.create_task(pool.generate("slow", (1,)))
        _, slow_gate = await _started(starts, 0, "slow")
        fast = asyncio.create_task(pool.generate("fast", (1,)))
        _, fast_gate = await _started(starts, 1, "fast")
        fast_gate.set_result(None)
        await fast
        # Round-robin cursor points at replica 0, which still has one credit.
        next_task = asyncio.create_task(pool.generate("next", (1,)))
        _, next_gate = await _started(starts, 1, "next")
        slow_gate.set_result(None)
        next_gate.set_result(None)
        await asyncio.gather(slow, next_task)

    asyncio.run(exercise())
