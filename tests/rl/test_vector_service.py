"""CPU-only lifecycle and cancellation checks for the persistent simulator service."""

import asyncio
import threading

import pytest

from titaninfra.rl.environments.actor import EnvRemoteError
from titaninfra.rl.environments.message import EnvInit, EnvStep
from titaninfra.rl.environments.vector import ObservationBatch, TransitionBatch
from titaninfra.rl.services.vector import VectorEnvironmentService
from titaninfra.rl.types import RolloutStatus, Sample, SessionScore

SAMPLE = Sample("scene", ({"role": "user", "content": "task"},), {"scene_seed": 17, "private": "secret"})
ACTION = {"role": "assistant", "content": "[0.25, 1]"}


class Simulator:
    supports_partial_steps = True

    def __init__(self, *, pause=None):
        self.pause = pause
        self.entered = threading.Event()
        self.release = threading.Event()
        self.threads = []
        self.resets = []
        self.steps = []
        self.closes = 0
        self.fault = None

    def record(self, operation):
        self.threads.append(threading.get_ident())
        if self.pause == operation:
            self.pause = None
            self.entered.set()
            if not self.release.wait(5):
                raise TimeoutError("secret")
        if self.fault == operation:
            raise RuntimeError("secret")

    def reset(self, batch):
        self.resets.append(batch)
        self.record("reset")
        n = len(batch.slot_ids)
        return ObservationBatch(batch.slot_ids, ("ready",) * n, ("a" * 64,) * n)

    def step(self, batch):
        self.steps.append(batch)
        self.record("step")
        slots = batch.slot_ids
        values = tuple(row[0][0] for row in batch.actions)
        return TransitionBatch(
            slots[::-1] if self.fault == "order" else slots,
            tuple(f"slot {i}" for i in slots),
            tuple(f"{i + 1:064x}" for i in slots),
            values,
            (1,) * len(slots),
            tuple(v <= 0 for v in values),
            tuple(v < 0 for v in values),
        )

    def close(self):
        self.closes += 1
        self.record("close")


def test_factory_thread_full_batches_and_private_scores():
    engine = Simulator()

    def factory(device, capacity, /):
        assert (device, capacity) == ("cuda:0", 2)
        engine.record("build")
        return engine

    async def exercise():
        service = VectorEnvironmentService.from_factory(factory, device="cuda:0", capacity=2, batch_wait_seconds=60)
        try:
            async with asyncio.timeout(4):  # A full batch must not wait for the deadline.
                left, right = await asyncio.gather(
                    service.start_session("s1", SAMPLE, 7, "a"), service.start_session("s2", SAMPLE, 7, "b")
                )
                assert isinstance(left, EnvInit) and left == right
                assert left.messages == (*SAMPLE.messages, {"role": "user", "content": "ready"})
                assert left.initial_state_digest == "a" * 64 and "secret" not in repr(left.messages)
                (reset,) = engine.resets
                assert reset.scene_ids == ("scene", "scene") and reset.seeds == (17, 17)
                assert reset.slot_ids == (0, 1)
                # Reverse the caller order. The private receipt must follow the slot.
                b, a = await asyncio.gather(
                    service.step_session("s2", ACTION, "b", 1), service.step_session("s1", ACTION, "a", 1)
                )
                assert a == EnvStep(({"role": "user", "content": "slot 0"},), user_query=False)
                assert b.messages[0]["content"] == "slot 1"
                (step,) = engine.steps
                assert step.slot_ids == (1, 0) and step.actions == (((0.25, 1.0),),) * 2
                done, truncated = await asyncio.gather(
                    service.step_session("s1", {"content": "[0]"}, "a", 2),
                    service.step_session("s2", {"content": "[-1]"}, "b", 2),
                )
                assert done.done and not done.messages and done.status is RolloutStatus.COMPLETED
                assert (
                    truncated.done and not truncated.messages and truncated.status is RolloutStatus.TRUNCATED_MAX_TURNS
                )
                assert isinstance(await service.step_session("s1", ACTION, "a", 3), EnvRemoteError)
                left_score = await service.score_session("s1", 7, "a", 2)
                right_score = await service.score_session("s2", 7, "b", 2)
                for score in (left_score, right_score):
                    assert isinstance(score, SessionScore)
                    assert score.turn_count == 2 and score.physical_steps == 2
                    assert score.initial_state_digest == left.initial_state_digest
                    assert score.state_digest != score.initial_state_digest
                assert left_score == SessionScore(
                    "s1", "scene", 7, 2, 0.25, f"{1:064x}", physical_steps=2, initial_state_digest="a" * 64
                )
                assert right_score == SessionScore(
                    "s2", "scene", 7, 2, -0.75, f"{2:064x}", physical_steps=2, initial_state_digest="a" * 64
                )
        finally:
            assert await service.close_all_sessions() == 2
        assert await service.close_all_sessions() == 0 and engine.closes == 1
        assert len(set(engine.threads)) == 1 and engine.threads[0] != threading.get_ident()
        assert isinstance(await service.start_session("s1", SAMPLE, 7, "c"), EnvRemoteError)

    asyncio.run(exercise())


def test_partial_batch_input_rejections_and_external_turn_limit():
    async def exercise():
        engine = Simulator()
        service = VectorEnvironmentService(engine, capacity=3, batch_wait_seconds=0.002)
        try:
            for invalid in (True, -1, 0.5, "1"):
                bad = Sample("scene", SAMPLE.messages, {"scene_seed": invalid})
                assert isinstance(await service.start_session("s", bad, 0, "a"), EnvRemoteError)
            assert isinstance(await service.start_session("s", SAMPLE, True, "a"), EnvRemoteError)
            assert not engine.resets
            result = await asyncio.wait_for(service.start_session("s", Sample("x", SAMPLE.messages), 0, "a"), 2)
            assert isinstance(result, EnvInit) and engine.resets[0].seeds == (0,)
            assert isinstance(await service.start_session("s", SAMPLE, 0, "b"), EnvRemoteError)
            assert isinstance(await service.score_session("s", 0, "a", 0), EnvRemoteError)
            for raw in (
                None,
                "",
                "{}",
                "[[1]]",
                "[]",
                "[true]",
                '["1"]',
                "[1, null]",
                "[NaN]",
                "[1e400]",
                "[Infinity]",
            ):
                assert isinstance(await service.start_session("bad", SAMPLE, 0, "b"), EnvInit)
                rejected = await service.step_session("bad", {"content": raw}, "b", 1)
                assert rejected == EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
                assert isinstance(await service.score_session("bad", 0, "b", 1), EnvRemoteError)
                assert await service.close_session("bad", "b") is None
            for turn in (0, 2, True, 1.0):
                assert isinstance(await service.step_session("s", ACTION, "a", turn), EnvRemoteError)
            assert not engine.steps
            assert isinstance(await service.step_session("s", ACTION, "a", 1), EnvStep)
            assert isinstance(await service.step_session("s", ACTION, "a", 1), EnvRemoteError)
            for version, turn in ((1, 1), (False, 1), (0, True), (0, 2)):
                assert isinstance(await service.score_session("s", version, "a", turn), EnvRemoteError)
            assert isinstance(await service.score_session("s", 0, "a", 1), SessionScore)
            assert isinstance(await service.step_session("s", ACTION, "a", 2), EnvRemoteError)
            assert isinstance(await service.score_session("s", 0, "a", 1), EnvRemoteError)
            assert len(engine.steps) == 1
        finally:
            await service.close_all_sessions()

    asyncio.run(exercise())


@pytest.mark.parametrize("operation", ["reset", "step"])
def test_cancelled_work_drains_before_slot_reassignment(operation):
    async def exercise():
        engine = Simulator(pause=operation)
        service = VectorEnvironmentService(engine, capacity=1, batch_wait_seconds=0)
        try:
            if operation == "reset":
                running = asyncio.create_task(service.start_session("s", SAMPLE, 1, "old"))
            else:
                assert isinstance(await service.start_session("s", SAMPLE, 1, "old"), EnvInit)
                running = asyncio.create_task(service.step_session("s", ACTION, "old", 1))
            assert await asyncio.to_thread(engine.entered.wait, 2)
            assert isinstance(await service.step_session("s", ACTION, "old", 1), EnvRemoteError)
            assert isinstance(await service.start_session("s", SAMPLE, 1, "new"), EnvRemoteError)
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
            close = asyncio.create_task(service.close_session("s", "old"))
            waiting = asyncio.create_task(service.start_session("waiting", SAMPLE, 1, "nonce"))
            await asyncio.sleep(0)
            assert not close.done() and not waiting.done()
            assert isinstance(await service.start_session("full", SAMPLE, 1, "extra"), EnvRemoteError)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            successor = asyncio.create_task(service.start_session("other", SAMPLE, 2, "next"))
            await asyncio.sleep(0)
            assert len(engine.resets) == 1 and not successor.done()
            engine.release.set()
            assert await asyncio.wait_for(close, 2) is None
            assert isinstance(await asyncio.wait_for(successor, 2), EnvInit)
            assert await service.close_session("other", "next") is None
            assert isinstance(await service.start_session("s", SAMPLE, 3, "new"), EnvInit)
            assert isinstance(await service.step_session("s", ACTION, "old", 1), EnvRemoteError)
            assert isinstance(await service.close_session("s", "old"), EnvRemoteError)
            assert isinstance(await service.step_session("s", ACTION, "new", 1), EnvStep)
            assert isinstance(await service.score_session("s", 3, "old", 1), EnvRemoteError)
            score = await service.score_session("s", 3, "new", 1)
            assert isinstance(score, SessionScore)
            assert score.score == 0.25 and score.turn_count == score.physical_steps == 1
            assert [r.slot_ids for r in engine.resets] == [(0,)] * 3
        finally:
            engine.release.set()
            await service.close_all_sessions()

    asyncio.run(exercise())


def test_close_during_step_rejects_reply_and_drains_queued_starts():
    async def exercise():
        engine = Simulator(pause="step")
        service = VectorEnvironmentService(engine, capacity=1, batch_wait_seconds=0)
        try:
            await service.start_session("s", SAMPLE, 1, "first")
            step = asyncio.create_task(service.step_session("s", ACTION, "first", 1))
            assert await asyncio.to_thread(engine.entered.wait, 2)
            queued = asyncio.create_task(service.start_session("t", SAMPLE, 1, "second"))
            closing = asyncio.create_task(service.close_all_sessions())
            await asyncio.sleep(0)
            assert not closing.done() and not engine.closes
            assert isinstance(await queued, EnvRemoteError)
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
            engine.release.set()
            assert isinstance(await asyncio.wait_for(step, 2), EnvRemoteError)
            assert await asyncio.wait_for(service.close_all_sessions(), 2) == 0
            assert engine.closes == 1 and len(engine.resets) == 1
        finally:
            engine.release.set()
            await service.close_all_sessions()

    asyncio.run(exercise())


def test_bad_batch_or_engine_failure_exposes_no_private_data_and_slots_recover():
    async def exercise():
        engine = Simulator()
        service = VectorEnvironmentService(engine, capacity=2, batch_wait_seconds=0)
        try:
            for fault in ("reset", "step", "order"):
                engine.fault = fault
                starts = await asyncio.gather(*(service.start_session(s, SAMPLE, 1, s + fault) for s in ("s", "t")))
                if fault == "reset":
                    errors = starts
                else:
                    assert all(isinstance(r, EnvInit) for r in starts)
                    errors = await asyncio.gather(*(service.step_session(s, ACTION, s + fault, 1) for s in ("s", "t")))
                assert all(isinstance(r, EnvRemoteError) and "secret" not in repr(r) for r in errors)
                assert {r.kind for r in errors} == {"value_error" if fault == "order" else "error"}
            engine.fault = None
            assert isinstance(await service.start_session("s", SAMPLE, 1, "new"), EnvInit)
        finally:
            await service.close_all_sessions()

    asyncio.run(exercise())


def test_constructor_rejects_unsafe_adapters_and_invalid_limits():
    engine = Simulator()
    for capacity, wait in ((True, 0), (0, 0), (1, -0.1), (1, float("nan")), (1, float("inf")), (1, False)):
        with pytest.raises(ValueError):
            VectorEnvironmentService(engine, capacity=capacity, batch_wait_seconds=wait)
    engine.supports_partial_steps = 1
    with pytest.raises(ValueError, match="partial"):
        VectorEnvironmentService(engine, capacity=1, batch_wait_seconds=0)
    assert engine.closes == 1


def test_missing_engine_operation_closes_on_the_construction_thread():
    class Incomplete:
        supports_partial_steps = True

        def close(self):
            calls.append(("close", threading.get_ident()))

    def factory(device, capacity):
        calls.append(("build", threading.get_ident()))
        return Incomplete()

    calls = []
    with pytest.raises(ValueError, match="partial"):
        VectorEnvironmentService.from_factory(factory, device="cpu", capacity=1, batch_wait_seconds=0)
    assert calls == [("build", calls[0][1]), ("close", calls[0][1])]
    assert calls[0][1] != threading.get_ident()


def test_wrong_width_invalidates_the_private_score_without_an_engine_call():
    async def exercise():
        engine = Simulator()
        engine.action_dim = 2
        service = VectorEnvironmentService(engine, capacity=1, batch_wait_seconds=0)
        try:
            assert isinstance(await service.start_session("a", SAMPLE, 0, "lease"), EnvInit)
            assert isinstance(await service.step_session("a", ACTION, "lease", 1), EnvStep)
            rejected = await service.step_session("a", {"content": "[1]"}, "lease", 2)
            assert rejected == EnvStep(done=True, status=RolloutStatus.ERROR_PARSE)
            assert isinstance(await service.score_session("a", 0, "lease", 1), EnvRemoteError)
            assert len(engine.steps) == 1
        finally:
            await service.close_all_sessions()

    asyncio.run(exercise())


def test_single_slot_admits_a_whole_group_in_order_but_bounds_the_queue():
    async def exercise():
        engine = Simulator()
        service = VectorEnvironmentService.from_factory(
            lambda *_: engine, device="cpu", capacity=1, batch_wait_seconds=0, max_waiting=3
        )
        try:
            async with asyncio.timeout(4):
                ids = ("first", "second", "third", "last")
                starts = [asyncio.create_task(service.start_session(i, SAMPLE, 0, i)) for i in ids]
                assert isinstance(await starts[0], EnvInit)
                assert isinstance(await service.start_session("extra", SAMPLE, 0, "extra"), EnvRemoteError)
                for sid, start in zip(ids, starts, strict=True):
                    assert isinstance(await start, EnvInit)
                    assert await service.close_session(sid, sid) is None
                assert [reset.slot_ids for reset in engine.resets] == [(0,)] * 4
        finally:
            await service.close_all_sessions()

    asyncio.run(exercise())


def test_batch_cancellation_retires_only_the_cancelled_sibling():
    async def exercise():
        engine = Simulator(pause="step")
        service = VectorEnvironmentService(engine, capacity=2, batch_wait_seconds=0.002)
        try:
            a, b = await asyncio.gather(*(service.start_session(k, SAMPLE, 1, k) for k in ("a", "b")))
            assert isinstance(a, EnvInit) and isinstance(b, EnvInit)
            cancelled = asyncio.create_task(service.step_session("a", ACTION, "a", 1))
            survivor = asyncio.create_task(service.step_session("b", ACTION, "b", 1))
            assert await asyncio.to_thread(engine.entered.wait, 2)
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            # No slot is available until the entire simulator call returns. Timing out must dequeue the waiter.
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(service.start_session("c", SAMPLE, 2, "timeout"), 0.01)
            engine.release.set()
            assert isinstance(await asyncio.wait_for(survivor, 2), EnvStep)
            assert engine.steps[0].slot_ids == (0, 1)
            assert isinstance(await asyncio.wait_for(service.start_session("c", SAMPLE, 2, "retry"), 2), EnvInit)
            assert engine.resets[-1].slot_ids == (0,)
            # A new sibling with a different action width cannot spoil the survivor's rectangular batch.
            replies = await asyncio.gather(
                service.step_session("c", {"content": "[1]"}, "retry", 1),
                service.step_session("b", ACTION, "b", 2),
            )
            assert all(isinstance(result, EnvStep) for result in replies)
            assert [x.slot_ids for x in engine.steps[1:]] == [(0,), (1,)]
            assert (await service.score_session("b", 1, "b", 2)).score == 0.5
            assert (await service.score_session("c", 2, "retry", 1)).score == 1.0
        finally:
            engine.release.set()
            await service.close_all_sessions()

    asyncio.run(exercise())
