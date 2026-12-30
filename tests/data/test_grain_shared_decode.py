"""Control the existing pool's completion order while exercising the real local transport."""

import os
import selectors
import socket
from collections import Counter, deque
from concurrent.futures import Future
from contextlib import ExitStack, closing, contextmanager
from queue import Queue
from types import SimpleNamespace

import pytest
import torch

from tests.data.test_split_decode import _jpeg, _qwen_config
from titaninfra.data.grain_documents import ImageTask, Occurrence, decode_image_task
from titaninfra.data.grain_shared_decode import SharedDecode, _Job

_LINUX = pytest.mark.skipif(
    not (hasattr(os, "memfd_create") and hasattr(socket, "SO_PEERCRED") and hasattr(socket, "send_fds")),
    reason="sharing requires Linux sealed memfds and Unix peer credentials",
)
_OCCURRENCE = Occurrence("snap", "stream", 2, 7, 4)


def _image(index):
    return ImageTask(_OCCURRENCE, index, _jpeg(("red", "green", "blue", "black")[index % 4]), [64, 32])


def _decoder(
    rank, queue, *, numa=0, host="host", identity="media", config=None, max_bytes=1 << 20, max_pixels=65536, slots=1,
    cpus=(), launcher_cpus=(), training_cpus=(),
):
    def submit(task):
        future = Future()
        queue.put((task, future))
        return future

    stream = SimpleNamespace(
        source=SimpleNamespace(digest="snap"), identity=identity, config=config or _qwen_config("fixture"),
    )
    return SharedDecode(
        rank=rank, host=host, numa=numa, submit_local=submit, streams={"stream": stream},
        slots=slots, max_bytes=max_bytes, max_pixels=max_pixels,
        cpus=cpus, launcher_cpus=launcher_cpus, training_cpus=training_cpus,
    )


@contextmanager
def _pair(*, other=None, **kwargs):
    local, remote = Queue(), Queue()
    with (
        closing(_decoder(0, local, **kwargs)) as a,
        closing(_decoder(1, remote, **{**kwargs, **(other or {})})) as b,
    ):
        endpoints = [a.endpoint, b.endpoint]
        a.bind(endpoints)
        b.bind(endpoints)
        yield a, b, local, remote


def _complete(item, config=None):
    task, future = item
    result = decode_image_task(task, config or _qwen_config("fixture"))
    assert result[2][1] is None
    future.set_result(result)
    return result


def _assert_drained(*schedulers):
    for scheduler in schedulers:
        stats = scheduler.stats()
        assert stats["in_flight_bytes"] == stats["in_flight_pixels"] == stats["outstanding"] == 0


def test_ready_snapshot_reserves_unanswered_pulls_and_refills_locally_first(monkeypatch):
    # Freeze the event loop between a pull and its reply. A newer availability
    # snapshot can arrive while that pull is still travelling to the owner.
    local = Queue()
    with closing(_decoder(0, local, slots=4, numa=None)) as executor:
        executor._order = deque([1, 2])
        executor._sockets = {1: object(), 2: object()}
        executor._offers = Counter({2: 2})
        executor._pulls = Counter({1: 1})
        executor._active = {}
        executor._announced = 0
        executor._local = deque()
        executor._pending = deque([_Job(0, 0, _image(0), Future())])
        sent = []

        def send(rank, header):
            sent.append((rank, header))
            return True

        monkeypatch.setattr(executor, "_send_to", send)
        monkeypatch.setattr(socket, "recv_fds", lambda *_: (b'["ready",2]', [], 0, None), raising=False)
        executor._receive(1)
        assert executor._offers[1] == 1
        executor._schedule()
        assert local.get_nowait()[0].index == 0
        assert sent == [(1, ["pull"]), (2, ["pull"])]
        assert executor._pulls == {1: 2, 2: 1}
        assert len(executor._active) + sum(executor._pulls.values()) == executor.slots
        # A competing executor drained rank 2. Its stale offer cannot
        # consume the newly released slot before the next ready packet.
        monkeypatch.setattr(socket, "recv_fds", lambda *_: (b'["empty"]', [], 0, None))
        executor._receive(2)
        executor._schedule()
        assert executor._pulls[2] == executor._offers[2] == 0
        assert len(sent) == 2


@pytest.mark.parametrize("lost, reserved", [(1, False), (2, False), (1, True)])
def test_failed_ready_broadcast_reclaims_last_jobs_before_next_poll(lost, reserved, monkeypatch):
    # A local completion and pulls for the last images arrived in one event
    # batch. The peers disconnect after taking the images, before ready(0).
    local = Queue()
    with ExitStack() as stack:
        owner = stack.enter_context(closing(_decoder(0, local, numa=None)))
        owner.endpoint = {"streams": {"stream": "media"}}
        owner._selector = stack.enter_context(selectors.DefaultSelector())
        owner._sockets = {}
        owner._pending, owner._local = deque(), deque()
        owner._active, owner._lent = {}, {}
        owner._pulls, owner._offers = Counter(), Counter()
        owner._order = deque(range(1, lost + 2))
        owner._announced = 0 if reserved else -1
        owner._stats["outstanding"] = lost
        completed = deque()
        waiting = []
        monkeypatch.setattr(owner, "_done", completed.append)
        for peer in owner._order:
            sock, remote = socket.socketpair()
            owner._sockets[peer] = stack.enter_context(sock)
            stack.enter_context(remote)
            owner._selector.register(sock, selectors.EVENT_READ, peer)
            if peer <= lost:
                task = _image(peer)
                waiting.append(Future())
                job = _Job(0, peer, task, waiting[-1])
                if reserved:
                    # An unanswered pull occupied the sole slot when a local
                    # job arrived. Dropping that peer also changes ready(1).
                    owner._pulls[peer] = 1
                    owner._pending.append(job)
                else:
                    owner._lent[peer] = peer, job._replace(charge=owner._reserve(task))
                remote.close()
            else:
                remote.settimeout(1)

        owner._schedule()
        # No selector event remains to wake the owner for the first retry.
        assert list(owner._sockets) == [lost + 1]
        expected = (b'["ready",1]' if reserved else b"") + b'["ready",0]'
        with remote.makefile("rb") as messages:
            assert messages.read(len(expected)) == expected
        assert not owner._lent and not sum(owner._pulls.values())
        for peer, reply in enumerate(waiting, 1):
            task, future = local.get_nowait()
            assert task.index == peer and local.empty()
            result = task.occurrence, task.index, (None, object())
            future.set_result(result)
            owner._complete(completed.popleft())
            assert reply.result(timeout=0) is result
            owner._schedule()
        assert owner.stats()["completed"] == lost and local.empty()
        _assert_drained(owner)


def test_one_pull_skips_cancelled_and_owner_only_images_in_fifo_order(monkeypatch):
    with closing(_decoder(0, Queue(), numa=None)) as owner:
        owner.endpoint = {"streams": {"stream": "media"}}
        jobs = [_Job(0, i, _image(i), Future()) for i in range(4)]
        assert jobs[0].future.cancel()
        jobs[1] = jobs[1]._replace(task=jobs[1].task._replace(size=[1, 1]))
        owner._pending = deque(jobs)
        owner._local = deque()
        owner._lent = {}
        owner._stats["outstanding"] = len(jobs)
        sent = []

        def send(rank, header, payload=None):
            sent.append((rank, header[0], payload))
            return True

        monkeypatch.setattr(owner, "_send_to", send)
        owner._lend(1)
        assert sent == [(1, "task", jobs[2].task.raw)]
        assert list(owner._local) == [jobs[1]] and list(owner._pending) == [jobs[3]]
        assert owner.stats()["cancelled"] == 1
        executor, job = owner._lent.pop(2)
        assert executor == 1 and job.future is jobs[2].future
        owner._release(job)
        for remaining in (job, owner._local.popleft(), owner._pending.popleft()):
            owner._finish(remaining, owner.rank)
        _assert_drained(owner)


@pytest.mark.parametrize("other", [
    {"numa": None}, {"numa": -1}, {"numa": 1}, {"host": "another"}, {"identity": "other-assets"},
    {"max_bytes": 1024}, {"max_pixels": 1024},
])
def test_incompatible_peers_use_only_the_original_pool(other):
    with _pair(other=other) as (a, b, local, remote):
        assert a.capacity == b.capacity == 1
        task = _image(0)
        result = a.submit(task)
        received, future = local.get(timeout=5)
        assert received == task and result is future and remote.empty()
        future.set_result("local")
        assert result.result(timeout=5) == "local"


@_LINUX
def test_bind_start_failure_closes_all_sockets_and_preserves_original_error(monkeypatch):
    import threading

    error = RuntimeError("cannot start decode thread")

    def fail_start(_thread):
        raise error

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    with closing(_decoder(0, Queue())) as owner, closing(_decoder(1, Queue())) as peer:
        listener = owner._listener
        with pytest.raises(RuntimeError) as failed:
            owner.bind([owner.endpoint, peer.endpoint])
        assert failed.value is error and owner._thread is None
        assert all(sock.fileno() == -1 for sock in (listener, owner._read, owner._wake))
        owner.close()
        with pytest.raises(RuntimeError, match="closed image scheduler"):
            owner.submit(_image(0))


@_LINUX
def test_decode_loop_binds_only_its_own_thread_before_refilling(monkeypatch):
    import threading

    from titaninfra.data import grain_shared_decode

    observed = Queue()

    def bind(cpus, *, launcher_cpus, inherited_cpus):
        observed.put((threading.current_thread(), cpus, launcher_cpus, inherited_cpus))
        return cpus == (2, 3)

    monkeypatch.setattr(grain_shared_decode, "bind_current_thread", bind)
    launch = tuple(range(6))
    with _pair(
        cpus=(2, 3), launcher_cpus=launch, training_cpus=(0, 1), other=dict(cpus=(4, 5)),
    ) as (a, b, local, remote):
        threads = {observed.get(timeout=5), observed.get(timeout=5)}
        assert threads == {(a._thread, (2, 3), launch, (0, 1)), (b._thread, (4, 5), launch, (0, 1))}
        # Partial placement must not disable peer pulls or leak into the producer.
        first = a.submit(_image(0))
        slow = local.get(timeout=5)
        second = a.submit(_image(1))
        _complete(remote.get(timeout=5))
        assert second.result(timeout=5)[1] == 1 and not first.done()
        _complete(slow)
        assert first.result(timeout=5)[1] == 0
        assert a.stats()["thread_bound"] == 1 and b.stats()["thread_bound"] == 0


@_LINUX
@pytest.mark.parametrize("family", ["qwen3_5", "inkling2_loop"])
def test_same_domain_peer_refills_while_first_image_is_still_running(family):
    config = _qwen_config("fixture").model_copy(update={"family": family, "tokenizer_name": family})
    with _pair(config=config) as (a, b, local, remote):
        assert a.capacity == b.capacity == 2
        tasks = [_image(0), _image(1)._replace(size={"width": 64, "height": 32}), _image(2)]
        first = a.submit(tasks[0])
        slow = local.get(timeout=5)
        for task in tasks[1:]:
            result = a.submit(task)
            run = remote.get(timeout=5)
            assert run[0] == task
            expected = _complete(run, config)
            occurrence, index, (decoded, error) = result.result(timeout=5)
            assert isinstance(occurrence, Occurrence) and (occurrence, index) == expected[:2]
            assert error is None and not first.done()
            for value, original in zip(decoded, expected[2][0], strict=True):
                assert value.dtype == original.dtype and torch.equal(value, original)
        _complete(slow, config)
        assert first.result(timeout=5)[1] == 0
        stats = a.stats()
        assert stats["borrowed"] == 2 and stats["completed"] == 3
        assert [(t["owner"], t["executor"], t["image"], t["numa"]) for t in stats["recent"]] == [
            (0, 1, 1, 0), (0, 1, 2, 0), (0, 0, 0, 0)
        ]
        assert 0 < stats["peak_bytes"] <= a.max_bytes and 0 < stats["peak_pixels"] <= a.max_pixels
        assert stats["request_bytes"] == stats["sent_bytes"] == sum(len(t.raw) for t in tasks[1:])
        assert stats["result_bytes"] == 0
        _assert_drained(a, b)
    peer = b.stats()
    assert peer["served"] == 2 and peer["result_bytes"] == peer["sent_bytes"] > 0
    assert peer["request_bytes"] == 0


@_LINUX
@pytest.mark.parametrize("kind", ["bytes", "pixels", "snapshot", "size"])
def test_transfer_rejection_keeps_native_input_on_owner(kind):
    budgets = {"bytes": {"max_bytes": 40 << 10}, "pixels": {"max_pixels": 1536}}
    task = _image(1)
    if kind == "snapshot":
        task = task._replace(occurrence=_OCCURRENCE._replace(snapshot="different"))
    elif kind == "size":
        task = task._replace(size={"width": 64, "height": 32, "extra": b"not JSON"})
    with _pair(**budgets.get(kind, {})) as (a, b, local, remote):
        first = a.submit(_image(0))
        slow = local.get(timeout=5)
        second = a.submit(task)
        # A successful third transfer is a deterministic barrier after the rejection.
        third = a.submit(_image(2)._replace(raw=_jpeg("blue", (32, 32)), size=[32, 32]))
        valid = remote.get(timeout=5)
        assert valid[0].index == 2
        _complete(valid)
        assert third.result(timeout=5)[1] == 2
        _complete(slow)
        assert first.result(timeout=5)[1] == 0
        run = local.get(timeout=5)
        assert run[0] == task and remote.empty()
        _complete(run)
        assert second.result(timeout=5)[0] == task.occurrence
        _assert_drained(a, b)


@_LINUX
@pytest.mark.parametrize("budget", [{"max_bytes": 80 << 10}, {"max_pixels": 3072}])
def test_limit_applies_to_all_in_flight_transfers_before_slot_refill(budget):
    with _pair(other={"slots": 2}, **budget) as (a, b, local, remote):
        first = a.submit(_image(0))
        slow = local.get(timeout=5)
        large = a.submit(_image(1))
        active = remote.get(timeout=5)
        # A second 64x32 would overflow while a 32x32 still fits.
        fallback = a.submit(_image(2))
        small = a.submit(_image(3)._replace(raw=_jpeg("black", (32, 32)), size=None))
        other = remote.get(timeout=5)
        assert other[0].index == 3
        for scheduler in (a, b):
            stats = scheduler.stats()
            assert stats["in_flight_pixels"] == 3072
            assert 0 < stats["in_flight_bytes"] <= scheduler.max_bytes
        _complete(other)
        _complete(active)
        _complete(slow)
        _complete(local.get(timeout=5))
        assert [f.result(timeout=5)[1] for f in (first, large, fallback, small)] == list(range(4))
        assert a.stats()["borrowed"] == 2 and a.stats()["peak_pixels"] == 3072
        _assert_drained(a, b)


@_LINUX
def test_peer_shutdown_reclaims_in_flight_work_once_on_owner():
    with _pair() as (a, b, local, remote):
        first = a.submit(_image(0))
        slow = local.get(timeout=5)
        second = a.submit(_image(1))
        task, other = remote.get(timeout=5)
        assert other.set_running_or_notify_cancel()
        b.close()
        _complete(slow)
        first.result(timeout=5)
        retry = local.get(timeout=5)
        assert retry[0] == task
        _complete(retry)
        assert second.result(timeout=5)[1] == 1
        _complete((task, other))  # The original worker completed after the socket was closed.
        assert a.stats()["borrowed"] == 0 and a.stats()["completed"] == 2
        assert local.empty() and remote.empty()
        _assert_drained(a, b)


@_LINUX
def test_peer_worker_failure_propagates_and_frees_the_slot():
    with _pair() as (a, b, local, remote):
        first = a.submit(_image(0))
        slow = local.get(timeout=5)
        second = a.submit(_image(1))
        _, worker = remote.get(timeout=5)
        worker.set_exception(RuntimeError("pool broken"))
        with pytest.raises(RuntimeError, match="image worker failed on rank 1"):
            second.result(timeout=5)
        third = a.submit(_image(2))
        _complete(remote.get(timeout=5))
        assert third.result(timeout=5)[1] == 2
        _complete(slow)
        first.result(timeout=5)
        assert a.stats()["failed"] == 1
        _assert_drained(a, b)


@_LINUX
def test_peer_document_error_reproduced_locally_without_exception_transport():
    with _pair() as (a, b, local, remote):
        first = a.submit(_image(0))
        slow = local.get(timeout=5)
        second = a.submit(_image(1))
        task, worker = remote.get(timeout=5)
        worker.set_result((task.occurrence, task.index, (None, object())))
        _complete(slow)
        first.result(timeout=5)
        again, worker = local.get(timeout=5)
        assert again == task
        original = (task.occurrence, task.index, (None, object()))
        worker.set_result(original)
        assert second.result(timeout=5) is original
        _assert_drained(a, b)


@_LINUX
def test_full_window_cancellation_and_owner_shutdown_release_futures():
    with _pair() as (a, b, local, remote):
        first = a.submit(_image(0))
        _, slow = local.get(timeout=5)
        second = a.submit(_image(1))
        _, borrowed = remote.get(timeout=5)
        queued = a.submit(_image(2))
        last = a.submit(_image(3))
        with pytest.raises(BufferError, match="window full"):
            a.submit(_image(4))
        assert queued.cancel()
        a.close()
        assert queued.cancelled() and slow.cancelled()
        for future in (first, second, last):
            with pytest.raises(RuntimeError, match="scheduler stopped"):
                future.result(timeout=5)
        with pytest.raises(RuntimeError, match="closed"):
            a.submit(_image(5))
        b.close()
        assert borrowed.cancelled() and a.stats()["cancelled"] == 1
        _assert_drained(a, b)
