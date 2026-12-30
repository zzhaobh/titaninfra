"""Borrow free image slots from producers admitted by the same Grain group.

Each rank owns its pending draws. Peers request work only when a local slot
is free. A disconnect returns unfinished draws to the owner for local decode.
Only control fields and sealed, bounded memfds cross the Unix socket.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import secrets
import selectors
import socket
import struct
import threading
from collections import Counter, deque
from concurrent.futures import Future
from contextlib import ExitStack, suppress
from itertools import count
from typing import TYPE_CHECKING, NamedTuple

import torch

from .budget import BYTES_PER_PIXEL, image_charge_from_tokens, patches_per_token
from .cpu_affinity import bind_current_thread
from .grain_documents import ImageTask, Occurrence, image_dimensions, image_family
from .multimodal.image_processor import estimate_image_tokens

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .grain_packing import Stream

_MAX_PACKET = 8192
_MAX_TRANSFER = 64 << 20
_DTYPES = {"torch.float32": torch.float32, "torch.uint8": torch.uint8}


class _Job(NamedTuple):
    owner: int
    serial: int
    task: ImageTask
    future: Future | None
    charge: tuple[int, int, int] = (0, 0, 0)


def _send(sock, message, payload=None):
    header = json.dumps(message, separators=(",", ":"), allow_nan=False).encode()
    if len(header) > _MAX_PACKET:
        raise ValueError("oversized image task header")
    if payload is None:
        sock.send(header)
        return
    if not 0 < len(payload) <= _MAX_TRANSFER:
        raise ValueError("oversized image transfer")
    fd = os.memfd_create("grain-image", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        if os.write(fd, payload) != len(payload):
            raise OSError("incomplete image transfer")
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW)
        socket.send_fds(sock, [header], [fd])
    finally:
        os.close(fd)


def _read(fd: int, size: int) -> bytearray:
    if not 0 < size <= _MAX_TRANSFER or os.fstat(fd).st_size != size:
        raise ValueError("invalid image transfer length")
    seals = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW
    if fcntl.fcntl(fd, fcntl.F_GET_SEALS) & seals != seals:
        raise ValueError("unsealed image transfer")
    data = bytearray(size)
    if os.preadv(fd, [data], 0) != size:
        raise ValueError("incomplete image transfer")
    return data


class SharedDecode:
    """One rank-local event loop for the existing decode pool. No distributed operations."""

    def __init__(
        self, *, rank: int, host: str, numa: int | None, slots: int, submit_local: Callable[[ImageTask], Future],
        max_bytes: int, max_pixels: int, streams: Mapping[str, Stream],
        cpus: tuple[int, ...] = (), launcher_cpus: tuple[int, ...] = (), training_cpus: tuple[int, ...] = (),
    ):
        self.rank, self.numa, self.slots = rank, numa, slots
        self._cpus, self._launcher, self._training = cpus, launcher_cpus, training_cpus
        self.submit_local, self.streams = submit_local, streams
        self.max_bytes, self.max_pixels = max_bytes, max_pixels
        self.capacity = slots
        self.endpoint = None
        self._listener = self._thread = None
        self._lock = threading.Lock()
        self._closed = False
        self._stats = Counter(
            completed=0, borrowed=0, served=0, outstanding=0, failed=0, cancelled=0,
            sent_bytes=0, request_bytes=0, result_bytes=0,
        )
        self._bytes = self._pixels = 0
        self._trace = deque(maxlen=64)
        if (
            not slots or type(numa) is not int or numa < 0 or not host or not hasattr(os, "memfd_create")
            or not hasattr(socket, "SO_PEERCRED") or not hasattr(socket, "send_fds")
        ):
            return
        identities = {
            sid: s.identity for sid, s in streams.items()
            if s.config.resolution_policy is not None and getattr(s.config, "image_budget", None) is None
        }
        if not identities:
            return
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        address = "grain-" + secrets.token_hex(16)
        try:
            listener.bind("\0" + address)
            listener.listen()
            listener.setblocking(False)
        except OSError:
            listener.close()
            return
        self._listener = listener
        self.endpoint = dict(
            rank=rank, host=host, numa=numa, streams=identities, slots=slots, pid=os.getpid(),
            address=address, secret=secrets.token_hex(16), max_bytes=max_bytes, max_pixels=max_pixels,
        )

    def bind(self, endpoints) -> None:
        """Consume the launch group's one-time exchange, before accepting tasks."""
        if self.endpoint is None:
            return
        if self._thread is not None or self._closed:
            raise RuntimeError("image scheduler already bound or closed")
        keys = ("host", "numa", "streams", "max_bytes", "max_pixels")
        self._peers = {
            peer["rank"]: peer for peer in endpoints
            if peer and peer["rank"] != self.rank and all(peer[k] == self.endpoint[k] for k in keys)
        }
        if not self._peers:
            self._listener.close()
            self._listener = None
            return
        self.capacity += sum(p["slots"] for p in self._peers.values())
        self._queue = deque()
        self._serial = count()
        self._pending = deque()
        self._local = deque()
        self._active = {}
        self._lent = {}
        self._sockets = {}
        self._offers, self._pulls = Counter(), Counter()
        self._order = deque(self._peers)
        self._announced = 0
        # The loop takes ownership of the sockets only after start succeeds.
        # Never publish an unstarted thread to close(), which would try to join it.
        with ExitStack() as startup:
            startup.callback(self.close)
            self._read, self._wake = socket.socketpair()
            startup.callback(self._read.close)
            startup.callback(self._wake.close)
            self._wake.setblocking(False)
            thread = threading.Thread(target=self._run, name="grain-image-share", daemon=True)
            thread.start()
            self._thread = thread
            startup.pop_all()

    def submit(self, task: ImageTask) -> Future:
        """The producer admits the original row, including assembled output, before submission."""
        with self._lock:
            if self._closed:
                raise RuntimeError("closed image scheduler")
            if self._thread is not None:
                if self._stats["outstanding"] >= 2 * self.capacity:
                    raise BufferError("shared image submission window full")
                self._stats["outstanding"] += 1
                job = _Job(self.rank, next(self._serial), task, Future())
                self._post(job)
                return job.future
        return self.submit_local(task)

    def _post(self, item):
        self._queue.append(item)
        with suppress(BlockingIOError):
            self._wake.send(b"x")

    def _done(self, future):
        with self._lock:
            if not self._closed:
                self._post(future)

    def stats(self) -> dict:
        with self._lock:
            return {
                **self._stats, "capacity": self.capacity, "recent": list(self._trace),
                "in_flight_bytes": self._bytes, "in_flight_pixels": self._pixels,
            }

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                if self._thread is not None:
                    self._post(None)
                elif self._listener is not None:
                    self._listener.close()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()

    def _finish(self, job, executor, result=None, error=None):
        deliver = job.future.set_running_or_notify_cancel()
        with self._lock:
            self._stats["outstanding"] -= 1
            if not deliver:
                self._stats["cancelled"] += 1
                return
            if error is not None:
                self._stats["failed"] += 1
            else:
                self._stats["borrowed"] += int(executor != self.rank)
            self._stats["completed"] += 1
            self._trace.append(dict(
                owner=job.owner, executor=executor, numa=self.numa, image=job.task.index,
                occurrence=job.task.occurrence, order=self._stats["completed"],
            ))

        if error is None:
            job.future.set_result(result)
        else:
            job.future.set_exception(error)

    def _dispatch(self, job):
        if job.future is not None and job.future.cancelled():
            self._finish(job, self.rank)
            return
        try:
            future = self.submit_local(job.task)
        except BaseException as exc:
            future = Future()
            future.set_exception(exc)
        self._active[future] = job
        future.add_done_callback(self._done)

    def _complete(self, future):
        job = self._active.pop(future)
        try:
            result = future.result()
            occurrence, index, (decoded, error) = result
            if (occurrence, index) != (job.task.occurrence, job.task.index):
                raise ValueError("image occurrence drift")
        except BaseException as exc:
            if job.owner == self.rank:
                self._finish(job, self.rank, error=exc)
            else:
                self._release(job)
                self._send_to(job.owner, ["failed", job.serial])
            return
        if job.owner == self.rank:
            self._finish(job, self.rank, result)
            return
        self._release(job)
        # Reproduce native rejection details on the owner. Never import a
        # serialized exception from another process.
        if error is not None or decoded is None:
            self._send_to(job.owner, ["retry", job.serial])
            return
        pixels, grid = decoded
        if (
            str(pixels.dtype) not in _DTYPES or pixels.device.type != "cpu" or grid.device.type != "cpu"
            or grid.dtype != torch.int64 or grid.shape != (3,) or pixels.nbytes > job.charge[0] // 2
        ):
            self._send_to(job.owner, ["retry", job.serial])
            return
        payload = memoryview(pixels.contiguous().numpy()).cast("B")
        header = ["result", job.serial, str(pixels.dtype), list(pixels.shape), grid.tolist()]
        if self._send_to(job.owner, header, payload):
            with self._lock:
                self._stats["served"] += 1
                self._stats["result_bytes"] += len(payload)
                self._stats["sent_bytes"] += len(payload)

    def _reserve(self, task):
        # Only charge transfers between peers. The owner already checked the
        # original window. Account for raw and returned copies on both ranks.
        sid = task.occurrence.stream_id
        if sid not in self.endpoint["streams"]:
            raise ValueError("unbound image stream")
        stream = self.streams[sid]
        if task.occurrence.snapshot != stream.source.digest or not isinstance(task.raw, bytes):
            raise ValueError("unbound image task")
        w, h = image_dimensions(task.raw)
        size = task.size
        if isinstance(size, dict) and size.keys() == {"width", "height"}:
            size = [size["width"], size["height"]]
        if size is not None and (size != [w, h] or not all(type(x) is int for x in size)):
            raise ValueError("keep native size validation local")
        family, policy = image_family(stream.config), stream.config.resolution_policy
        tokens = estimate_image_tokens(w, h, family=family, min_pixels=policy.min_pixels, max_pixels=policy.max_pixels)
        _, resized = image_charge_from_tokens(tokens, family)
        pixels = max(w * h, resized)
        charge = 2 * (len(task.raw) + pixels * BYTES_PER_PIXEL + 24)
        if (
            charge > _MAX_TRANSFER or self._bytes + charge > self.max_bytes
            or self._pixels + pixels > self.max_pixels
        ):
            raise BufferError("insufficient transfer space")
        with self._lock:
            self._bytes += charge
            self._pixels += pixels
            self._stats["peak_bytes"] = max(self._bytes, self._stats["peak_bytes"])
            self._stats["peak_pixels"] = max(self._pixels, self._stats["peak_pixels"])
        return charge, pixels, tokens * patches_per_token(family)

    def _release(self, job):
        with self._lock:
            self._bytes -= job.charge[0]
            self._pixels -= job.charge[1]

    def _send_to(self, peer, header, payload=None):
        sock = self._sockets.get(peer)
        if sock is None:
            return False
        try:
            _send(sock, header, payload)
        except (OSError, ValueError, TypeError):
            self._drop(peer)
            return False
        return True

    def _drop(self, peer):
        self._offers.pop(peer, None)
        self._pulls.pop(peer, None)
        sock = self._sockets.pop(peer)
        self._selector.unregister(sock)
        sock.close()
        for future, job in self._active.items():
            if job.owner == peer:
                # Pending work can relinquish its slot now. An already running
                # worker retains the slot and its reservation until completion.
                future.cancel()
        for serial, (rank, job) in list(self._lent.items()):
            if rank == peer:
                del self._lent[serial]
                self._release(job)
                self._local.append(job)

    def _lend(self, peer):
        # A cancelled or local-only head must not cost the idle peer a
        # second round trip. Each admitted job leaves pending exactly once.
        while self._pending:
            job = self._pending.popleft()
            self._announced = -1
            if job.future.cancelled():
                self._finish(job, self.rank)
                continue
            task = job.task
            try:
                job = job._replace(charge=self._reserve(task))
            except Exception:
                self._local.append(job)
                continue
            break
        else:
            self._send_to(peer, ["empty"])
            return
        header = ["task", job.serial, task.occurrence, task.index, task.size, len(task.raw)]
        if self._send_to(peer, header, task.raw):
            self._lent[job.serial] = peer, job
            with self._lock:
                self._stats["request_bytes"] += len(task.raw)
                self._stats["sent_bytes"] += len(task.raw)
        else:
            self._release(job)
            self._local.append(job)

    def _receive(self, peer):
        data, fds, flags, _ = socket.recv_fds(self._sockets[peer], _MAX_PACKET, 1)
        try:
            if not data or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                raise ValueError("image peer disconnected")
            op, *args = json.loads(data)
            if len(fds) != int(op in ("task", "result")):
                raise ValueError("image descriptor count drift")
            if op == "ready":
                # SEQPACKET keeps earlier replies ahead of this snapshot. Any
                # unanswered pulls still reserve work from the advertised count.
                ready, = args
                self._offers[peer] = max(0, ready - self._pulls[peer])
            elif op == "pull":
                self._lend(peer)
            elif op in ("empty", "task"):
                if self._pulls[peer] <= 0:
                    raise ValueError("unexpected image task")
                self._pulls[peer] -= 1
                if op == "empty":
                    # Another executor can claim the last offer first. Wait
                    # for the next snapshot instead of polling the stale tail.
                    self._offers[peer] = 0
                else:
                    serial, occurrence, index, size, length = args
                    if self._bytes + 2 * length > self.max_bytes:
                        self._send_to(peer, ["retry", serial])
                        return
                    task = ImageTask(Occurrence(*occurrence), index, bytes(_read(fds[0], length)), size)
                    try:
                        cost = self._reserve(task)
                    except Exception:
                        self._send_to(peer, ["retry", serial])
                    else:
                        self._dispatch(_Job(peer, serial, task, None, cost))
            elif op in ("result", "failed", "retry"):
                serial, *metadata = args
                owner, job = self._lent[serial]
                if owner != peer:
                    raise ValueError("unexpected image result")
                if op == "result":
                    dtype, shape, grid = metadata
                    dtype = _DTYPES[dtype]
                    size = math.prod(shape) * dtype.itemsize
                    if (
                        size > job.charge[0] // 2 or len(grid) != 3 or grid[0] != 1 or not 2 <= len(shape) <= 4
                        or any(type(n) is not int or n <= 0 for n in [*grid, *shape])
                        or math.prod(grid) != shape[0] or shape[0] != job.charge[2]
                    ):
                        raise ValueError("image result does not match the admitted grid")
                    pixels = torch.frombuffer(_read(fds[0], size), dtype=dtype).view(shape)
                    grid = torch.tensor(grid, dtype=torch.int64, device="cpu")
                del self._lent[serial]
                self._release(job)
                if op == "result":
                    self._finish(job, peer, (job.task.occurrence, job.task.index, ((pixels, grid), None)))
                elif op == "failed":
                    self._finish(job, peer, error=RuntimeError(f"image worker failed on rank {peer}"))
                else:
                    self._local.append(job)
            else:
                raise ValueError("unknown image event")
        finally:
            for fd in fds:
                os.close(fd)

    def _fill_slots(self):
        while len(self._active) + sum(self._pulls.values()) < self.slots:
            # Borrow only idle capacity. Otherwise two busy owners can
            # reserve each other's slots for stale offers despite ready work.
            if self._local or self._pending:
                self._dispatch((self._local or self._pending).popleft())
                continue
            for _ in range(len(self._order)):
                rank = self._order[0]
                self._order.rotate(-1)
                if self._offers[rank] > 0:
                    self._offers[rank] -= 1
                    if self._send_to(rank, ["pull"]):
                        self._pulls[rank] += 1
                    break
            else:
                break

    def _schedule(self):
        self._fill_slots()
        while len(self._pending) != self._announced:
            self._announced = len(self._pending)
            peers = tuple(self._sockets)
            for peer in peers:
                self._send_to(peer, ["ready", self._announced])
            if len(self._sockets) == len(peers):
                break
            # A failed announcement can return lent jobs or free pull slots.
            # The socket is unregistered, so there may be no next wakeup.
            self._fill_slots()

    def _attach(self, sock, rank):
        peer = self._peers[rank]
        pid, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if pid != peer["pid"] or uid != os.getuid() or rank in self._sockets:
            raise ValueError("foreign image peer")
        sock.setblocking(False)
        self._selector.register(sock, selectors.EVENT_READ, rank)
        self._sockets[rank] = sock
        self._send_to(rank, ["ready", len(self._pending)])

    def _connect(self):
        for rank, peer in self._peers.items():
            if rank <= self.rank:
                continue
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            try:
                sock.settimeout(0.2)
                sock.connect("\0" + peer["address"])
                _send(sock, [self.rank, self.endpoint["secret"]])
                self._attach(sock, rank)
            except (OSError, ValueError):
                sock.close()

    def _accept(self):
        sock, _ = self._listener.accept()
        try:
            sock.settimeout(0.2)
            rank, secret = json.loads(sock.recv(_MAX_PACKET))
            if secret != self._peers[rank]["secret"]:
                raise ValueError("foreign image endpoint")
            self._attach(sock, rank)
        except (OSError, ValueError, TypeError, KeyError):
            sock.close()

    def _run(self):
        try:
            self._selector = selectors.DefaultSelector()
            if self._cpus:
                # Only this rank-local event loop serves data work. The
                # training process also owns the GPU and communication TIDs.
                bound = bind_current_thread(
                    self._cpus, launcher_cpus=self._launcher or None, inherited_cpus=self._training,
                )
                with self._lock:
                    self._stats["thread_bound"] = int(bound)
            self._selector.register(self._read, selectors.EVENT_READ, "local")
            self._selector.register(self._listener, selectors.EVENT_READ, "accept")
            self._connect()
            while True:
                for key, _ in self._selector.select():
                    if key.data == "accept":
                        with suppress(OSError):
                            self._accept()
                    elif key.data == "local":
                        self._read.recv(4096)
                        while self._queue:
                            item = self._queue.popleft()
                            if item is None:
                                return
                            if isinstance(item, _Job):
                                self._pending.append(item)
                            else:
                                self._complete(item)
                            del item  # An idle event loop must not retain the last pixel buffer.
                    else:
                        try:
                            self._receive(key.data)
                        except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, RuntimeError):
                            if key.data in self._sockets:
                                self._drop(key.data)
                self._schedule()
        finally:
            with self._lock:
                self._closed = True
            for peer in list(self._sockets):
                self._drop(peer)
            self._selector.close()
            self._listener.close()
            self._read.close()
            self._wake.close()
            for future, job in self._active.items():
                future.cancel()
                if job.owner != self.rank:
                    self._release(job)
            for job in (*self._active.values(), *self._pending, *self._local, *self._queue):
                if isinstance(job, _Job) and job.future is not None:
                    self._finish(job, self.rank, error=RuntimeError("image scheduler stopped"))
            self._active.clear()
            self._pending.clear()
            self._local.clear()
            self._queue.clear()
