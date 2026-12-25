"""Read back complete vLLM 0.35 worker weights without modifying the model."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypeGuard, cast, get_args

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable
    from concurrent.futures import ThreadPoolExecutor

DEFAULT_BUFFER_BYTES = 16 << 20
MAX_BUFFER_BYTES = 64 << 20
_ReadbackMode = Literal["profile", "pinned", "paired"]


def _is_readback_mode(mode: str | None) -> TypeGuard[_ReadbackMode]:
    return mode in get_args(_ReadbackMode)


def full_checksum(
    model: torch.nn.Module,
    *,
    prefix: str = "",
    mode: _ReadbackMode = "profile",
    buffer_bytes: int = DEFAULT_BUFFER_BYTES,
) -> tuple[dict[str, str], dict[str, int | float | str]]:
    """Return stock vLLM per-key digests and local worker timings.

    The caller must keep the finished publication immutable until readback
    completes. The worker uses vLLM 0.35's own leaf enumeration, including
    wrapped and partitioned weights. Profile mode uses its blocking copy and
    byte layout. Pinned and paired use two host slabs and one copy stream.
    Paired can hash distinct keys concurrently, preserving each key's byte
    order. The CUDA span covers events around each slab's copies and may include
    submission gaps. The CPU wait is the portion exposed to the caller.
    These quantities overlap and should not be added as physical D2H time.
    """
    from vllm.model_executor.model_loader.weight_checksum import _weights

    return _checksum_items(_weights(model), prefix=prefix, mode=mode, buffer_bytes=buffer_bytes)


def _checksum_items(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    prefix: str = "",
    mode: _ReadbackMode = "profile",
    buffer_bytes: int = DEFAULT_BUFFER_BYTES,
) -> tuple[dict[str, str], dict[str, int | float | str]]:
    if not _is_readback_mode(mode):
        raise ValueError(f"unknown full checksum mode: {mode!r}")
    if type(buffer_bytes) is not int or not 1 <= buffer_bytes <= MAX_BUFFER_BYTES:
        raise ValueError(f"full checksum buffer_bytes must be an integer in [1, {MAX_BUFFER_BYTES}]")
    if mode != "paired":
        return _read_items(weights, prefix, mode, buffer_bytes, None)

    from concurrent.futures import ThreadPoolExecutor

    start = time.perf_counter()
    # The executor starts its thread on first submit, never for CPU-only input.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="second-key") as helper:
        result, stats = _read_items(weights, prefix, mode, buffer_bytes, helper)
    stats["wall_seconds"] = time.perf_counter() - start
    return result, stats


def _read_items(
    weights: Iterable[tuple[str, torch.Tensor]],
    prefix: str,
    mode: _ReadbackMode,
    buffer_bytes: int,
    helper: ThreadPoolExecutor | None,
) -> tuple[dict[str, str], dict[str, int | float | str]]:
    stats = _Timings() if helper is None else _PairTimings()
    results: dict[str, str | None] = {}
    seen: set[str] = set()
    staging: _PinnedReadback | None = None
    begin = time.perf_counter()
    try:
        for name, weight in weights:
            key = prefix + name
            if key in seen:
                raise ValueError(f"duplicate full checksum key: {key}")
            seen.add(key)
            size = weight.numel() * weight.element_size()
            stats.tensor_bytes += size
            if mode in ("pinned", "paired") and weight.is_cuda and weight.is_contiguous() and size:
                # Layout change only. No floating point conversion or CUDA packing kernel.
                try:
                    source = weight.detach().view(-1).view(torch.uint8)
                except RuntimeError:
                    # Some tensor subclasses cannot expose a CUDA byte view.
                    source = None
                if source is not None:
                    if staging is None:
                        if helper is None:
                            staging = _PinnedReadback(weight.device, buffer_bytes, results, stats)
                        else:
                            assert isinstance(stats, _PairTimings)
                            staging = _PairedReadback(weight.device, buffer_bytes, results, stats, helper)
                    if weight.device == staging.device:
                        staging.add(key, source)
                        stats.pinned_tensors += 1
                        continue
            if staging is not None:
                staging.finish()
            results[key] = _blocking_digest(weight, stats)
        if staging is not None:
            staging.finish()
    except BaseException:
        if staging is not None:
            staging.abort()
        raise
    if helper is not None and any(value is None for value in results.values()):
        raise RuntimeError("incomplete paired checksum")
    # The paired path reserves keys in leaf order and has resolved every placeholder.
    return cast(dict[str, str], results), {
        **vars(stats),
        "mode": mode,
        "tensors": len(results),
        "pinned_host_bytes": 2 * buffer_bytes if staging is not None else 0,
        "wall_seconds": time.perf_counter() - begin,
    }


@dataclass
class _Timings:
    tensor_bytes: int = 0
    pinned_tensors: int = 0
    blocking_copy_seconds: float = 0.0
    host_layout_seconds: float = 0.0
    cpu_hash_seconds: float = 0.0
    copy_enqueue_seconds: float = 0.0
    copy_wait_seconds: float = 0.0
    cuda_copy_span_seconds: float = 0.0
    copy_batches: int = 0


def _blocking_digest(weight, stats):
    # Split timing around the exact stock expression. NumPy shares the CPU
    # byte view and does not allocate another tensor-sized byte string.
    start = time.perf_counter()
    host = weight.detach().cpu()
    copied = time.perf_counter()
    byte_view = host.contiguous().view(-1).view(torch.uint8).numpy()
    normalized = time.perf_counter()
    digest = hashlib.sha256(byte_view).hexdigest()
    stats.blocking_copy_seconds += copied - start
    stats.host_layout_seconds += normalized - copied
    stats.cpu_hash_seconds += time.perf_counter() - normalized
    return digest


@dataclass
class _Slab:
    data: torch.Tensor
    start: torch.cuda.Event
    finished: torch.cuda.Event
    pieces: list[tuple[str, int, int, bool]] = field(default_factory=list)
    sources: list[torch.Tensor] = field(default_factory=list)
    used: int = 0


class _PinnedReadback:
    def __init__(self, device, size, results, stats):
        self.device, self.size = device, size
        self.results, self.stats = results, stats
        self.hashes = {}
        with torch.cuda.device(device):
            self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
        self.slabs = [
            _Slab(
                torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True),
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for _ in range(2)
        ]
        self.active = 0
        self.pending = None

    def add(self, key, source):
        offset = 0
        while offset < source.numel():
            slab = self.slabs[self.active]
            length = min(source.numel() - offset, self.size - slab.used)
            stop = slab.used + length
            start = time.perf_counter()
            if not slab.pieces:
                slab.start.record(self.stream)
            # Retain the backing storage until this slab's copy event completes.
            slab.sources.append(source)
            with torch.cuda.stream(self.stream):
                slab.data[slab.used : stop].copy_(source[offset : offset + length], non_blocking=True)
            self.stats.copy_enqueue_seconds += time.perf_counter() - start
            offset += length
            slab.pieces.append((key, slab.used, stop, offset == source.numel()))
            slab.used = stop
            if slab.used == self.size:
                self._submit()

    def _submit(self):
        slab = self.slabs[self.active]
        slab.finished.record(self.stream)
        if self.pending is not None:
            # A newer slab is already queued on CUDA while the CPU reads and
            # hashes the previous one. No device-wide synchronization needed.
            self._drain(self.pending)
        self.pending = self.active
        self.active = 1 - self.active

    def _drain(self, index):
        slab = self.slabs[index]
        start = time.perf_counter()
        slab.finished.synchronize()
        self.stats.copy_wait_seconds += time.perf_counter() - start
        self.stats.cuda_copy_span_seconds += slab.start.elapsed_time(slab.finished) / 1000
        self.stats.copy_batches += 1
        view = slab.data.numpy()
        start = time.perf_counter()
        self._hash_slab(slab, view)
        self.stats.cpu_hash_seconds += time.perf_counter() - start
        slab.pieces.clear()
        slab.sources.clear()
        slab.used = 0

    def _hash_slab(self, slab, view):
        for key, begin, end, final in slab.pieces:
            digest = self.hashes.get(key)
            if digest is None:
                self.hashes[key] = digest = hashlib.sha256()
            digest.update(view[begin:end])
            if final:
                self.results[key] = self.hashes.pop(key).hexdigest()

    def finish(self):
        if self.slabs[self.active].used:
            self._submit()
        if self.pending is not None:
            self._drain(self.pending)
            self.pending = None
        if self.hashes:
            raise RuntimeError("incomplete staged full checksum")

    def abort(self):
        # Keep both pinned slabs and device sources alive until queued copies
        # have completed, even on failure. Preserve the original exception.
        try:
            self.stream.synchronize()
        except Exception:
            pass


@dataclass
class _PairTimings(_Timings):
    paired_bytes: int = 0
    paired_batches: int = 0


class _PairedReadback(_PinnedReadback):
    """Pair consecutive large leaves, carrying at most one unfinished source view."""

    def __init__(
        self,
        device: torch.device,
        size: int,
        results: dict[str, str | None],
        stats: _PairTimings,
        helper: ThreadPoolExecutor,
    ) -> None:
        super().__init__(device, size, results, stats)
        self.helper = helper
        self.held: tuple[str, torch.Tensor] | None = None

    def add(self, key: str, source: torch.Tensor) -> None:
        # Capture each producer stream before a lazy iterator advances. Reserve
        # key order before the shorter member of a pair can finish first.
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.results[key] = None
        half = self.size // 2
        if half < 2048 or source.numel() < half:
            # A small CUDA leaf can use the serial slab while the larger tail
            # waits for a partner. Only finish() must drain both paths.
            super().add(key, source)
            return
        if self.held is None:
            self.held = (key, source)
            return
        if self.slabs[self.active].used:
            self._submit()
        other, first = self.held
        self.held = None
        i = j = 0
        while i < first.numel() and j < source.numel():
            left = min(half, first.numel() - i)
            right = min(self.size - half, source.numel() - j)
            slab = self.slabs[self.active]
            slab.sources.extend((first, source))
            start = time.perf_counter()
            slab.start.record(self.stream)
            with torch.cuda.stream(self.stream):
                slab.data[:left].copy_(first[i : i + left], non_blocking=True)
                slab.data[left : left + right].copy_(source[j : j + right], non_blocking=True)
            self.stats.copy_enqueue_seconds += time.perf_counter() - start
            i += left
            j += right
            slab.used = left + right
            slab.pieces.extend(((other, 0, left, i == first.numel()), (key, left, slab.used, j == source.numel())))
            self._submit()
        if i < first.numel():
            self.held = (other, first[i:])
        elif j < source.numel():
            self.held = (key, source[j:])

    def _hash_slab(self, slab, view):
        if len(slab.pieces) != 2:
            return super()._hash_slab(slab, view)
        (a, x, y, last_a), (b, u, v, last_b) = slab.pieces
        if a == b or min(y - x, v - u) < 2048:
            return super()._hash_slab(slab, view)

        self.stats.paired_batches += 1
        self.stats.paired_bytes += slab.used
        for key in (a, b):
            if key not in self.hashes:
                self.hashes[key] = hashlib.sha256()
        future = self.helper.submit(self.hashes[b].update, view[u:v])
        try:
            self.hashes[a].update(view[x:y])
        except BaseException:
            # Join before releasing a slab. Preserve the first local failure if
            # both digest updates failed. The outer loop drains queued copies.
            future.exception()
            raise
        future.result()
        for key, final in ((a, last_a), (b, last_b)):
            if final:
                self.results[key] = self.hashes.pop(key).hexdigest()

    def _flush_tail(self) -> None:
        if self.held is not None:
            key, tail = self.held
            self.held = None
            super().add(key, tail)

    def finish(self) -> None:
        self._flush_tail()
        super().finish()
