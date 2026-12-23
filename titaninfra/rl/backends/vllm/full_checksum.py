"""Read back complete vLLM 0.35 worker weights without modifying the model."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from collections.abc import Iterable

DEFAULT_BUFFER_BYTES = 16 << 20
MAX_BUFFER_BYTES = 64 << 20


def full_checksum(
    model: torch.nn.Module,
    *,
    prefix: str = "",
    mode: Literal["profile", "pinned"] = "profile",
    buffer_bytes: int = DEFAULT_BUFFER_BYTES,
) -> tuple[dict[str, str], dict[str, int | float | str]]:
    """Return stock vLLM per-key digests and local worker timings.

    The caller must keep the finished publication immutable until readback
    completes. The worker uses vLLM 0.35's own leaf enumeration, including
    wrapped and partitioned weights. Profile mode uses its blocking copy and
    byte layout. Pinned mode uses at most two host slabs and one copy stream.
    Its CUDA span covers events around each slab's copies and may include
    submission gaps. The CPU wait is the portion exposed to the caller.
    These quantities overlap and should not be added as physical D2H time.
    """
    from vllm.model_executor.model_loader.weight_checksum import _weights

    return _checksum_items(_weights(model), prefix=prefix, mode=mode, buffer_bytes=buffer_bytes)


def _checksum_items(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    prefix: str = "",
    mode: Literal["profile", "pinned"] = "profile",
    buffer_bytes: int = DEFAULT_BUFFER_BYTES,
) -> tuple[dict[str, str], dict[str, int | float | str]]:
    if mode not in ("profile", "pinned"):
        raise ValueError(f"unknown full checksum mode: {mode!r}")
    if type(buffer_bytes) is not int or not 1 <= buffer_bytes <= MAX_BUFFER_BYTES:
        raise ValueError(f"full checksum buffer_bytes must be an integer in [1, {MAX_BUFFER_BYTES}]")

    stats = _Timings()
    results = {}
    seen = set()
    staging = None
    begin = time.perf_counter()
    try:
        for name, weight in weights:
            key = prefix + name
            if key in seen:
                raise ValueError(f"duplicate full checksum key: {key}")
            seen.add(key)
            size = weight.numel() * weight.element_size()
            stats.tensor_bytes += size
            if mode == "pinned" and weight.is_cuda and weight.is_contiguous() and size:
                # Layout change only. No floating point conversion or CUDA packing kernel.
                try:
                    source = weight.detach().view(-1).view(torch.uint8)
                except RuntimeError:
                    # Some tensor subclasses cannot expose a CUDA byte view.
                    source = None
                if source is not None:
                    if staging is None:
                        staging = _PinnedReadback(weight.device, buffer_bytes, results, stats)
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
    return results, {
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
        for key, begin, end, final in slab.pieces:
            digest = self.hashes.get(key)
            if digest is None:
                self.hashes[key] = digest = hashlib.sha256()
            digest.update(view[begin:end])
            if final:
                self.results[key] = self.hashes.pop(key).hexdigest()
        self.stats.cpu_hash_seconds += time.perf_counter() - start
        slab.pieces.clear()
        slab.sources.clear()
        slab.used = 0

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
