"""Share one trainer gather and packing pass across vLLM NCCL channels."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import prod
from typing import Any

_REQUIRED = (
    "source",
    "client",
    "is_sender",
    "packed",
    "packed_buffer_size_bytes",
    "packed_num_buffers",
    "model_update_group",
    "_sent_meta",
    "_checked_iter",
    "_post_send_sync",
)


def fits_pack_buffer(metadata: Iterable[Any], buffer_bytes: int) -> bool:
    """Both endpoints negotiate one mode before the first full-tensor gather."""
    return all(prod(item.shape) * item.dtype.itemsize <= buffer_bytes for item in metadata)


def can_fanout(engines: Sequence[Any]) -> bool:
    """Require compatible vLLM NCCL channels on the same trainer rank."""
    if len(engines) < 2:
        return False
    first = engines[0]
    return all(
        all(hasattr(engine, attr) for attr in _REQUIRED)
        and engine.source is first.source
        and engine.is_sender == first.is_sender
        and engine.packed == first.packed
        and engine.packed_buffer_size_bytes == first.packed_buffer_size_bytes
        and engine.packed_num_buffers == first.packed_num_buffers
        for engine in engines
    )


class _FanOutGroup:
    def __init__(self, engines: Sequence[Any]) -> None:
        self.groups = [engine.model_update_group for engine in engines]

    def broadcast(self, tensor: Any, src: int = 0, stream: Any = None) -> None:
        for group in self.groups:
            group.broadcast(tensor, src=src, stream=stream)


def can_sparse_fanout(engines: Sequence[Any]) -> bool:
    """Require sparse NCCL channels with the same sender role."""
    required = ("client", "is_sender", "model_update_group", "_prepare_patches", "_post_send_sync")
    return len(engines) >= 2 and all(
        all(hasattr(engine, attr) for attr in required) and engine.is_sender == engines[0].is_sender
        for engine in engines
    )


def send_sparse_chunk_fanout(engines: Sequence[Any], patches: Iterable[Any]) -> None:
    """Validate each channel and broadcast one sparse chunk on a shared stream."""
    first = engines[0]
    if not first.is_sender:
        return

    chunk = list(patches)
    prepared = first._prepare_patches(chunk)
    for engine in engines[1:]:
        engine._prepare_patches(chunk)
    if not prepared:
        return

    import torch
    from vllm.distributed.weight_transfer.sparse_nccl_engine import SparseNCCLWeightTransferUpdateInfo

    info = SparseNCCLWeightTransferUpdateInfo(
        names=[p.name for p in prepared],
        dtype_names=[str(p.values.dtype).split(".")[-1] for p in prepared],
        shapes=[list(p.full_shape) for p in prepared],
        num_updates_list=[p.indices.numel() for p in prepared],
    )
    group = _FanOutGroup(engines)
    executor = ThreadPoolExecutor(max_workers=len(engines))
    try:
        futures = [executor.submit(engine.client.update_weights, asdict(info)) for engine in engines]
        for future in futures:
            if future.done():
                future.result()
        stream = torch.cuda.current_stream()
        for patch in prepared:
            group.broadcast(patch.indices, stream=stream)
            group.broadcast(patch.values, stream=stream)
        for future in futures:
            future.result()
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    # One stream synchronization covers all replica groups.
    first._post_send_sync()


def _broadcast(engines: Sequence[Any], source: Any, meta: Any) -> None:
    first = engines[0]
    group = _FanOutGroup(engines)
    iterator = first._checked_iter(source, meta)
    if first.packed:
        from vllm.distributed.weight_transfer.packed_tensor import packed_nccl_broadcast_producer

        # Let the producer advance the iterator on its own CUDA side streams.
        packed_nccl_broadcast_producer(
            iterator=iterator,
            group=group,
            src=0,
            post_iter_func=lambda item: item[1],
            buffer_size_bytes=first.packed_buffer_size_bytes,
            num_buffers=first.packed_num_buffers,
        )
    else:
        for _, tensor in iterator:
            group.broadcast(tensor)


def send_weights_fanout(engines: Sequence[Any], source: Any) -> None:
    """Run one synchronous publish on every trainer rank for compatible engines."""
    first = engines[0]
    meta = source.metadata
    if not first.is_sender:
        for _ in source.iter_full():
            pass
        first._post_send_sync()
        return

    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferUpdateInfo

    for engine in engines:
        engine.client.start_weight_update()
    executor = ThreadPoolExecutor(max_workers=len(engines))
    try:
        futures = []
        for engine in engines:
            if meta == engine._sent_meta:
                info = NCCLWeightTransferUpdateInfo()
            else:
                info = NCCLWeightTransferUpdateInfo(
                    names=[m.name for m in meta],
                    dtype_names=[str(m.dtype).removeprefix("torch.") for m in meta],
                    shapes=[list(m.shape) for m in meta],
                )
            futures.append(executor.submit(engine.client.update_weights, asdict(info)))
        for future in futures:
            if future.done():
                future.result()
        _broadcast(engines, source, meta)
        for future in futures:
            future.result()
    finally:
        # Failed broadcasts can leave receivers blocked in NCCL.
        executor.shutdown(wait=False)

    for engine in engines:
        engine.client.finish_weight_update()
    first._post_send_sync()
    for engine in engines:
        engine._sent_meta = meta
