"""Share one trainer gather and packing pass across vLLM NCCL channels."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from math import prod
from typing import Any

import torch

from titaninfra.rl.weights.channel_plan import channel_agreement

logger = logging.getLogger(__name__)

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
    return len(engines) >= 2 and _compatible_channels(engines)


def _compatible_channels(engines: Sequence[Any]) -> bool:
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
    """One view over the per-replica trainer-side transfer groups.

    Every replica's trainer-side group is created inside the trainer process
    on the trainer's own card (vLLM builds it with the current device index),
    so one packed buffer can be broadcast to all of them. The packed producer
    allocates its buffers on ``device`` and each group asserts its input
    tensor is on its own device, so the devices have to agree; ``shared``
    records whether they do.
    """

    def __init__(self, engines: Sequence[Any]) -> None:
        self.groups = [engine.model_update_group for engine in engines]
        devices = [getattr(group, "device", None) for group in self.groups]
        self.device = devices[0] if devices else None
        self.shared = (
            self.device is not None
            and all(device is not None and device == self.device for device in devices)
        )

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
    if first.packed:
        from vllm.distributed.weight_transfer.packed_tensor import packed_nccl_broadcast_producer

        if group.shared:
            # Every replica's trainer-side group lives on the trainer's own
            # card, so one packed buffer can be broadcast to all of them: the
            # source is walked once, the chunks are packed once, and each
            # group receives the same bytes. Walking the source per replica
            # would repeat the trainer-side gather (a collective between the
            # trainer ranks) a different number of times per rank, and the
            # ranks would drift apart and hang.
            packed_nccl_broadcast_producer(
                iterator=first._checked_iter(source, meta),
                group=group,
                src=0,
                post_iter_func=lambda item: item[1],
                buffer_size_bytes=first.packed_buffer_size_bytes,
                num_buffers=first.packed_num_buffers,
            )
            return

        # The replica groups do not share a device, so a packed buffer cannot
        # be broadcast to all of them at once. The gather is a collective
        # between the trainer ranks and does not depend on the replica, so it
        # runs once and the receivers share the pass. The tensors move to the
        # host as they are produced: the producer copies them to its own card,
        # and holding them on the device would double the memory of a model
        # that barely fits.
        shared = [
            (
                name,
                tensor.to("cpu", non_blocking=False)
                if isinstance(tensor, torch.Tensor)
                else tensor,
            )
            for name, tensor in first._checked_iter(source, meta)
        ]
        for engine in engines:
            packed_nccl_broadcast_producer(
                iterator=iter(shared),
                group=engine.model_update_group,
                src=0,
                post_iter_func=lambda item: item[1],
                buffer_size_bytes=first.packed_buffer_size_bytes,
                num_buffers=first.packed_num_buffers,
            )
        del shared
        return
    for _, tensor in first._checked_iter(source, meta):
        # NCCL reads numel elements from data_ptr without inspecting strides.
        if isinstance(tensor, torch.Tensor) and not tensor.is_contiguous():
            tensor = tensor.contiguous()
        group.broadcast(tensor)


def _receive_dense_update(client: Any, update_info: dict[str, Any]) -> float:
    started = time.perf_counter()
    client.update_weights(update_info)
    return time.perf_counter() - started


async def _current_version(client: Any) -> Any:
    """Read the server label through either the adapter or its inner client."""
    inner = getattr(client, "_inner", client)
    read = getattr(inner, "current_version", None)
    if not callable(read):
        return None
    result = read()
    return await result if inspect.isawaitable(result) else result


def _read_current_version(client: Any) -> tuple[Any, float]:
    """Drive the async control RPC on a worker thread and record its duration."""
    started = time.perf_counter()
    result = asyncio.run(_current_version(client))
    return result, time.perf_counter() - started


def _begin_updates(
    engines: Sequence[Any], meta: Any, executor: ThreadPoolExecutor
) -> list[Future[float]]:
    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferUpdateInfo

    for engine in engines:
        engine.client.start_weight_update()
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
        futures.append(executor.submit(_receive_dense_update, engine.client, asdict(info)))
    for future in futures:
        if future.done():
            future.result()
    return futures


def send_weights_fanout(engines: Sequence[Any], source: Any) -> None:
    """Drive one or more dense channels with the same collective order on all ranks."""
    executor = None
    receiver_times: list[tuple[str | None, float, float, float]] = []
    expected_versions: list[str | None] = []
    try:
        # A rejected start or an already-failed update must not leave the other
        # trainers inside full_tensor while the sender reports an RPC failure.
        with channel_agreement("sender readiness"):
            first = engines[0]
            meta = source.metadata
            if not _compatible_channels(engines) or first.source is not source:
                raise ValueError("Incompatible weight fanout channels")
            for engine in engines:
                rank = getattr(engine, "rank", None)
                if rank is not None and engine.is_sender != (rank == 0):
                    raise ValueError("Dense fanout requires global rank 0 as its only sender")
            if any(getattr(m, "owners", None) is not None and m.owners[:1] != (0,) for m in meta):
                raise ValueError("Dense fanout requires global rank 0 as every first owner")
            if first.is_sender:
                executor = ThreadPoolExecutor(max_workers=len(engines))
                futures = _begin_updates(engines, meta, executor)

        # Once a collective is in flight, a lost peer can still require job
        # teardown. This gate covers ranks that have completed their traversal.
        with channel_agreement("receiver completion"):
            if first.is_sender:
                _broadcast(engines, source, meta)
                update_seconds = [future.result() for future in futures]
                for engine, elapsed in zip(engines, update_seconds, strict=True):
                    version = getattr(engine.client, "pending_weight_version", None)
                    expected_versions.append(version)
                    started = time.perf_counter()
                    engine.client.finish_weight_update()
                    finish_seconds = time.perf_counter() - started
                    receiver_times.append((version, elapsed, finish_seconds, 0.0))
                # Check every server label concurrently. Keep this inside the
                # receiver-completion agreement so every trainer rank observes
                # the same failed publication outcome.
                version_futures = [
                    executor.submit(_read_current_version, engine.client)
                    for engine in engines
                ]
                version_results: list[tuple[Any, float] | BaseException] = []
                for future in version_futures:
                    try:
                        version_results.append(future.result())
                    except BaseException as error:
                        version_results.append(error)
                for index, (result, expected) in enumerate(
                    zip(version_results, expected_versions, strict=True)
                ):
                    if isinstance(result, BaseException):
                        raise RuntimeError(
                            f"Failed to read weight version from replica {index}: {result}"
                        ) from result
                    actual, read_seconds = result
                    if expected is not None and not isinstance(actual, str):
                        raise RuntimeError(
                            f"Replica {index} returned invalid weight version {actual!r}; "
                            f"expected {expected!r}"
                        )
                    if isinstance(expected, str) and actual != expected:
                        raise RuntimeError(
                            f"Replica {index} has stale version {actual!r}, expected {expected}"
                        )
                    version, update_seconds, finish_seconds, _ = receiver_times[index]
                    receiver_times[index] = (version, update_seconds, finish_seconds, read_seconds)
            else:
                for _ in source.iter_full():
                    pass
    except BaseException:
        for engine in engines:
            engine._sent_meta = None
        raise
    finally:
        if executor is not None:
            # A failed broadcast may have left an RPC blocked inside NCCL.
            executor.shutdown(wait=False, cancel_futures=True)

    first._post_send_sync()
    if first.is_sender:
        for engine in engines:
            engine._sent_meta = meta
        for index, (version, update_seconds, finish_seconds, version_seconds) in enumerate(receiver_times):
            # The update RPC spans the receive and application of the shared
            # broadcast. Replica RPCs overlap and must not be summed as wall time.
            logger.info(
                "rl_weight_replica_publish generator_index=%d weight_version=%s "
                "update_rpc_seconds=%.9f finish_rpc_seconds=%.9f version_rpc_seconds=%.9f",
                index, version, update_seconds, finish_seconds, version_seconds,
            )
