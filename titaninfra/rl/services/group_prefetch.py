"""Optional RDMA delivery of a checked, already packed trainer batch."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import torch
from torch.utils import _pytree

from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.services.group_packing import PackedRankBatch, _validate_leaf, validate_packed_rank_batch

if TYPE_CHECKING:
    from torchtitan.rl.trainer.batcher import TrainingMicrobatch
    from torchtitan.rl.transport.rdma_microbatch import RDMAMicrobatch, RegisterRDMAMicrobatch

    from titaninfra.config import ExpertReplayConfig
    from titaninfra.rl.services.group_packing import PackedGroupBatch


def _monarch_register() -> RegisterRDMAMicrobatch:
    try:
        from torchtitan.rl.actors.monarch.rdma_microbatch import MonarchRDMAMicrobatch
    except ImportError as error:
        raise RuntimeError("Packed RDMA prefetch requires the pinned TorchTitan Monarch RDMA runtime") from error
    return MonarchRDMAMicrobatch.register


def _wire_microbatch(leaf: TrainingMicrobatch, *, min_bytes: int) -> TrainingMicrobatch:
    routes = leaf.model_kwargs.get("routed_experts")
    if routes is not None:
        if not isinstance(routes, RoutedExpertsReplayInput):
            raise ValueError("Packed RDMA requires the native R3 payload")
        leaf = replace(leaf, model_kwargs={**leaf.model_kwargs, "routed_experts": routes.tensor})
    # The pinned registrar uses a contiguous byte view and rebuilds a CPU
    # tensor on each read. Fail before registering the first handle.
    for value in _pytree.tree_leaves({field.name: getattr(leaf, field.name) for field in fields(leaf)}):
        if isinstance(value, torch.Tensor) and value.nbytes >= min_bytes:
            if value.device.type != "cpu" or not value.is_contiguous():
                raise ValueError("Packed RDMA requires contiguous CPU tensors at the registration threshold")
    return leaf


def _check_ref(ref: RDMAMicrobatch, *, batch_index: int, dp_rank: int, row: int) -> None:
    from torchtitan.rl.transport.rdma_microbatch import RDMAMicrobatch

    if not isinstance(ref, RDMAMicrobatch) or (
        ref.batch_index, ref.dp_rank, ref.microbatch_index
    ) != (batch_index, dp_rank, row):
        raise ValueError("Packed RDMA handle refers to a different batch, DP column or row")


@dataclass(frozen=True, slots=True)
class PackedRDMARankBatch:
    """Serializable rank column. The receiver must close its reader before replying."""

    metadata: PackedRankBatch
    handles: tuple[RDMAMicrobatch, ...]

    @contextmanager
    def open(
        self, *, dp_rank: int, expert_replay: ExpertReplayConfig | None,
    ) -> Iterator[PackedRDMAReader]:
        """Supply len() and one in-order pass to the pinned training engine."""
        reader = PackedRDMAReader(self, dp_rank=dp_rank, expert_replay=expert_replay)
        try:
            yield reader
        finally:
            reader.close()


class PackedRDMAReader:
    """Check each unpacked row and keep prefetch cancellation explicit."""

    def __init__(
        self, column: PackedRDMARankBatch, *, dp_rank: int, expert_replay: ExpertReplayConfig | None,
    ) -> None:
        from torchtitan.rl.transport.rdma_microbatch import RDMAMicrobatchPrefetcher

        meta = column.metadata
        layout = meta.manifest.layout
        if (
            type(dp_rank) is not int or dp_rank != meta.dp_rank or not 0 <= dp_rank < layout.dp_degree
            or layout.num_pp_microbatches != 1 or meta.microbatch_groups
            or not column.handles or len(column.handles) != layout.num_microbatch_groups
        ):
            raise ValueError("Packed RDMA column does not match the receiver or packed layout")
        for row, handle in enumerate(column.handles):
            _check_ref(handle, batch_index=meta.manifest.batch_index, dp_rank=dp_rank, row=row)

        self._metadata = meta
        self._expert_replay = expert_replay
        self._prefetcher = RDMAMicrobatchPrefetcher(list(column.handles))
        self._rows = self._read_rows()
        self._iterated = False
        self._closed = False

    @property
    def read_s(self) -> float:
        return self._prefetcher.read_s

    def __len__(self) -> int:
        return len(self._prefetcher)

    def __iter__(self) -> Iterator[list[TrainingMicrobatch]]:
        if self._iterated or self._closed:
            raise RuntimeError("Packed RDMA reader supports one open pass")
        self._iterated = True
        return self._rows

    def close(self) -> None:
        self._closed = True
        self._rows.close()

    def _read_rows(self) -> Generator[list[TrainingMicrobatch], None, None]:
        meta = self._metadata
        manifest = meta.manifest
        expected = (manifest.rank_loss_tokens[meta.dp_rank], manifest.rank_routing_tokens[meta.dp_rank])
        total_loss = total_routing = 0
        rows = iter(self._prefetcher)
        try:
            for index, (leaf,) in enumerate(rows):
                routes = leaf.model_kwargs.get("routed_experts")
                if routes is not None:
                    if not isinstance(routes, torch.Tensor):
                        raise ValueError("Packed RDMA R3 payload did not deserialize to a tensor")
                    leaf = replace(leaf, model_kwargs={
                        **leaf.model_kwargs, "routed_experts": RoutedExpertsReplayInput(routes),
                    })
                loss, routing = _validate_leaf(
                    leaf, slots=manifest.layout.slots_per_rank, expert_replay=self._expert_replay,
                )
                total_loss += loss
                total_routing += routing
                if (
                    total_loss > expected[0] or total_routing > expected[1]
                    or (index == len(self) - 1 and (total_loss, total_routing) != expected)
                ):
                    raise ValueError("Packed RDMA rows disagree with the verified column token counts")
                yield [leaf]
        finally:
            # Generator.close joins the in-flight read and cancels queued reads
            # in the pinned prefetcher, including when forward/backward throws.
            rows.close()


async def _wait_for_completion[T](task: asyncio.Future[T]) -> T:
    """Defer waiter cancellation until the underlying operation has answered."""
    cancelled = None
    while True:
        try:
            result = await asyncio.shield(task)
            break
        except asyncio.CancelledError as error:
            if task.cancelled():
                raise
            cancelled = error
    if cancelled is not None:
        raise cancelled
    return result


async def _drop_all(handles: tuple[RDMAMicrobatch, ...]) -> None:
    # Upstream Batcher.maybe_release_oldest_batch ties drops to its own FIFO
    # on add_training_samples. The owner here releases this checked batch by
    # identity. Gather every per-handle drop, including after any drop fails.
    results = await asyncio.gather(*(handle.drop() for handle in handles), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


class PackedRDMAOwner:
    """Keep registrations live until every issued column call has ended.

    Keep this owner on the registration host. A column callback may fan out
    to several trainer readers. It must join their replies before it ends,
    including after any one reader fails. Each column is issued once.
    """

    def __init__(self, columns: tuple[PackedRDMARankBatch, ...]) -> None:
        self._columns = columns
        self._pending = set(range(len(columns)))
        self._active = set()
        self._release: asyncio.Task[None] | None = None

    @classmethod
    async def register(
        cls,
        batch: PackedGroupBatch,
        *,
        min_bytes: int,
        expert_replay: ExpertReplayConfig | None,
        registrar: RegisterRDMAMicrobatch | None = None,
    ) -> PackedRDMAOwner:
        """Explicitly opt in and register each validated CPU column under its manifest."""
        if type(min_bytes) is not int or min_bytes <= 0:
            raise ValueError("Packed RDMA min_bytes must be a positive integer")
        manifest = batch.manifest
        layout = manifest.layout
        if (
            type(manifest.batch_index) is not int or manifest.batch_index < 0 or layout.dp_degree <= 0
            or layout.num_pp_microbatches != 1
            or any(len(group) != 1 or len(group[0]) != layout.dp_degree for group in batch.microbatch_groups)
        ):
            raise ValueError("Packed RDMA requires the full DP grid with one microbatch per group")
        register = _monarch_register() if registrar is None else registrar
        source_columns = tuple(batch.column(rank) for rank in range(layout.dp_degree))
        prepared = []
        for column in source_columns:
            validate_packed_rank_batch(
                column, dp_rank=column.dp_rank, dp_degree=layout.dp_degree, num_pp_microbatches=1,
                slots_per_rank=layout.slots_per_rank, expert_replay=expert_replay,
            )
            prepared.append(tuple(_wire_microbatch(leaf, min_bytes=min_bytes) for (leaf,) in column.microbatch_groups))

        columns = []
        registered = []
        try:
            for column, leaves in zip(source_columns, prepared, strict=True):
                handles = []
                for row, leaf in enumerate(leaves):
                    handle = register(
                        leaf, min_bytes=min_bytes, batch_index=manifest.batch_index,
                        dp_rank=column.dp_rank, microbatch_index=row,
                    )
                    if callable(getattr(handle, "drop", None)):
                        registered.append(handle)
                    _check_ref(handle, batch_index=manifest.batch_index, dp_rank=column.dp_rank, row=row)
                    handles.append(handle)
                columns.append(PackedRDMARankBatch(replace(column, microbatch_groups=()), tuple(handles)))
        except BaseException:
            await _wait_for_completion(asyncio.create_task(_drop_all(tuple(registered))))
            raise
        return cls(tuple(columns))

    async def read_column[T](
        self, dp_rank: int, read: Callable[[PackedRDMARankBatch], Awaitable[T]],
    ) -> T:
        """Run one column callback and drain it even if the caller cancels."""
        if type(dp_rank) is not int or dp_rank not in self._pending:
            raise ValueError("Packed RDMA column is invalid, already issued or cancelled")
        self._pending.remove(dp_rank)
        self._active.add(dp_rank)

        async def run() -> T:
            try:
                return await read(self._columns[dp_rank])
            finally:
                self._active.remove(dp_rank)
                if not self._pending and not self._active:
                    await self._release_buffers()

        return await _wait_for_completion(asyncio.create_task(run()))

    async def cancel(self) -> None:
        """Abandon unissued columns. An active call still owns its buffers."""
        self._pending.clear()
        if not self._active:
            await self._release_buffers()

    async def _release_buffers(self) -> None:
        if self._release is None:
            handles = tuple(handle for column in self._columns for handle in column.handles)
            self._columns = ()
            self._release = asyncio.create_task(_drop_all(handles))
        await _wait_for_completion(self._release)
