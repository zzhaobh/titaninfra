"""Serial forward/backward dispatch while an RL draw is still resolving."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Any

from titaninfra.rl.types import RolloutGroup


class EarlyDispatch:
    """Accumulate immutable batches at one policy version before the optimizer step."""

    def __init__(self, trainer: Any, version: int, groups_per_batch: int, ready_window: int | None = None) -> None:
        self.ready_window = ready_window
        self.batch_ids: list[list[str]] = []
        self.trainer = trainer
        self.version = version
        self.groups_per_batch = groups_per_batch
        self.task: asyncio.Task[None] | None = None
        self.backward_intervals: list[tuple[float, float]] = []
        self._offered: list[RolloutGroup] = []
        self._batches: asyncio.Queue[tuple[RolloutGroup, ...] | None] = asyncio.Queue()
        self._closed = False
        self._aborting = False
        self._abort_task: asyncio.Task[None] | None = None
        self._finalizing = False

    def offer(self, admitted: Sequence[RolloutGroup]) -> None:
        """Queue each complete batch from the growing, irrevocable prefix."""
        if self._closed:
            raise RuntimeError("early dispatch is closed")
        if self.task is not None and self.task.done():
            self.task.result()
        start = len(self._offered)
        end = len(admitted) - (len(admitted) - start) % self.groups_per_batch
        for offset in range(start, end, self.groups_per_batch):
            self._enqueue(tuple(admitted[offset:offset + self.groups_per_batch]))
        if self.task is None and self._offered:
            self.task = asyncio.create_task(self._backward())

    def _enqueue(self, batch: tuple[RolloutGroup, ...]) -> None:
        self.batch_ids.append([group.group_id for group in batch])
        self._offered.extend(batch)
        self._batches.put_nowait(batch)

    async def _backward(self) -> None:
        await self.trainer.begin_stream(self.version)
        while not self._aborting:
            batch = await self._batches.get()
            if batch is None or self._aborting:
                return
            started = time.monotonic()
            await self.trainer.accumulate_stream(batch, self.version)
            self.backward_intervals.append((started, time.monotonic()))
            self._after_backward()

    def _after_backward(self) -> None:
        """The fixed policy queues full batches immediately and needs no wakeup."""

    async def finish(self, admitted: Sequence[RolloutGroup], version: int) -> Any:
        """Reconcile membership, flush the final batch and step exactly once."""
        if self.task is None or self._closed or version != self.version:
            raise RuntimeError("early dispatch has no matching frozen update")
        count = len(self._offered)
        if len(admitted) < count:
            raise RuntimeError("early dispatch lost an admitted group")
        if self.ready_window is not None:
            remaining = {group.group_id: group for group in admitted}
            if len(remaining) != len(admitted):
                raise RuntimeError("duplicate group in final selection")
            # Match the exact immutable trajectories (including R3 tensors) back to
            # the frozen draw. Only the order of already dispatched groups differs.
            try:
                ordered = [remaining.pop(group.group_id) for group in self._offered]
            except KeyError as exc:
                raise RuntimeError("early dispatch lost or repeated a group") from exc
            admitted = [*ordered, *remaining.values()]
        for before, after in zip(self._offered, admitted[:count], strict=True):
            # The tuple holds immutable rollout records. Comparing by identity
            # avoids comparing the route tensors stored inside the records.
            if (before.group_id != after.group_id or before.sample_id != after.sample_id
                    or before.rollouts is not after.rollouts or before.advantages != after.advantages):
                raise RuntimeError("early dispatch membership or advantages changed")
        self._flush(admitted)
        self._closed = True
        self._batches.put_nowait(None)
        await asyncio.shield(self.task)
        self._finalizing = True
        return await self.trainer.finalize_stream(version)

    def _flush(self, admitted: Sequence[RolloutGroup]) -> None:
        self.offer(admitted)
        remainder = tuple(admitted[len(self._offered):])
        if remainder:
            self._enqueue(remainder)

    async def abort(self) -> None:
        """Drain an active call, drop undispatched batches and discard gradients."""
        if self.task is None or self._finalizing:
            return
        if self._abort_task is None:
            self._closed = self._aborting = True
            self._batches.put_nowait(None)
            self._abort_task = asyncio.create_task(self._discard(self.task))
        await asyncio.shield(self._abort_task)

    async def _discard(self, task: asyncio.Task[None]) -> None:
        await asyncio.gather(task, return_exceptions=True)
        await self.trainer.abort_stream(self.version)
