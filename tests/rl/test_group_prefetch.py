"""Exercise packed rank delivery with the actual upstream prefetch loop."""

import asyncio
from collections import Counter
from dataclasses import dataclass, replace
from threading import Event

import pytest
import torch

from tests.rl.test_group_packing import _LAYOUT, _SPEC, _batcher, _group
from titaninfra.rl.expert_replay.container import RoutedExpertsReplayInput
from titaninfra.rl.services.group_packing import LocalGroupBatchBuilder
from titaninfra.rl.services.group_prefetch import PackedRDMAOwner


@dataclass
class _Handle:
    leaf: object
    batch_index: int
    dp_rank: int
    microbatch_index: int
    reads: list
    drops: list

    @property
    def identity(self):
        return self.batch_index, self.dp_rank, self.microbatch_index

    async def read(self):
        self.reads.append(self.identity)
        routes = self.leaf.model_kwargs["routed_experts"]
        assert isinstance(routes, torch.Tensor)
        return replace(self.leaf, model_kwargs={**self.leaf.model_kwargs, "routed_experts": routes.clone()})

    async def drop(self):
        self.drops.append(self.identity)


@pytest.fixture
def packed():
    return LocalGroupBatchBuilder(
        batcher_factory=_batcher, batcher_kwargs={**_LAYOUT, "num_prompts_per_train_step": 16},
    ).build(update_key="u", batch_index=3, groups=tuple(_group(i, tokens=7) for i in range(16)))


@pytest.fixture
def transport():
    registrations, reads, drops = [], [], []

    def register(leaf, *, min_bytes, batch_index, dp_rank, microbatch_index):
        assert min_bytes == 32
        registrations.append((batch_index, dp_rank, microbatch_index))
        return _Handle(leaf, batch_index, dp_rank, microbatch_index, reads, drops)

    return register, registrations, reads, drops


def test_reads_only_bound_column_and_recovers_ordered_routes(packed, transport):
    register, registrations, reads, drops = transport

    async def run():
        owner = await PackedRDMAOwner.register(packed, min_bytes=32, expert_replay=_SPEC, registrar=register)
        expected = packed.column(2)

        async def read(column):
            with pytest.raises(ValueError, match="receiver"):
                with column.open(dp_rank=1, expert_replay=_SPEC):
                    pass
            with column.open(dp_rank=2, expert_replay=_SPEC) as reader:
                assert len(reader) == len(expected.microbatch_groups)
                for (actual,), (source,) in zip(reader, expected.microbatch_groups, strict=True):
                    torch.testing.assert_close(actual.input, source.input, rtol=0, atol=0)
                    torch.testing.assert_close(actual.loss_mask, source.loss_mask, rtol=0, atol=0)
                    routes = actual.model_kwargs["routed_experts"]
                    assert isinstance(routes, RoutedExpertsReplayInput)
                    torch.testing.assert_close(
                        routes.tensor, source.model_kwargs["routed_experts"].tensor, rtol=0, atol=0,
                    )
                assert reader.read_s >= 0
            assert column.metadata.manifest == expected.manifest

        await owner.read_column(2, read)
        assert reads == [(3, 2, i) for i in range(len(expected.microbatch_groups))]
        assert not drops
        with pytest.raises(ValueError, match="already issued"):
            await owner.read_column(2, read)
        await owner.cancel()
        await owner.cancel()
        assert Counter(drops) == Counter(registrations)

    asyncio.run(run())


def test_cancellation_and_reader_error_keep_buffers_until_last_reader(packed, transport):
    register, registrations, _, drops = transport

    async def run():
        owner = await PackedRDMAOwner.register(packed, min_bytes=32, expert_replay=_SPEC, registrar=register)
        started = [asyncio.Event(), asyncio.Event()]
        finish = [asyncio.Event(), asyncio.Event()]

        async def read(column):
            rank = column.metadata.dp_rank
            started[rank].set()
            await finish[rank].wait()
            if rank == 1:
                raise RuntimeError("reader failed")

        first, second = (asyncio.create_task(owner.read_column(rank, read)) for rank in range(2))
        await asyncio.gather(*(event.wait() for event in started))
        first.cancel()
        await owner.cancel()
        await asyncio.sleep(0)
        assert not first.done()
        assert not drops
        finish[0].set()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not drops
        finish[1].set()
        with pytest.raises(RuntimeError, match="reader failed"):
            await second
        assert Counter(drops) == Counter(registrations)

    asyncio.run(run())


def test_registration_failure_drops_completed_handles(packed, transport):
    register, registrations, reads, drops = transport

    def fail_after_one(leaf, **kwargs):
        if registrations:
            raise RuntimeError("registration failed")
        return register(leaf, **kwargs)

    async def run():
        with pytest.raises(RuntimeError, match="registration failed"):
            await PackedRDMAOwner.register(packed, min_bytes=32, expert_replay=_SPEC, registrar=fail_after_one)
        assert drops == registrations
        assert len(drops) == 1
        assert not reads

    asyncio.run(run())


def test_invalid_column_is_rejected_before_registration(packed, transport):
    register, registrations, _, _ = transport
    manifest = replace(packed.manifest, rank_loss_tokens=(0,) * packed.manifest.layout.dp_degree)
    bad = replace(packed, manifest=manifest)

    async def run():
        with pytest.raises(ValueError, match="loss counts"):
            await PackedRDMAOwner.register(bad, min_bytes=32, expert_replay=_SPEC, registrar=register)
        assert not registrations

    asyncio.run(run())


def test_closing_prefetch_joins_the_running_read_and_cancels_queued_rows(packed, transport, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from torchtitan.rl.transport import rdma_microbatch

    register, registrations, reads, drops = transport
    closing = Event()
    second_started = Event()
    release_second = Event()
    blocked_read_completed = Event()

    class ObservedPool(ThreadPoolExecutor):
        def shutdown(self, *args, **kwargs):
            assert kwargs["cancel_futures"]
            closing.set()
            super().shutdown(*args, **kwargs)

    class BlockingHandle(_Handle):
        async def read(self):
            if self.microbatch_index == 1:
                second_started.set()
                assert release_second.wait(5)
                blocked_read_completed.set()
            return await super().read()

    def register_blocking(leaf, **kwargs):
        handle = register(leaf, **kwargs)
        return BlockingHandle(leaf, *handle.identity, reads, drops)

    monkeypatch.setattr(rdma_microbatch, "ThreadPoolExecutor", ObservedPool)

    async def run():
        owner = await PackedRDMAOwner.register(packed, min_bytes=32, expert_replay=_SPEC, registrar=register_blocking)

        def process(column):
            with column.open(dp_rank=0, expert_replay=_SPEC) as reader:
                assert len(reader) >= 3
                next(iter(reader))
                assert second_started.wait(5)
                raise RuntimeError("backward failed")

        async def read(column):
            await asyncio.to_thread(process, column)

        task = asyncio.create_task(owner.read_column(0, read))
        try:
            assert await asyncio.to_thread(closing.wait, 5)
            await owner.cancel()
            assert not task.done()
            assert not drops
            assert not blocked_read_completed.is_set()
        finally:
            release_second.set()
        with pytest.raises(RuntimeError, match="backward failed"):
            await task
        assert blocked_read_completed.is_set()
        assert reads == [(3, 0, 0), (3, 0, 1)]
        assert Counter(drops) == Counter(registrations)

    asyncio.run(run())
