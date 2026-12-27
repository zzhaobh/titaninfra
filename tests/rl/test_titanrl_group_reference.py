"""Check the pinned TitanRL buffer against group-mode routing and recovery semantics."""

import asyncio
from types import SimpleNamespace

import pytest

from titaninfra.rl.scheduling.group_buffer import GroupBuffer, GroupIdentity, close_cursor


@pytest.mark.parametrize("span,first", [(1, None), (3, 4), (None, 4)])
def test_upstream_window_and_release_across_a_resume_gap(span, first):
    from torchtitan.rl.controller.work_buffer import RolloutGroupWork, RolloutGroupWorkBuffer

    async def scenario():
        upstream = RolloutGroupWorkBuffer(
            RolloutGroupWorkBuffer.Config(), max_active_rollout_groups=3, window_size=span,
        )
        local = GroupBuffer[int](capacity=3, selection_span=span)
        entries = {}
        # Position 3 was committed before restart. Positions 2, 4 and 5 retain
        # their original IDs even though only three prompts need work.
        for pos in (2, 4, 5):
            identity = GroupIdentity("after-resume", pos, str(pos), 0, f"g1-{pos}")
            entries[pos] = local.acquire(identity)
            await upstream.add_work(RolloutGroupWork(group_id=pos, sample=identity.sample_id))
            assert (await upstream.claim_next()).group_id == pos

        async def finish(pos):
            entries[pos].settled = pos
            await upstream.finalize_work(SimpleNamespace(group_id=pos))

        async def take(pos):
            slot, _ = local.select()
            assert slot.identity.position == pos
            assert (await asyncio.wait_for(upstream.take_finalized(), 1)).group_id == pos

        await finish(5)
        await finish(4)
        waiting = asyncio.create_task(upstream.wait_for_slot())
        if first is not None:
            await take(first)
        if span is not None:
            assert local.select() is None
            blocked = asyncio.create_task(upstream.take_finalized())
            await asyncio.sleep(0)
            assert not blocked.done()
            await finish(2)
            assert (await asyncio.wait_for(blocked, 1)).group_id == local.select()[0].identity.position == 2
        else:
            await finish(2)
            await take(2)
        if first is None:
            await take(4)
        await take(5)
        await asyncio.sleep(0)
        assert local.available == 0 and not waiting.done()
        # A rejection frees one slot. The two selected items stay charged
        # across an unsuccessful publication until the owner closes.
        local.release(5)
        await upstream.release_active_groups(1, reason="untrainable_group")
        assert await asyncio.wait_for(waiting, 1)
        assert local.available == 1
        gauges = {metric.key: metric.value.value for metric in upstream.metrics()}
        assert gauges["rollout_buffer/available_active_slots"] == local.available
        cursor, gaps = close_cursor(2, {3: "3"}, tuple(item.identity for item in entries.values()))
        assert (cursor, gaps) == (6, {})
        await upstream.close()
        assert await upstream.take_finalized() is None
        assert await upstream.wait_for_slot() is False

    asyncio.run(scenario())
