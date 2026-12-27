"""Only past receipts and live readiness may guide adaptive dispatch."""

import asyncio
from types import SimpleNamespace

import pytest

from titaninfra.rl.scheduling.adaptive_dispatch import AdaptiveDispatch, DispatchCost


def _receipt(seconds=8.0, padding=0.125):
    batch = {"compute/forward_backward_s": seconds, "packing/executed_padding_fraction": padding,
             "stream/group_ids": ["a", "b"]}
    return {
        "stream/dispatches": [[batch], [dict(batch, **{"compute/forward_backward_s": 7.0})]],
        "stream/early_backward_intervals": [[3.0, 12.0]],
    }


def test_cost_calibration_uses_one_wall_interval_and_slowest_rank():
    cost = DispatchCost.from_metrics(_receipt())
    assert cost == DispatchCost(seconds_per_group=4, extra_seconds=2)
    assert cost.savings(remaining_seconds=12, groups=2) == 6
    assert cost.savings(remaining_seconds=1, groups=2) == -1


def _untrimmed_receipt():
    metrics = _receipt()
    for (row,) in metrics["stream/dispatches"]:
        row["train_batch/padding_frac"] = row.pop("packing/executed_padding_fraction")
    return metrics


def test_untrimmed_uses_titanrl_padding_and_trimmed_uses_executed_padding():
    metrics = _untrimmed_receipt()
    assert DispatchCost.from_metrics(metrics) == DispatchCost(4, 2)
    for (row,) in metrics["stream/dispatches"]:
        row["packing/executed_padding_fraction"] = 0.0625
    assert DispatchCost.from_metrics(metrics) == DispatchCost(4, 1.5)


@pytest.mark.parametrize("bad", [None, True, float("nan"), -0.1, 1.1])
def test_invalid_full_width_padding_cannot_calibrate(bad):
    metrics = _untrimmed_receipt()
    metrics["stream/dispatches"][0][0]["train_batch/padding_frac"] = bad
    assert DispatchCost.from_metrics(metrics) is None


@pytest.mark.parametrize("key", ["packing/executed_padding_fraction", "packing/executed_slots_per_rank"])
def test_partial_trim_receipts_never_mix_widths(key):
    metrics = _untrimmed_receipt()
    metrics["stream/dispatches"][1][0][key] = 0.0625 if key.endswith("fraction") else 2048
    assert DispatchCost.from_metrics(metrics) is None


@pytest.mark.parametrize("metrics", [None, {}, _receipt(float("nan")), _receipt(padding=2), _receipt(12)])
def test_missing_or_inconsistent_observations_keep_fixed_threshold(metrics):
    assert DispatchCost.from_metrics(metrics) is None


def _groups(n):
    return tuple(SimpleNamespace(group_id=str(i), sample_id=str(i), rollouts=(), advantages=()) for i in range(n))


@pytest.mark.parametrize("gap,expected", [(0.25, []), (6.0, [["0", "1"], ["2", "3"]])])
def test_decision_depends_on_progress_and_cost_only(monkeypatch, gap, expected):
    calls = []
    now = 1.0
    monkeypatch.setattr("titaninfra.rl.scheduling.adaptive_dispatch._now", lambda: now)

    class Trainer:
        async def begin_stream(self, version):
            calls.append("begin")

        async def accumulate_stream(self, batch, version):
            calls.append([g.group_id for g in batch])

        async def finalize_stream(self, version):
            calls.append("step")

    async def run():
        nonlocal now
        groups = _groups(4)
        prior_cost = DispatchCost.from_metrics(_untrimmed_receipt())
        dispatch = AdaptiveDispatch(Trainer(), 1, 2, None, target=4, cost=prior_cost)
        dispatch.offer(groups[:1])
        now += gap
        dispatch.offer(groups[:2])
        await asyncio.sleep(0)
        if expected:
            assert dispatch.decisions[0]["predicted_savings_seconds"] == 6
            await dispatch.finish(groups, 1)
            assert calls == ["begin", *expected, "step"]
            assert [row["action"] for row in dispatch.decisions] == ["dispatch", "flush"]
        else:
            assert not calls and dispatch.task is None
            dispatch.whole(groups)
            assert [row["action"] for row in dispatch.decisions] == ["wait", "whole"]
        assert dispatch.batch_ids == expected

    asyncio.run(run())


def test_first_ready_backlog_uses_last_committed_period_until_live_progress(monkeypatch):
    now = 0.0
    monkeypatch.setattr("titaninfra.rl.scheduling.adaptive_dispatch._now", lambda: now)
    prior = DispatchCost.from_metrics({**_receipt(), "stream/progress_interval_s": 0.25})
    groups = _groups(6)
    dispatch = AdaptiveDispatch(None, 0, 2, target=6, cost=prior)
    dispatch.offer(groups[:3])
    decision, = dispatch.decisions
    assert decision["action"] == "wait"
    assert decision["remaining_seconds"] == 0.75
    assert decision["progress_source"] == "previous_commit"
    now += 0.75
    dispatch.offer(groups[:4])
    assert dispatch.decisions[-1]["progress_source"] == "live"
    assert dispatch.decisions[-1]["remaining_seconds"] == 1.5
    assert dispatch.progress_interval == 0.75
    dispatch.offer(groups)
    dispatch.whole(groups)
    assert [row["action"] for row in dispatch.decisions] == ["wait", "wait", "whole"]


def test_busy_trainer_reconsiders_all_new_groups_when_backward_returns(monkeypatch):
    now = 1.0
    monkeypatch.setattr("titaninfra.rl.scheduling.adaptive_dispatch._now", lambda: now)
    entered, release, again = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Trainer:
        async def begin_stream(self, version):
            pass

        async def accumulate_stream(self, batch, version):
            if not entered.is_set():
                entered.set()
                await release.wait()
            else:
                again.set()

        async def finalize_stream(self, version):
            return version + 1

    async def scenario():
        nonlocal now
        groups = _groups(6)
        dispatch = AdaptiveDispatch(Trainer(), 2, 2, target=6, cost=DispatchCost(4, 2))
        dispatch.offer(groups[:1])
        now += 6
        dispatch.offer(groups[:2])
        async with asyncio.timeout(3):
            await entered.wait()
            for count in (3, 4, 5):
                now += 5
                dispatch.offer(groups[:count])
            assert dispatch.batch_ids == [["0", "1"]]
            release.set()
            await again.wait()
            assert dispatch.batch_ids == [["0", "1"], ["2", "3", "4"]]
            assert await dispatch.finish(groups, 2) == 3
        assert dispatch.batch_ids[-1] == ["5"]
        assert [d["action"] for d in dispatch.decisions] == ["dispatch", "dispatch", "flush"]

    asyncio.run(scenario())
