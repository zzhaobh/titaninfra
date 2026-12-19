"""Grain stream quotas and global token budgets."""

import pytest

from tests.test_grain_plan import plan, stream
from titaninfra.data.grain_plan import bind_target


@pytest.mark.parametrize("dp,local,waves", [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 2)])
@pytest.mark.parametrize("mode", ["choose", "repeat"])
def test_finite_stream_budgets(tmp_path, dp, local, waves, mode):
    streams = [
        stream(tmp_path, [text] * count, name, pack_strategy="no_pack", **{mode: count if mode == "choose" else 1.0})
        for text, count, name in [("abcde", 4, "a"), ("vwxyz", 12, "b")]
    ]
    target = bind_target(4, -1, dp=dp, local_batch_size=local, pipeline_microbatches=waves)
    planner = plan(streams, 4, target)
    assert planner.main_steps == 16 // (dp * local * waves)
    while step := planner.plan():
        assert step.global_input_tokens == target
        planner.ack(step)
    assert planner.trained == planner.selected
    assert {sid: counts.input_tokens for sid, counts in planner.trained.items()} == {"a": 16, "b": 48}


def test_proportions_survive_exhaustion(tmp_path):
    streams = [
        stream(tmp_path, [text] * 64, name, proportion=weight, pack_strategy="no_pack")
        for text, name, weight in [("abcde", "a", 0.25), ("vwxyz", "b", 0.75)]
    ]
    planner = plan(streams, 4, 32, steps=16, seed=42)
    for _ in range(8):
        planner.ack(planner.plan())
    assert planner.trained["b"].input_tokens > planner.trained["a"].input_tokens
    while step := planner.plan():
        planner.ack(step)
    assert [planner.trained[s.sid].input_tokens for s in streams] == [256, 256]
    assert [s.config.proportion for s in streams] == [0.25, 0.75]
