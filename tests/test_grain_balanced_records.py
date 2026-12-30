"""Balance already shifted records without changing the logical Grain update."""

from dataclasses import replace

import pytest

from tests.test_grain_record_plan import plan
from tests.test_grain_record_plan import records as records
from titaninfra.data.elastic_plan import FiniteTail, PackedRow, StepPlan
from titaninfra.planning.inputs import place_grain_rows, place_record_rows


def _step(*lengths):
    return StepPlan(0, tuple(PackedRow(i, "s", str(i), n, 1, 1, n * n) for i, n in enumerate(lengths)))


def _grid(step, *, dp=2, local=2, **kwargs):
    return place_grain_rows(
        step, dp=dp, local_batch_size=local, record_batch_size=len(step.rows), balance_records=True, **kwargs,
    )


def _wave_widths(step, grid):
    return tuple(
        max(sum(step.rows[i].input_tokens for i in pair) for pair in wave)
        for wave in zip(*grid, strict=True)
    )


def test_pair_across_waves_preserves_every_shifted_record_and_the_original_default():
    step = _step(9, 8, 3, 4, 7, 6, 1, 2)
    ordered = place_record_rows(8, dp=2, local_batch_size=2)
    assert place_grain_rows(step, dp=2, local_batch_size=2, record_batch_size=8) == ordered
    assert _wave_widths(step, ordered) == (17, 13)
    grid = _grid(step)
    assert grid == (((0, 6), (3, 5)), ((1, 7), (2, 4)))
    assert _wave_widths(step, grid) == (10, 10)
    # Every pair fits exactly. Concatenating unshifted sequences would cost an extra slot.
    assert step.global_input_tokens == 40 and step.global_loss_tokens == step.global_trajectories == 8
    assert _grid(step) == grid


def test_group_unavoidable_overflow_in_one_wave_and_keep_the_complete_tail():
    step = _step(9, 8, 7, 6, 5, 3, 2, 1)
    assert _wave_widths(step, _grid(step)) == (11, 10)
    assert _wave_widths(step, _grid(step, dp=4)) == (11,)
    assert _wave_widths(step, _grid(step, dp=1)) == (11, 10, 10, 10)
    with pytest.raises(ValueError, match="divisible"):
        _grid(_step(9, 8, 7, 6, 5, 3))


@pytest.mark.parametrize("field", ["segment_squares", "visual_patches"])
def test_attention_and_image_work_balance_rank_loads_across_equal_length_waves(field):
    rows = _step(*([10] * 8)).rows
    work = (100, 97, 95, 94, 10, 8, 5, 1)
    step = StepPlan(0, tuple(replace(row, **{field: work[i]}) for i, row in enumerate(rows)))
    grid = _grid(step)
    assert _wave_widths(step, grid) == (20, 20)
    assert [sum(work[i] for pair in rank for i in pair) for rank in grid] == [205, 205]


def test_repeated_ties_keep_logical_occurrence_order_independent_of_digest():
    rows = tuple(PackedRow(200 + 3 * i, "s", str(i % 3), 10, 3, 1, 100, 4) for i in range(12))
    step = StepPlan(9, rows)
    assert _grid(step) == place_record_rows(12, dp=2, local_batch_size=2)
    assert step.digest == StepPlan(9, rows).digest


def test_token_budgets_historical_layouts_and_unqualified_record_shapes_stay_unchanged():
    step = _step(9, 8, 3, 4, 7, 6, 1, 2)
    for local in (1, 4):
        assert _grid(step, local=local) == place_record_rows(8, dp=2, local_batch_size=local)
    assert _grid(step, repeating=True) == place_record_rows(8, dp=2, local_batch_size=2)
    text = StepPlan(0, tuple(replace(r, trajectories=0, loss_tokens=r.input_tokens) for r in step.rows))
    assert _grid(text, record_trajectories=0) == place_record_rows(8, dp=2, local_batch_size=2)
    for args in (dict(dp=2, local_batch_size=2), dict(dp=1, local_batch_size=1, packed_trace="legacy")):
        assert place_grain_rows(step, **args, balance_records=True) == place_grain_rows(step, **args)
    with pytest.raises(ValueError, match="supervised records"):
        _grid(StepPlan(0, (*step.rows[:-1], replace(step.rows[-1], stream_id="other"))))
    with pytest.raises(ValueError, match="pipeline_microbatches"):
        _grid(step, pipeline_microbatches=2)


def test_native_cursor_and_pass_crossings_follow_the_sealed_update(records):
    lengths = (31, 30, 5, 3, 29, 27, 4, 5, 13, 20, 15, 10)
    source = records(lengths, repeat=2)
    original = plan(source, target=8 * 32)
    visited = []
    for update in range(3):
        before = original.snapshot()
        step = original.plan()
        refs = original.refs
        physical = [i for rank in _grid(step) for pair in rank for i in pair]
        logical = sorted(physical)
        assert logical == list(range(8))
        assert tuple(refs[i].row for i in logical) == step.rows
        visited.extend((refs[i].spans[0].occurrence.epoch, refs[i].spans[0].occurrence.index) for i in logical)
        assert original.plan() is step and original.refs is refs and original.snapshot() == before
        replay = plan(source, target=8 * 32, snapshot=before)
        restored = replay.plan()
        assert restored == step and replay.refs == refs and _grid(restored) == _grid(step)
        assert sorted(i for rank in _grid(restored, dp=4) for pair in rank for i in pair) == logical
        original.ack(step)
        replay.ack(restored)
        assert original.snapshot() == replay.snapshot()
        assert step.step == update
    assert original.plan() is None and visited == [(epoch, i) for epoch in range(2) for i in range(12)]
    with pytest.raises(FiniteTail, match="record_batch_size=8"):
        plan(records(lengths, choose=11), target=8 * 32)
