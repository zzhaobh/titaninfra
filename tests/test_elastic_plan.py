"""Exact post-shift boundaries and elastic execution grids."""

import json
from dataclasses import FrozenInstanceError, asdict, replace
from hashlib import sha256

import pytest

from titaninfra.data import elastic_plan as ep
from titaninfra.data.elastic_plan import PackedRow, StepPlan, build_step_plan, place_rows


def rows(*sizes):
    return tuple(PackedRow(i + 10, "sft", f"span-{i}", size, 1, 1) for i, size in enumerate(sizes))


def test_prefix_stops_at_boundary_and_allows_next_step():
    source = rows(5, 3, 8)
    pending = iter(source)
    first = build_step_plan(pending, step=4, target=8)
    assert first.rows == source[:2]
    assert first.step == 4
    assert build_step_plan(pending, step=5, target=8).rows == source[2:]
    with pytest.raises(FrozenInstanceError):
        first.step = 9
    with pytest.raises(FrozenInstanceError):
        first.rows[0].input_tokens = 8


@pytest.mark.parametrize("sizes", [(3000,) * 5 + (1384,), (3000, 3000, 3000, 2192)])
def test_crossing_blocks_even_if_divisible_or_skipping_would_fit(sizes):
    source = rows(*sizes)
    pending = iter(source)
    with pytest.raises(ValueError, match="crossing") as exc:
        build_step_plan(pending, step=7, target=8192)
    for detail in ("step=7", "target=8192", "row_id=12", "sft", "span-2", "6000", "9000"):
        assert detail in str(exc.value)
    assert next(pending) == source[3]


@pytest.mark.parametrize("finite,reason", [(False, "short window"), (True, "finite tail")])
def test_short_prefix_can_be_replayed(finite, reason):
    source = rows(3, 4, 1)
    with pytest.raises(ValueError, match=reason) as exc:
        build_step_plan(source[:2], step=2, target=8, finite=finite)
    for detail in ("step=2", "target=8", "row_id=11", "sft", "reachable=7"):
        assert detail in str(exc.value)
    assert build_step_plan(source, step=2, target=8).rows == source


def test_exhaustion_and_supervision():
    with pytest.raises(ValueError, match="exhausted"):
        build_step_plan([], step=1, target=5, finite=True)
    with pytest.raises(ValueError, match="short window"):
        build_step_plan([], step=1, target=5)
    masked, supervised = rows(3, 2)
    masked = replace(masked, loss_tokens=0)
    with pytest.raises(ValueError, match="zero supervision"):
        build_step_plan([masked], step=1, target=3)
    plan = build_step_plan([masked, supervised], step=1, target=5)
    assert place_rows(plan, dp=2) == (((0,),), ((1,),))


@pytest.mark.parametrize(
    "change",
    [
        dict(row_id=-1),
        dict(stream_id=""),
        dict(content_digest=""),
        dict(input_tokens=0),
        dict(input_tokens=2.5),
        dict(loss_tokens=-1),
        dict(loss_tokens=5),
        dict(trajectories=-1),
        dict(trajectories=5),
        dict(segment_squares=-1),
        dict(visual_patches=-1),
        dict(loss_tokens=True),
    ],
)
def test_invalid_descriptor(change):
    with pytest.raises(ValueError):
        replace(rows(4)[0], **change)


def test_invalid_boundaries_and_duplicate_global_ids():
    row = rows(3)[0]
    with pytest.raises(ValueError, match="row_id"):
        build_step_plan([row, replace(row, stream_id="text")], step=0, target=6)
    with pytest.raises(ValueError, match="row_id"):
        StepPlan(0, rows(3, 4)[::-1])
    with pytest.raises(ValueError, match="step"):
        build_step_plan([], step=-1, target=6)
    with pytest.raises(ValueError, match="target"):
        build_step_plan([], step=0, target=0)


@pytest.mark.parametrize("dims", [(0, 1, 1), (3, -1, 1), (1, 1, 0), (True, 1, 1), (2, 1.5, 1)])
def test_invalid_grid(dims):
    with pytest.raises(ValueError):
        place_rows(StepPlan(0, rows(4)), dp=dims[0], local_batch_size=dims[1], pipeline_microbatches=dims[2])


def test_digest_contract():
    a, b = rows(4, 5)
    digest = StepPlan(3, (a, b)).digest
    assert digest == sha256(b'[1,3,[[10,"sft","span-0",4,1,1],[11,"sft","span-1",5,1,1]]]').hexdigest()
    assert digest == StepPlan(3, (replace(a, segment_squares=16, visual_patches=8), b)).digest
    assert digest != StepPlan(4, (a, b)).digest
    for change in (
        dict(row_id=9),
        dict(stream_id="x"),
        dict(content_digest="other"),
        dict(input_tokens=3),
        dict(loss_tokens=0),
        dict(trajectories=0),
    ):
        assert digest != StepPlan(3, (replace(a, **change), b)).digest
    swapped = replace(a, content_digest=b.content_digest), replace(b, content_digest=a.content_digest)
    assert StepPlan(3, swapped).digest != digest


@pytest.mark.parametrize("dp,groups,dummies", [(1, 3, 0), (2, 2, 1), (3, 1, 0), (4, 1, 1)])
def test_design_example(dp, groups, dummies):
    source = tuple(replace(r, loss_tokens=n) for r, n in zip(rows(3000, 3000, 2192), (600, 300, 124), strict=True))
    plan = build_step_plan(source, step=0, target=8192)
    assert (plan.global_input_tokens, plan.global_loss_tokens, plan.global_trajectories) == (8192, 1024, 3)
    ranks = place_rows(plan, dp=dp)
    assert len(ranks) == dp and all(len(rank) == groups for rank in ranks)
    slots = [i for rank in ranks for (i,) in rank]
    assert slots.count(None) == dummies
    assert sorted(i for i in slots if i is not None) == [0, 1, 2]
    assert len(slots) * 4096 == 8192 + 4096 + dummies * 4096


def test_reconstruct_after_resize_with_multiple_rows_and_pipeline_waves():
    source = rows(*range(1, 18))
    plan = build_step_plan(source, step=8, target=153)
    digest = plan.digest
    for dp, waves in [(8, 2), (4, 4), (16, 2), (3, 4)]:
        ranks = place_rows(plan, dp=dp, local_batch_size=2, pipeline_microbatches=2)
        assert ranks == place_rows(plan, dp=dp, local_batch_size=2, pipeline_microbatches=2)
        assert len(ranks) == dp and all(len(rank) == waves for rank in ranks)
        assert all(len(batch) == 2 for rank in ranks for batch in rank)
        indices = sorted(i for rank in ranks for batch in rank for i in batch if i is not None)
        assert indices == list(range(17))
        replay = StepPlan(8, tuple(plan.rows[i] for i in indices))
        assert replay.digest == digest
        assert (replay.global_input_tokens, replay.global_loss_tokens, replay.global_trajectories) == (153, 17, 17)


@pytest.mark.parametrize("signal", ["input_tokens", "segment_squares", "visual_patches"])
def test_skew_improves_over_cyclic(signal):
    source = tuple(replace(r, **{signal: v}) for r, v in zip(rows(10, 10, 10, 10), [100, 10, 100, 10], strict=True))
    ranks = place_rows(StepPlan(0, source), dp=2, local_batch_size=2)
    totals = [sum(getattr(source[i], signal) for i in rank[0]) for rank in ranks]
    assert totals == [110, 110]  # Cyclic assignment gives [200, 20].


def epochs(*sizes):
    def read(epoch, offset):
        for i, row in enumerate(rows(*sizes)[offset:], offset):
            yield replace(row, row_id=epoch * len(sizes) + i, content_digest=f"{epoch}:{i}")
        yield ep.END_EPOCH

    return read


def test_finite_groups_reserve_later_updates_and_commit_the_last_row_once():
    seen = []

    def read(epoch, offset):
        assert epoch == 0
        for i, row in enumerate(rows(1, 1, 1, 1, 2, 2, 24)[offset:], offset):
            seen.append(i)
            yield row
        yield ep.END_EPOCH

    # 32 inputs over three updates. An uncapped draw would consume six
    # rows immediately and leave no complete group for update two.
    scheduler = ep.StepScheduler(read, target=12)
    first = scheduler._plan(32, group_rows=2, denominator=3, max_rows=4)
    assert first.global_input_tokens == 4 and seen == [0, 1, 2, 3]
    assert scheduler.plan() is first and scheduler.cursor == ep.Cursor()
    scheduler.ack(first)
    cursor = scheduler.cursor
    second = scheduler._plan(64 - 4 * 3, group_rows=2, denominator=3, max_rows=2)
    assert seen == list(range(6)) and second.global_input_tokens == 4
    restored = ep.StepScheduler(read, target=12, cursor=cursor)
    replay = restored._plan(64 - 4 * 3, group_rows=2, denominator=3, max_rows=2)
    assert replay == second and seen[-2:] == [4, 5]
    restored.ack(replay)
    final = restored._plan(1, count_rows=True)
    assert final.global_input_tokens == 24 and seen[-1] == 6
    restored.ack(final)
    assert restored.plan() is None and restored.tail is None
    assert restored.cursor.offset == 7 and restored.cursor.step == 3


@pytest.mark.parametrize("needed", [-9, 0, 1])
def test_finite_groups_consume_at_least_one_group_after_overshoot(needed):
    scheduler = ep.StepScheduler(epochs(3, 4, 5, 6, 7), target=8)
    first = scheduler._plan(needed, group_rows=2, denominator=3, max_rows=4)
    assert [r.input_tokens for r in first.rows] == [3, 4]
    scheduler.ack(first)
    assert scheduler._plan(3, count_rows=True).global_input_tokens == 18


def test_finite_groups_use_exact_rational_midpoint_and_replay_the_shorter_prefix():
    # Four and eight tokens are equidistant from six. A single numerator
    # unit above six must choose eight even when floats cannot distinguish it.
    scale = 2**60
    scheduler = ep.StepScheduler(epochs(1, 3, 2, 2, 5), target=8)
    with pytest.raises(ep.Crossing):
        scheduler._plan(6 * scale, group_rows=2, denominator=scale, max_rows=4)
    assert scheduler.cursor == ep.Cursor()
    short = scheduler._plan(2, count_rows=True)
    assert short.global_input_tokens == 4
    scheduler.ack(short)
    assert scheduler._plan(3, count_rows=True).global_input_tokens == 9
    scheduler = ep.StepScheduler(epochs(1, 3, 2, 2, 5), target=8)
    assert scheduler._plan(6 * scale + 1, group_rows=2, denominator=scale, max_rows=4).global_input_tokens == 8


@pytest.mark.parametrize("options", [
    {"max_rows": 0}, {"max_rows": 3}, {"max_rows": True}, {"max_rows": 4.0},
    {"group_rows": 0}, {"group_rows": 1}, {"group_rows": True},
    {"denominator": 0}, {"denominator": True}, {"denominator": 1.5},
    {"target": False}, {"target": 1.5}, {"count_rows": True},
    {"max_rows": None, "target": 0}, {"max_rows": None, "denominator": 2},
])
def test_invalid_finite_group_budget_fails_before_reading(options):
    def unexpected_read(*_):
        pytest.fail("invalid group budget reached the source")

    scheduler = ep.StepScheduler(unexpected_read, target=8)
    with pytest.raises(ValueError):
        scheduler._plan(**({"target": 8, "group_rows": 2, "max_rows": 4} | options))
    assert scheduler.cursor == ep.Cursor()


def test_reserved_groups_cannot_wrap_or_consume_a_partial_group():
    with pytest.raises(ValueError, match="strict"):
        ep.StepScheduler(epochs(1), target=8, mode="infinite")._plan(8, group_rows=2, max_rows=2)
    scheduler = ep.StepScheduler(epochs(1), target=8)
    with pytest.raises(ep.FiniteTail):
        scheduler._plan(8, group_rows=2, max_rows=2)
    assert scheduler.cursor == ep.Cursor()
    with pytest.raises(ep.ShortWindow):
        ep.StepScheduler(lambda *_: iter(rows(1)), target=8)._plan(8, group_rows=2, max_rows=2)


def test_default_strict_and_explicit_drop():
    source = epochs(3, 3, 2, 3)
    strict = ep.StepScheduler(source, target=8)
    first = strict.plan()
    assert [r.input_tokens for r in first.rows] == [3, 3, 2]
    strict.ack(first)
    with pytest.raises(ValueError, match="finite tail.*step=1.*reachable=3"):
        strict.plan()
    drop = ep.StepScheduler(source, target=8, mode="drop_last")
    drop.ack(drop.plan())
    assert drop.plan() is None
    assert drop.tail.rows == (PackedRow(3, "sft", "0:3", 3, 1, 1),)
    assert drop.cursor.step == 1
    assert drop.plan() is None


def test_tail_audit_and_restore():
    a, b, c, d = rows(8, 2, 3, 1)
    data = (a, replace(b, loss_tokens=0), replace(c, stream_id="text", trajectories=0), d)
    calls = []

    def read(epoch, offset):
        calls.append(offset)
        yield from data[offset:]
        yield ep.END_EPOCH

    s = ep.StepScheduler(read, target=8, mode="drop_last")
    s.ack(s.plan())
    assert s.plan() is None
    audit = s.tail
    assert audit.rows == data[1:]
    assert audit.totals == (6, 2, 2)
    assert audit.by_stream == {"sft": (3, 1, 2), "text": (3, 1, 0)}
    assert s.plan() is None and s.tail is audit and calls == [0, 1]
    resumed = ep.StepScheduler(read, target=8, mode="drop_last", cursor=s.cursor)
    assert resumed.plan() is None and resumed.tail == audit


@pytest.mark.parametrize("mode", ["strict", "drop_last"])
def test_exact_end(mode):
    s = ep.StepScheduler(epochs(8), target=8, mode=mode)
    s.ack(s.plan())
    assert s.plan() is None and s.tail is None and s.cursor.step == 1


@pytest.mark.parametrize("sizes", [(), (3,)])
def test_no_zero_step_success(sizes):
    s = ep.StepScheduler(epochs(*sizes), target=8, mode="drop_last")
    with pytest.raises(ValueError, match="no trainable"):
        s.plan()
    assert s.tail is None


@pytest.mark.parametrize("failure", ["window", "io", "crossing", "zero supervision", "row_id"])
def test_no_drop_on_failure(failure):
    def read(epoch, offset):
        if offset == 0:
            yield rows(8)[0]
            pytest.fail("extra pull")
        yield PackedRow(11, "sft", "next", 3, 0, 1)
        if failure == "io":
            raise OSError("io")
        if failure == "window":
            return
        if failure == "row_id":
            yield PackedRow(11, "sft", "dup", 1, 0, 1)
        else:
            yield PackedRow(12, "sft", "last", 6 if failure == "crossing" else 5, 0, 1)
        yield ep.END_EPOCH

    s = ep.StepScheduler(read, target=8, mode="drop_last")
    s.ack(s.plan())
    saved = s.cursor
    for _ in range(2):
        with pytest.raises(OSError if failure == "io" else ValueError, match=failure):
            s.plan()
        assert s.cursor == saved and s.tail is None


def test_infinite_restart_before_ack_and_resize():
    def source(epoch, offset):
        sizes = (3, 3, 2, 3) if epoch == 0 else (3, 2, 3, 3) if epoch == 1 else (2, 3, 3, 3)
        return epochs(*sizes)(epoch, offset)

    s = ep.StepScheduler(source, target=8, mode="infinite")
    s.ack(s.plan())
    saved = json.loads(json.dumps(asdict(s.cursor)))
    p = s.plan()
    assert p is s.plan() and p.step == 1
    assert [r.content_digest for r in p.rows] == ["0:3", "1:0", "1:1"]
    assert asdict(s.cursor) == saved
    r = ep.StepScheduler(source, target=8, mode="infinite", cursor=ep.Cursor(**saved))
    q = r.plan()
    assert q.digest == p.digest
    for dp in (8, 4, 16, 3):
        grid = place_rows(q, dp=dp)
        assert len(grid) == dp and all(len(rank) == 1 for rank in grid)
        assert sorted(i for rank in grid for (i,) in rank if i is not None) == [0, 1, 2]
    with pytest.raises(ValueError, match="pending"):
        r.ack(p)
    r.ack(q)
    assert (r.cursor.step, r.cursor.epoch, r.cursor.offset) == (2, 1, 2)
    assert [row.row_id for row in r.plan().rows] == [6, 7, 8]


def test_infinite_spans_many_epochs_and_rejects_reused_ids():
    s = ep.StepScheduler(epochs(2), target=8, mode="infinite")
    assert [r.content_digest for r in s.plan().rows] == ["0:0", "1:0", "2:0", "3:0"]
    bad = ep.StepScheduler(lambda e, o: epochs(8)(0, o), target=8, mode="infinite")
    bad.ack(bad.plan())
    with pytest.raises(ValueError, match="row_id"):
        bad.plan()


@pytest.mark.parametrize("first", [(), (3,)])
def test_infinite_empty_epoch_stops_immediately(first):
    calls = []

    def read(epoch, offset):
        calls.append(epoch)
        assert epoch <= 1
        return epochs(*first if epoch == 0 else ())(epoch, offset)

    s = ep.StepScheduler(read, target=8, mode="infinite")
    with pytest.raises(ValueError, match="empty epoch"):
        s.plan()
    assert calls == ([0, 1] if first else [0])


def test_infinite_crossing_and_unknown_mode():
    s = ep.StepScheduler(epochs(3, 3, 2, 3), target=8, mode="infinite")
    s.ack(s.plan())
    with pytest.raises(ValueError, match="crossing.*reachable=6,9"):
        s.plan()
    with pytest.raises(ValueError, match="crossing"):
        ep.StepScheduler(epochs(3), target=8, mode="infinite").plan()
    with pytest.raises(ValueError, match="mode"):
        ep.StepScheduler(epochs(3), target=8, mode="drop")


@pytest.mark.parametrize(
    "state",
    [
        (0, 0, 1, -1),
        (0, 1, 0, -1),
        (0, 0, 0, 0),
        (1, 0, 0, 0),
        (2, 0, 1, 9),
        (2, 1, 1, 0),
        (1, 2, 3, 3),
        (4, 1, 1, 2),
        (True, 0, 1, 0),
        (1, False, 1, 0),
        (1, 0, True, 0),
        (1, 0, 1, False),
        (-1, 0, 0, -1),
        (1, -1, 1, 0),
        (1, 0, -1, 0),
        (1, 0, 1, -1),
    ],
)
def test_impossible_cursor(state):
    with pytest.raises(ValueError):
        ep.Cursor(*state)


@pytest.mark.parametrize("mode", ["strict", "drop_last"])
def test_finite_restore_rejects_other_epochs(mode):
    with pytest.raises(ValueError, match="epoch"):
        ep.StepScheduler(epochs(), target=8, mode=mode, cursor=ep.Cursor(1, 1, 1, 9))


def test_restore_shape_and_row_budget():
    with pytest.raises(TypeError, match="cursor"):
        ep.StepScheduler(epochs(), target=8, cursor={})
    with pytest.raises(ValueError, match="cursor"):
        ep.StepScheduler(epochs(), target=2, mode="infinite", cursor=ep.Cursor(1, 1, 2, 100))


@pytest.mark.parametrize("mode", ["strict", "drop_last", "infinite"])
def test_sparse_ids_restart_at_epoch_end(mode):
    def read(epoch, offset):
        for i in range(offset, 2):
            yield PackedRow(100 * epoch + 10 * i + 7, "text", f"{epoch}:{i}", 4, 1, 0)
        yield ep.END_EPOCH

    s = ep.StepScheduler(read, target=8, mode=mode)
    s.ack(s.plan())
    assert s.cursor == ep.Cursor(1, 0, 2, 17)
    restarted = ep.StepScheduler(read, target=8, mode=mode, cursor=s.cursor)
    if mode == "infinite":
        p = restarted.plan()
        assert [r.row_id for r in p.rows] == [107, 117]
        assert p.digest == s.plan().digest
        restarted.ack(p)
        assert restarted.cursor == ep.Cursor(2, 1, 2, 117)
    else:
        assert restarted.plan() is None


@pytest.mark.parametrize("waves", [1, 2])
def test_conflicting_loads(waves):
    source = tuple(
        replace(r, segment_squares=r.input_tokens, visual_patches=160 * (i % 2))
        for i, r in enumerate(rows(*([9, 1, 9, 1] * waves)))
    )
    grid = place_rows(StepPlan(0, source), dp=2, local_batch_size=2, pipeline_microbatches=waves)
    totals = []
    for rank in grid:
        assert len(rank) == waves
        indices = [i for batch in rank for i in batch]
        totals.append((sum(source[i].input_tokens for i in indices), sum((18, 162)[i % 2] for i in indices)))
    assert totals == [(10 * waves, 180 * waves)] * 2


@pytest.mark.parametrize("mode", ["strict", "drop_last", "infinite"])
def test_retry_window_only(mode):
    ready = False

    def source(epoch, offset):
        yield from rows(3, 5)[: 2 if ready else 1]

    s = ep.StepScheduler(source, target=8, mode=mode)
    with pytest.raises(ep.ShortWindow):
        s.plan()
    assert s.cursor == ep.Cursor() and s.tail is None
    ready = True
    assert s.plan() == StepPlan(0, rows(3, 5))
    assert s.cursor == ep.Cursor()


def test_distinct_boundary_errors():
    with pytest.raises(ep.ShortWindow):
        build_step_plan(rows(3), step=0, target=8)
    with pytest.raises(ep.FiniteTail):
        build_step_plan(rows(3), step=0, target=8, finite=True)
    with pytest.raises(ep.FiniteTail):
        ep.StepScheduler(epochs(3), target=8).plan()
    with pytest.raises(ep.Crossing):
        ep.StepScheduler(epochs(3, 6), target=8, mode="drop_last").plan()


def test_global_token_mix_precedes_placement_and_empty_rank_masking(tmp_path):
    from tests.test_grain_plan import stream
    from tests.test_stream_loss_data import _build, _check, _grain

    # The same 40-token update fits 15 short rows. DP 64 has 49 entirely empty ranks.
    sources = [
        stream(tmp_path, [text] * n, sid, proportion=0.5, pack_strategy="no_pack").config
        for sid, text, n in [("z", "ABC", 10), ("a", "xyzab", 5)]
    ]
    cfg = replace(_grain(sources), global_batch_size=8, steps=1, shuffle=False)
    with _build(cfg) as loader:
        assert loader.mix_unit == "input_tokens"
        before = loader.state_dict()
        step, refs, _ = loader._plan()
        assert "".join(r.row.stream_id for r in refs) == "zaz" * 5
        for sid, size in (("z", 10), ("a", 5)):
            indices = [ref.spans[0].occurrence.index for ref in refs if ref.row.stream_id == sid]
            assert indices == list(range(size))
        original = None
        for dp in (1, 2, 8, 64):
            grid = place_rows(step, dp=dp, local_batch_size=2)
            records = []
            empty = 0
            for waves in grid:
                # Simulate each rank's actual CPU collation on one process.
                _, rows = loader._local(step, refs, (waves,))
                records.extend(rows)
                empty += not rows
                for batch, slots in zip(loader.batches, waves, strict=True):
                    _check(batch)
                    for index, labels, padding in zip(
                        slots, batch.labels.split(5), batch.padding_mask.split(5), strict=True
                    ):
                        if index is None:
                            assert padding.all() and labels.eq(-100).all()
                        else:
                            width = 2 if refs[index].row.stream_id == "z" else 4
                            assert int((~padding).sum()) == int(labels.ne(-100).sum()) == width
            assert empty == max(0, dp - len(refs))
            records.sort()
            assert [i for i, *_ in records] == list(range(15))
            if original is None:
                original = records
            assert records == original and loader.state_dict() == before
        assert step.global_input_tokens == step.global_loss_tokens == 40
