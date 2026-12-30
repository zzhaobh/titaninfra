import json
from dataclasses import replace

import pytest

from titaninfra.config import PackStrategy, StreamConfig
from titaninfra.data.elastic_plan import Crossing
from titaninfra.data.grain_packing import Probe, Stream, digest
from titaninfra.data.grain_plan import Planner, ProbeLimit


@pytest.fixture
def messages(tmp_path, monkeypatch):
    from titaninfra.data.grain_sources import IndexedSource

    path = tmp_path / "rows.jsonl"
    path.write_text('{"messages":[]}\n' * 3)
    config = StreamConfig(
        local=str(path), stream_id="a", family="qwen3", data_type="messages", pack_strategy="full_sample"
    )
    a = Stream(config, IndexedSource.from_stream(config), None, "assets")
    calls = []

    def probe(self, req, seq_len):
        calls.extend(req)
        return tuple(
            Probe(o, None, "bad" if o.index == 2 else None, digest(o), [7, 9, 0][o.index], int(o.index != 2), 0, (), 0)
            for o in req
        )

    monkeypatch.setattr(Stream, "probe", probe)
    return a, calls


def make(a, **opts):
    return Planner(
        [a],
        **(
            dict(
                reader=Stream.probe,
                seq_len=8,
                target=10,
                steps=4,
                mode="infinite",
                shuffle=False,
                budget_policy="cumulative",
            )
            | opts
        ),
    )


def test_tie_epoch_rollback_and_resume(messages):
    a, calls = messages
    p = make(a)
    initial = p.snapshot()
    first = p.plan()
    assert first.global_input_tokens == 6 and p.plan() is first and p.snapshot() == initial
    p.ack(first)
    assert p.state["positions"]["a"] == [1, 0]
    second = p.plan()
    assert [r.input_tokens for r in second.rows] == [8, 6]
    p.ack(second)
    assert p.kernel.cursor.epoch == 1 and p.audit == {"a": {"bad": 1}}
    saved = json.loads(json.dumps(p.snapshot()))
    third = p.plan()
    assert third.global_input_tokens == 8 and len(p.refs) == 1
    p.ack(third)
    assert p.kernel.cursor.epoch == 1 and p.kernel.cursor.offset == 2 and p.state["draw"] == 2
    assert p.state["positions"]["a"] == [2, 0] and p.audit == {"a": {"bad": 1}}
    fourth = p.plan()
    assert [r.row_id for r in fourth.rows] == [4, 5]
    assert p.refs[0].spans[0].occurrence.epoch == 2
    p.ack(fourth)
    assert p.plan() is None and p.trained["a"] == (42, 6, 6)
    assert len(calls) == len(set(calls))
    q = make(a, snapshot=saved, lookahead=1)
    for step in (third, fourth):
        resumed = q.advance()
        assert resumed == step
        q.ack(resumed)
    assert q.snapshot() == p.snapshot()
    with pytest.raises(ValueError, match="snapshot drift"):
        make(a, snapshot=saved, budget_policy="exact")
    anchor = saved["anchor"]
    anchor["previous"]["trained"]["a"][0] = 14
    anchor["binding"] = digest((anchor["previous"], anchor["step_digest"]))
    saved.pop("checksum")
    saved["checksum"] = digest(saved)
    with pytest.raises(ValueError, match="count drift"):
        make(a, snapshot=saved)


@pytest.mark.parametrize(
    "target,expected",
    [
        (20, [14, 28, 14, 28]),  # 6 + 8 + 6 would hit the target in a partial group.
        (21, [14, 28, 14, 28]),  # Exactly between groups, select the shorter prefix.
        (22, [28, 14, 28, 14]),  # Prefer the larger prefix and carry its surplus.
    ],
)
def test_complete_groups_carry_and_replay(messages, target, expected):
    a, calls = messages
    opts = dict(group_layout=(2, 1, 1), target=target, lookahead=1)
    p = make(a, **opts)
    snapshots = []
    plans = []
    for step, tokens in enumerate(expected, 1):
        before = p.snapshot()
        selected = p.advance()
        assert p.plan() is selected and p.snapshot() == before
        assert selected.global_input_tokens == tokens
        assert len(selected.rows) == len(p.refs) == 2 * (tokens // 14)
        assert selected.global_loss_tokens == selected.global_trajectories == len(p.refs)
        assert tuple(ref.row for ref in p.refs) == selected.rows
        p.ack(selected)
        assert p.trained["a"].input_tokens == sum(expected[:step])
        assert -8 <= p.trained["a"].input_tokens - target * step < 8
        assert p.kernel.cursor.offset == 2
        assert p.audit["a"].get("bad", 0) == p.kernel.cursor.epoch
        plans.append(selected)
        snapshots.append(json.loads(json.dumps(p.snapshot())))
    assert len(calls) == len(set(calls))
    assert [row.row_id for plan in plans for row in plan.rows] == list(range(12))
    for step, snapshot in enumerate(snapshots[:-1], 1):
        assert snapshot["group_layout"] == [2, 1, 1]
        resumed = make(a, **opts, snapshot=snapshot)
        for plan in plans[step:]:
            next_step = resumed.advance()
            assert next_step == plan
            resumed.ack(next_step)
        assert resumed.snapshot() == p.snapshot()


def test_group_crosses_epoch_without_committing_lookahead(messages):
    a, calls = messages
    opts = dict(group_layout=(3, 1, 1), target=24, window=1)
    p = make(a, **opts)
    selected = p.plan()
    assert [s.occurrence.epoch for ref in p.refs for s in ref.spans] == [0, 0, 1]
    assert [row.input_tokens for row in selected.rows] == [6, 8, 6]
    assert not p.kernel.cursor.step and p.trained["a"].input_tokens == 0
    p.ack(selected)
    saved = p.snapshot()
    assert (p.kernel.cursor.epoch, p.kernel.cursor.offset) == (1, 1)
    assert p.audit["a"] == {"bad": 1}
    following = p.plan()
    assert [row.input_tokens for row in following.rows] == [8, 6, 8]
    assert p.snapshot() == saved and len(calls) == len(set(calls))
    assert make(a, **opts, snapshot=saved).advance() == following


def test_saved_groups_keep_their_prefix_after_resize_and_positive_rounding(messages, monkeypatch):
    a, _ = messages

    def one_row_per_epoch(self, req, seq_len):
        return tuple(
            Probe(
                o, None, None if o.index == 0 else "bad", digest(o), 2 if o.index == 0 else 0,
                int(o.index == 0), 0, (), 0,
            )
            for o in req
        )

    monkeypatch.setattr(Stream, "probe", one_row_per_epoch)
    p = make(a, group_layout=(3, 1, 1), seq_len=1, target=5)
    first = p.plan()
    p.ack(first)
    # The first six one-token rows really consumed six epochs. A restored
    # anchor must use that ledger, even though the nominal budget is five.
    assert first.global_input_tokens == p.kernel.cursor.epoch + p.kernel.cursor.offset == 6
    p.ack(p.plan())
    saved = json.loads(json.dumps(p.snapshot()))
    resumed = make(a, group_layout=(2, 1, 1), seq_len=1, target=5, snapshot=saved)
    assert resumed.snapshot() == p.snapshot() and resumed.group_layout == (3, 1, 1)
    assert resumed.plan() == p.plan()


def test_short_target_and_legacy_cursors_keep_row_boundaries(messages):
    a, _ = messages
    layout = (2, 1, 1)
    short = make(a, group_layout=layout)
    assert short.snapshot() == make(a).snapshot()
    assert short.plan().global_input_tokens == 6
    old = make(a, target=20)
    first = old.plan()
    assert first.global_input_tokens == 20
    old.ack(first)
    saved = old.snapshot()
    assert "group_layout" not in saved
    fresh = make(a, target=20, group_layout=layout)
    assert fresh.key != old.key and fresh.plan().global_input_tokens == 14
    for explicit in (None, ()):
        resumed = make(a, target=20, group_layout=layout, saved_group_layout=explicit, snapshot=saved)
        assert resumed.snapshot() == saved
        assert resumed.plan() == old.plan()
    with pytest.raises(ValueError, match="group_layout"):
        make(a, target=20, group_layout=layout, saved_group_layout=layout, snapshot=saved)


@pytest.mark.parametrize("fault", ["count", "rows"])
def test_group_rejects_resealed_anchor_drift(messages, fault):
    a, _ = messages
    opts = dict(group_layout=(2, 1, 1), target=20)
    p = make(a, **opts)
    for _ in range(2):
        p.ack(p.plan())
    saved = json.loads(json.dumps(p.snapshot()))
    anchor = saved["anchor"]
    previous = anchor["previous"]
    if fault == "count":
        previous["trained"]["a"][0] = 11  # More than half a group below target.
    else:
        previous["cursor"]["last_row_id"] += 1
    anchor["binding"] = digest((previous, anchor["step_digest"]))
    saved.pop("checksum")
    saved["checksum"] = digest(saved)
    with pytest.raises(ValueError, match="count drift"):
        make(a, **opts, snapshot=saved)


def test_strict_and_short_window(messages):
    a, _ = messages
    p = make(a, mode="strict", lookahead=1)
    initial = p.snapshot()
    with pytest.raises(ProbeLimit):
        p.plan()
    assert initial == p.snapshot()
    p.ack(p.advance())
    saved = p.snapshot()
    with pytest.raises(ValueError, match="horizon shortfall"):
        p.advance()
    assert p.snapshot() == saved
    exact = make(a, budget_policy="exact")
    assert (
        exact.snapshot()
        == Planner([a], reader=Stream.probe, seq_len=8, target=10, steps=4, mode="infinite", shuffle=False).snapshot()
    )
    with pytest.raises(Crossing):
        exact.plan()


def test_zero_supervision(messages, monkeypatch):
    a, _ = messages
    original = Stream.probe
    monkeypatch.setattr(Stream, "probe", lambda *args: tuple(d._replace(labels=0) for d in original(*args)))
    p = make(a)
    saved = p.snapshot()
    with pytest.raises(ValueError, match="zero supervision"):
        p.plan()
    assert saved == p.snapshot() and p.pending is None


@pytest.mark.parametrize(
    "opts",
    [dict(target=7), dict(steps=None), dict(calibration=1), dict(mode="drop_last"), dict(budget_policy="unknown")],
)
def test_invalid(messages, opts):
    a, _ = messages
    with pytest.raises(ValueError):
        make(a, **opts)


@pytest.mark.parametrize(
    "opts", [dict(choose=1), dict(repeat=1), dict(data_type="text"), dict(pack_strategy=PackStrategy.NO_PACK)]
)
def test_invalid_stream(messages, opts):
    a, _ = messages
    with pytest.raises(ValueError):
        make(replace(a, config=a.config.model_copy(update=opts)))


def finite(a, quota, **kwargs):
    return make(replace(a, config=a.config.model_copy(update=quota)), **(dict(steps=None, mode="strict") | kwargs))


@pytest.mark.parametrize(
    "quota,target,expected",
    [
        (dict(repeat=2), 10, [6, 14, 8]),
        (dict(repeat=2), 8, [6, 14, 8]),
        (dict(choose=1), 32, [6]),
        (dict(choose=2), 8, [14]),
        (dict(repeat=3), 12, [14, 14, 14]),
        (dict(repeat=2.5), 17, [14, 20]),
    ],
)
def test_finite_cumulative(messages, quota, target, expected):
    a, calls = messages
    p = finite(a, quota, target=target, window=1)
    n = len(calls)
    assert n == len(set(calls))
    assert p.main_steps == len(expected)
    seen = []
    for i, size in enumerate(expected):
        before = p.snapshot()
        step = p.plan()
        assert p.snapshot() == before and p.plan() is step
        assert step.global_input_tokens == size
        seen.extend(s.occurrence for r in p.refs for s in r.spans)
        p.ack(step)
        if i == 0:
            saved = json.loads(json.dumps(p.snapshot()))
    assert p.plan() is None and p.tail is None and len(calls) == n
    assert seen == [d.occurrence for d in p.selection["a"]]
    assert p.trained == p.selected and p.trained["a"] == (sum(expected), len(seen), len(seen))
    assert p.terminal_audit["totals"]["dropped"] == (0, 0, 0)
    q = finite(a, quota, target=target, snapshot=saved)
    while (step := q.plan()) is not None:
        q.ack(step)
    assert p.snapshot() == q.snapshot()


@pytest.mark.parametrize(
    "repeat,target,expected",
    [
        (3, 14, [14, 14, 14]),  # Every update fits one group exactly.
        (6, 21, [14, 28, 14, 28]),  # Exact tie between full groups chooses the shorter prefix.
        (4.5, 20, [14, 28, 20]),  # The last update owns all three residual rows.
        (2.5, 11, [14, 14, 6]),  # Exactly enough for two groups and one terminal row.
    ],
)
def test_finite_groups_preserve_packed_rows_and_resume(messages, repeat, target, expected):
    a, calls = messages
    quota = dict(repeat=repeat)
    legacy = finite(a, quota, target=target)
    reference = []
    while (step := legacy.plan()) is not None:
        reference.extend(step.rows)
        legacy.ack(step)
    calls.clear()
    p = finite(a, quota, target=target, group_layout=(2, 1, 1), window=1)
    probes = len(calls)
    assert probes == len(set(calls))
    assert p.main_steps == legacy.main_steps == len(expected)
    assert p.finite_rows == len(reference)
    assert p.key != legacy.key
    rows = []
    snapshots = []
    for count in expected:
        before = p.snapshot()
        step = p.plan()
        assert p.plan() is step and p.snapshot() == before
        assert step.global_input_tokens == count
        rows.extend(step.rows)
        p.ack(step)
        saved = json.loads(json.dumps(p.snapshot()))
        assert saved["group_layout"] == [2, 1, 1]
        assert saved["finite_rows"] == len(reference)
        snapshots.append(saved)
    assert p.plan() is None and p.tail is None and len(calls) == probes
    assert rows == reference and p.trained == legacy.trained == p.selected
    assert p.terminal_audit == legacy.terminal_audit
    for saved in snapshots:
        resumed = finite(a, quota, target=target, group_layout=(3, 1, 1), snapshot=saved)
        assert resumed.group_layout == (2, 1, 1)
        for count in expected[saved["cursor"]["step"] :]:
            step = resumed.plan()
            assert step.global_input_tokens == count
            resumed.ack(step)
        assert resumed.plan() is None and resumed.snapshot() == p.snapshot()


def test_finite_groups_reserve_rows_for_later_updates(messages, monkeypatch):
    a, _ = messages

    def probe(self, req, seq_len):
        return tuple(Probe(o, None, None, digest(o), 5 if 3 * o.epoch + o.index < 4 else 9, 1, 0, (), 0) for o in req)

    monkeypatch.setattr(Stream, "probe", probe)
    # Four short rows then eight full rows. Initially four rows would be closer
    # to the average, but the remaining updates must each receive real rows.
    opts = dict(target=13, group_layout=(2, 1, 1))
    p = finite(a, dict(repeat=4), **opts)
    assert (p.finite_rows, p.main_steps) == (12, 6)
    for count in [8, 8, 16, 16, 16, 16]:
        step = p.plan()
        assert len(step.rows) == 2 and step.global_input_tokens == count
        p.ack(step)
        if step.step == 2:
            # Restoring this anchor must allow a deficit over half a group
            # at step two, where reserving rows constrained the prefix.
            p = finite(a, dict(repeat=4), snapshot=p.snapshot(), **opts)
    assert p.plan() is None and p.tail is None


def test_finite_groups_keep_mixed_quota_draws(messages, tmp_path):
    from titaninfra.data.grain_sources import IndexedSource

    a, _ = messages
    path = tmp_path / "other.jsonl"
    path.write_text('{"messages":[],"source":"b"}\n' * 3)
    config = a.config.model_copy(update={"stream_id": "b", "local": str(path), "repeat": 2})
    streams = [
        replace(a, config=a.config.model_copy(update={"repeat": 2.5})),
        Stream(config, IndexedSource.from_stream(config), None, "assets"),
    ]
    opts = dict(seq_len=8, target=20, shuffle=False, budget_policy="cumulative", reader=Stream.probe)
    old = Planner(streams, **opts)
    p = Planner(streams, group_layout=(2, 1, 1), **opts)
    assert old.main_steps == p.main_steps == 3
    expected = []
    while (step := old.plan()) is not None:
        expected.extend(step.rows)
        old.ack(step)
    rows = []
    for _ in range(2):
        step = p.plan()
        assert len(step.rows) % 2 == 0
        rows.extend(step.rows)
        p.ack(step)
    saved = p.snapshot()
    last = p.plan()
    assert p.snapshot() == saved
    resumed = Planner(streams, snapshot=saved, **opts)
    assert resumed.plan() == last and rows + list(last.rows) == expected
    resumed.ack(resumed.plan())
    assert resumed.trained == {"a": (34, 5, 5), "b": (28, 4, 4)}
    assert resumed.terminal_audit == old.terminal_audit


def test_finite_groups_legacy_and_insufficient_horizon(messages, caplog):
    a, _ = messages
    layout = (2, 1, 1)
    for quota, target in [(dict(choose=2), 32), (dict(repeat=2), 10)]:
        old = finite(a, quota, target=target)
        with caplog.at_level("INFO", logger="titaninfra.data.grain_plan"):
            new = finite(a, quota, target=target, group_layout=layout)
        assert old.snapshot() == new.snapshot()
        assert "group_layout" not in new.snapshot() and "finite_rows" not in new.snapshot()
    assert "keeps row boundaries for 4 rows, 3 updates and groups of 2" in caplog.text
    quota = dict(repeat=6)
    old = finite(a, quota, target=21)
    old.ack(old.plan())
    saved = old.snapshot()
    resumed = finite(a, quota, target=21, group_layout=layout, snapshot=saved)
    assert resumed.snapshot() == saved and resumed.plan() == old.plan()
    assert resumed.key != finite(a, quota, target=21, group_layout=layout).key


def test_finite_groups_reject_cursor_epoch(messages):
    a, _ = messages
    opts = dict(target=21, group_layout=(2, 1, 1))
    p = finite(a, dict(repeat=6), **opts)
    p.ack(p.plan())
    saved = p.snapshot()
    saved["cursor"]["epoch"] = saved["state"]["epoch"] = 1
    saved.pop("checksum")
    saved["checksum"] = digest(saved)
    with pytest.raises(ValueError, match="drift|epoch"):
        finite(a, dict(repeat=6), snapshot=saved, **opts)


@pytest.mark.parametrize("replacement", [None, True, 11, 12.0])
def test_finite_groups_reject_resealed_row_count(messages, replacement):
    a, _ = messages
    opts = dict(target=21, group_layout=(2, 1, 1))
    p = finite(a, dict(repeat=6), **opts)
    p.ack(p.plan())
    saved = p.snapshot()
    if replacement is None:
        del saved["finite_rows"]
    else:
        saved["finite_rows"] = replacement
    saved.pop("checksum")
    saved["checksum"] = digest(saved)
    with pytest.raises(ValueError, match="finite_rows"):
        finite(a, dict(repeat=6), snapshot=saved, **opts)


def test_finite_reject(messages):
    a, _ = messages
    for opts in (dict(mode="infinite"), dict(mode="drop_last"), dict(steps=2), dict(calibration=1), dict(target=7)):
        with pytest.raises(ValueError):
            finite(a, dict(repeat=2), **opts)
    with pytest.raises(Crossing):
        finite(a, dict(repeat=2), budget_policy="exact")
    with pytest.raises(ValueError):
        finite(a, dict(choose=3))
    p = finite(a, dict(repeat=2))
    p.ack(p.plan())
    p.ack(p.plan())
    snap = json.loads(json.dumps(p.snapshot()))
    anchor = snap["anchor"]
    anchor["previous"]["trained"]["a"][0] += 1
    anchor["binding"] = digest((anchor["previous"], anchor["step_digest"]))
    snap.pop("checksum")
    snap["checksum"] = digest(snap)
    with pytest.raises(ValueError, match="drift"):
        finite(a, dict(repeat=2), snapshot=snap)


def test_finite_cursor_and_policy(messages):
    a, _ = messages
    quota = dict(repeat=2)
    p = finite(a, quota, target=14)
    p.ack(p.plan())
    snap = p.snapshot()
    with pytest.raises(ValueError, match="snapshot drift"):
        finite(a, quota, target=14, budget_policy="exact", snapshot=snap)
    snap["cursor"]["offset"] += 1
    snap.pop("checksum")
    snap["checksum"] = digest(snap)
    with pytest.raises(ValueError, match="drift"):
        finite(a, quota, target=14, snapshot=snap)
    b = replace(a, config=a.config.model_copy(update={"choose": 1, "stream_id": "b"}))
    with pytest.raises(ValueError):
        make(replace(a, config=a.config.model_copy(update=quota)), steps=None, mode="strict", target=1)
    with pytest.raises(ValueError):
        Planner(
            [replace(a, config=a.config.model_copy(update=quota)), b], seq_len=8, target=14, budget_policy="cumulative"
        )
