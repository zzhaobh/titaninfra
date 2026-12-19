import json
from dataclasses import replace

import pytest

from titaninfra.config.data import PackStrategy, StreamConfig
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
