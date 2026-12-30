"""Read committed exposure without extra draws, probes or checkpoint fields."""

import json
from collections import Counter
from contextlib import closing
from dataclasses import replace

import pytest

from tests.test_grain_plan import plan, stream
from tests.test_grain_prefetch_contract import _loader, _source
from titaninfra.data.grain_exposure import grain_exposure
from titaninfra.data.grain_packing import digest
from titaninfra.data.grain_prefetch import GrainStepPipeline
from titaninfra.data.grain_sources import IndexedSource


def test_trial_reports_usable_capacity_without_consuming_or_reading(tmp_path, monkeypatch):
    a = stream(tmp_path, ["abc", "", "def"], repeat=1.25, pack_strategy="no_pack")
    p = plan([a], 3, 2, calibration=1)
    before = p.snapshot()
    with monkeypatch.context() as m:

        def forbidden(*args, **kwargs):
            pytest.fail("exposure must not advance or open a source")

        m.setattr(p, "plan", forbidden)
        m.setattr(p, "advance", forbidden)
        m.setattr(IndexedSource, "take", forbidden)
        (item,) = grain_exposure(p)
        assert p.snapshot() == before
    assert (item.unit, item.policy, item.committed, item.capacity) == ("occurrences", "quota", 0, 2)
    assert (item.quota, item.notes, item.planned, item.first_exhaustion, item.dropped) == (1.25, ("repeat",), 3, 2, 0)
    for n in range(3):
        step = p.advance()
        assert grain_exposure(p) == [replace(item, committed=n, input_tokens=2 * n, loss_tokens=2 * n)]
        p.ack(step)
    assert grain_exposure(p) == [replace(item, committed=3, input_tokens=6, loss_tokens=6)]


def test_dropped_split_suffix_does_not_count_as_a_completed_occurrence(tmp_path):
    a = stream(tmp_path, ["abcdefghij"], choose=1, pack_strategy="hard_truncate")
    p = plan([a], 3, 3, mode="drop_last")
    (item,) = grain_exposure(p)
    assert (item.notes, item.planned, item.dropped, item.first_exhaustion) == (("choose",), 1, 1, None)
    while step := p.advance():
        p.ack(step)
    assert p.occurrences["a"]["partial_tokens"] == 8
    assert grain_exposure(p) == [replace(item, committed=0, input_tokens=6, loss_tokens=6)]


def test_partial_and_excluded_records_have_distinct_units(tmp_path):
    a = stream(tmp_path, ["", "abcdefgh"], proportion=1.0, pack_strategy="hard_truncate")
    p = plan([a], 3, 3, steps=2, mix_unit="input_tokens")
    (start,) = grain_exposure(p)
    assert start.unit == "input_tokens" and start.capacity is None and start.planned == 6
    p.ack(p.advance())
    assert grain_exposure(p) == [replace(start, committed=3, input_tokens=3, loss_tokens=3, source_passes=0.5)]
    p.ack(p.advance())
    assert grain_exposure(p) == [
        replace(start, committed=6, input_tokens=6, loss_tokens=6, source_passes=1, capacity=6)
    ]


def test_consumer_rows_lag_and_legacy_unknown(tmp_path):
    inputs = [stream(tmp_path, ["abc"] * 20, sid, proportion=0.5, pack_strategy="full_sample") for sid in ("z", "a")]
    p = plan(inputs, 2, 4, steps=5, mix_unit="row")
    counts = Counter()
    saved = []
    for _ in range(3):
        step = p.advance()
        before = grain_exposure(p)
        with pytest.raises(ValueError):
            p.ack(replace(step))
        assert grain_exposure(p) == before
        p.ack(step)
        counts.update(row.stream_id for row in step.rows)
        data = dict(planner=p.snapshot(), occurrences=p.occurrences)
        saved.append((json.dumps(dict(data, checksum=digest(data))).encode(), counts.copy()))
    for snapshot, expected in saved:
        report = grain_exposure(p, snapshot=snapshot)
        assert {s.sid: s.committed for s in report} == {sid: expected[sid] for sid in p.streams}
        assert all(s.share == 0.5 and s.planned is None for s in report)
    restored = plan(inputs, 2, 4, steps=5, snapshot=json.loads(snapshot)["planner"])
    restored.advance(restoring=True)
    for item in grain_exposure(restored):
        assert item.committed == (None if counts[item.sid] else 0)
    assert restored.advance() == p.advance()
    other = plan(inputs, 2, 4, steps=5, mix_unit="input_tokens")
    with pytest.raises(ValueError, match="does not match"):
        grain_exposure(other, snapshot=snapshot)


def test_prefetch_cancel_reacquire_and_restore_are_not_exposure(tmp_path):
    cfg, waves = _source(tmp_path, "qwen3")
    cfg = replace(cfg, streams=[cfg.streams[0].model_copy(update={"proportion": 1.0})], mix_unit="input_tokens")
    with (
        _loader(cfg, waves) as loader,
        closing(GrainStepPipeline(loader, prefetch=True, max_batch_bytes=1 << 20, alignment=1)) as pipe,
    ):

        def current():
            (item,) = grain_exposure(loader.planner, snapshot=pipe.state_dict()["data_plan"])
            assert item.unit == "input_tokens" and item.planned == loader.planner.target * 2
            assert item.committed == item.input_tokens
            return item.committed, item.loss_tokens

        initial = pipe.state_dict()
        cancelled = pipe.acquire()
        pipe._future.result()
        assert current() == (0, 0)
        pipe.load_state_dict(initial)
        assert current() == (0, 0)
        first = pipe.acquire()
        assert first.update == cancelled.update
        pipe.commit(first)
        saved = pipe.state_dict()
        total = first.update.global_input_tokens, first.update.global_loss_tokens
        assert current() == total
        second = pipe.acquire()
        assert current() == total
        pipe.commit(second)
        assert current() == (total[0] + second.update.global_input_tokens, total[1] + second.update.global_loss_tokens)
        pipe.load_state_dict(saved)
        assert current() == total
