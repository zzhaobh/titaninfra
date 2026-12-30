"""Grain FULL history for fixed-step records, packed groups and finite quotas."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest
import torch.distributed.checkpoint as dcp

from tests.test_grain_cumulative_cpt import _record
from tests.test_grain_fixed_records import _fixed_text
from tests.test_grain_loader_cumulative import consume
from tests.test_grain_record_loader import _reader, _text
from tests.test_preflight_recovery import _seal
from titaninfra.checkpointing.grain import _history, logical
from titaninfra.config.data import PackStrategy
from titaninfra.data.elastic_plan import place_rows
from titaninfra.data.grain_packing import digest


def _config(tmp_path, messages, shuffle):
    # Eight messages or three plain text records survive filtering. A
    # four-row step can cross multiple epoch boundaries in the text case.
    cfg = _text(tmp_path)[0] if messages else _fixed_text(tmp_path)
    return replace(cfg, mode="infinite", steps=4, global_batch_size=4, shuffle=shuffle, window=2)


def _verify(data, events, *, schedule=None, boundary=None, auto=False):
    boundaries = boundary if isinstance(boundary, dict) else ({} if boundary is None else {"saved": boundary})
    info = dict(
        run="cpt",
        step=len(events),
        end=data["steps"],
        auto=auto,
        calibration=0,
        dp=len(events[-1]["rank_inputs"]),
        boundaries=boundaries,
        ancestors=list(boundaries),
        schedule=schedule or {},
    )
    _history(data, info, [json.dumps(e) for e in events], 0, auto, 0)


def _commit(reader, history):
    update = consume(reader)
    refs = reader.planner.refs
    reader.commit(update.step)
    _record(history, reader, update, refs)
    return update


def _place_attempt(event, plan, *, start, dp):
    """Move only the uncommitted rows to a new mesh with one row per rank."""
    grid = place_rows(plan, dp=dp)
    rows = [[plan.rows[i] for (i,) in rank if i is not None] for rank in grid]
    width = (event["physical_slots"] - event["dummy_slots"]) // len(plan.rows)
    slots = dp * len(grid[0]) * width
    event.update(
        start=start, attempt=start + 1, parent=f"step-{start}", gas=len(grid[0]),
        rank_inputs=[sum(row.input_tokens for row in rank) for rank in rows],
        rank_losses=[sum(row.loss_tokens for row in rank) for rank in rows],
        physical_slots=slots, dummy_slots=slots - len(plan.rows) * width,
        padding_slots=slots - plan.global_input_tokens,
    )
    event["rank_input_skew"] = max(event["rank_inputs"]) - min(event["rank_inputs"])
    assert logical(event) == event["logical"]


def _finite_messages(tmp_path, *, repeat):
    cfg, documents = _text(tmp_path)
    # Two complete messages per packed row, including a repeat boundary
    # inside row two. The nine rows have identical post-shift lengths.
    sample = json.loads((tmp_path / "messages.jsonl").read_text().splitlines()[0])
    path = tmp_path / "finite.jsonl"
    path.write_text("".join(json.dumps({**sample, "id": str(i)}) + "\n" for i in range(3 if repeat else 18)))
    quota = {"repeat": 6.0} if repeat else {"choose": 18}
    stream = cfg.streams[0].model_copy(update={"local": str(path), "pack_strategy": PackStrategy.FULL_SAMPLE, **quota})
    return replace(cfg, streams=[stream], global_batch_size=3), 2 * len(documents[0])


@pytest.mark.parametrize("repeat", [False, True], ids=["choose", "repeat"])
def test_finite_group_history_keeps_the_horizon_and_partial_last_group(tmp_path, repeat):
    cfg, size = _finite_messages(tmp_path, repeat=repeat)
    journal = tmp_path / "grouped"
    plans = []
    # Three rows is a tie between two and four. The next step catches up,
    # leaving three real rows and one dummy for the last update only.
    with _reader(cfg, local=2, size=size) as reader:
        assert reader.main_steps == 3
        for step, count in enumerate((2, 4, 3)):
            saved = reader.state_dict()
            reader.prepare_step()
            plans.append(reader.pending)
            update = _commit(reader, journal)
            assert update.global_input_tokens == count * (size - 1)
            assert update.global_trajectories == 2 * count
            assert update.dummy_slots == (size if step == 2 else 0)
            data = json.loads(reader.state_dict()["data_plan"])
            assert data["planner"]["group_layout"] == [1, 2, 1]
            assert data["planner"]["finite_rows"] == 9
            assert data["finite_budget"] == [9 * (size - 1), size - 1]
            events = [json.loads(line) for line in journal.read_text().splitlines()]
            _verify(data, events, auto=True)
            if step == 2:
                with _reader(replace(cfg, window=1), local=1, size=size) as resumed:
                    resumed.load_state_dict(saved)
                    tail = consume(resumed)
                    assert tail.row_hashes == update.row_hashes and tail.plan_digest == update.plan_digest
                    assert tail.gas == 3 and tail.dummy_slots == 0
                    resumed.commit(step)
                    assert resumed.state_dict() == reader.state_dict()
    if repeat:
        assert [part[0] for part in events[0]["coordinates"]["rows"][1][1]] == [0, 1]
    # Replay a physical DP resize over the same journal, including a dummy rank.
    for event, plan in zip(events[1:], plans[1:], strict=True):
        _place_attempt(event, plan, start=1, dp=4)
    _verify(data, events, boundary={"step-1": 1}, auto=True)
    for field, value in (("gas", 2), ("dummy_slots", 0), ("rank_inputs", [size - 2, size - 1, size - 1, 1])):
        bad = deepcopy(events)
        bad[-1][field] = value
        with pytest.raises(ValueError):
            _verify(data, bad, boundary={"step-1": 1}, auto=True)


def test_finite_history_rejects_resealed_group_or_row_reinterpretation(tmp_path):
    cfg, size = _finite_messages(tmp_path, repeat=False)
    for legacy in (True, False):
        journal = tmp_path / f"history-{legacy}"
        with _reader(replace(cfg, saved_group_layout=() if legacy else None), local=2, size=size) as reader:
            assert reader.main_steps == 3
            counts = [len(_commit(reader, journal).row_hashes) for _ in range(3)]
            assert counts == ([3, 3, 3] if legacy else [2, 4, 3])
            data = json.loads(reader.state_dict()["data_plan"])
        events = [json.loads(line) for line in journal.read_text().splitlines()]
        _verify(data, events, auto=True)
        if legacy:
            assert {"group_layout", "finite_rows"}.isdisjoint(data["planner"])
            data["planner"].update(group_layout=[1, 2, 1], finite_rows=9)
        else:
            with pytest.raises(ValueError):
                _verify(_seal(deepcopy(data) | {"weighted": False}), events, auto=True)
            for field, value in (("finite_rows", 10), ("finite_rows", True), ("group_layout", [2, 1, 1])):
                changed = deepcopy(data)
                changed["planner"][field] = value
                with pytest.raises(ValueError):
                    _verify(_seal(changed), events, auto=True)
            del data["planner"]["finite_rows"]
            with pytest.raises(ValueError):
                _verify(_seal(data), events, auto=True)
            del data["planner"]["group_layout"]
        with pytest.raises(ValueError):
            _verify(_seal(data), events, auto=True)


def test_finite_group_history_rejects_a_closer_neighbor_at_unchanged_step_totals(tmp_path):
    cfg, size = _finite_messages(tmp_path, repeat=False)
    journal = tmp_path / "prefix"
    with _reader(cfg, local=2, size=size) as reader:
        _commit(reader, journal)
        _commit(reader, journal)
        data = json.loads(reader.state_dict()["data_plan"])
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    _verify(data, events, auto=True)
    # Transfer one token per row from the first group of draw two to the
    # second. This breaks the tie in favor of four rows on draw one. The
    # committed totals, rank counts and physical slots have not changed.
    data["finite_budget"][1] = size
    for (_, parts), delta in zip(events[1]["coordinates"]["rows"], (-1, -1, 1, 1), strict=True):
        parts[-1][4] += delta
    with pytest.raises(ValueError):
        _verify(_seal(data), events, auto=True)


def test_packed_group_history_restores_before_repartitioning(tmp_path):
    cfg = _config(tmp_path, True, False)
    stream = cfg.streams[0].model_copy(update={"pack_strategy": PackStrategy.FULL_SAMPLE})
    cfg = replace(cfg, streams=[stream], global_batch_size=2)
    journal, checkpoint = tmp_path / "history", tmp_path / "dcp"
    plans = []
    with _reader(cfg, local=2) as reader:
        for step in range(cfg.steps):
            committed = reader.state_dict()
            reader.prepare_step()
            plans.append(reader.pending)
            assert reader.state_dict() == committed
            if step == 2:
                dcp.save({"dataloader": reader}, checkpoint_id=checkpoint, no_dist=True)
            expected = _commit(reader, journal)
            assert not expected.dummy_slots and len(expected.row_hashes) % 2 == 0
            if step == 2:
                with _reader(replace(cfg, window=1), local=1) as restored:
                    dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
                    assert restored.state_dict() == committed
                    update = consume(restored)
                    assert update.row_hashes == expected.row_hashes and update.plan_digest == expected.plan_digest
                    assert update.gas == 2 * expected.gas
                    restored.commit(step)
                    assert restored.state_dict() == reader.state_dict()
        data = json.loads(reader.state_dict()["data_plan"])
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    assert data["planner"]["group_layout"] == [1, 2, 1]
    assert data["planner"]["cursor"]["epoch"] > 0
    _verify(data, events)
    # These are simulated physical grids over the real journal, not distributed runs.
    for step in range(1, len(events)):
        start, dp = (1, 3) if step < 3 else (3, 1)
        _place_attempt(events[step], plans[step], start=start, dp=dp)
    boundaries = {"step-1": 1, "step-3": 3}
    _verify(data, events, boundary=boundaries)
    for edits in ({"gas": 0}, {"gas": 3}, {"coordinates": None}):
        changed = deepcopy(events)
        changed[0].update(edits)
        with pytest.raises(ValueError):
            _verify(data, changed, boundary=boundaries)
    for layout in ([2, 1, 1], [1, 3, 1], [1, 2, 0]):
        changed = deepcopy(data)
        changed["planner"]["group_layout"] = layout
        with pytest.raises(ValueError):
            _verify(_seal(changed), events, boundary=boundaries)
    changed = deepcopy(data)
    anchor = changed["planner"]["anchor"]
    anchor["previous"]["trained"]["chat"][0] += 1
    anchor["binding"] = digest((anchor["previous"], anchor["step_digest"]))
    with pytest.raises(ValueError):
        _verify(_seal(changed), events, boundary=boundaries)


@pytest.mark.parametrize("messages", [False, True], ids=["text", "sft"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_repeating_record_history_crosses_epochs_and_restores(tmp_path, messages, shuffle):
    cfg = _config(tmp_path, messages, shuffle)
    path = tmp_path / "steps.jsonl"
    checkpoint = tmp_path / "dcp"
    with _reader(cfg) as reader:
        for step in range(cfg.steps):
            update = _commit(reader, path)
            saved = reader.state_dict()
            data = json.loads(saved["data_plan"])
            assert data["mode"] == "infinite" and data["steps"] == cfg.steps
            assert data["record_batch_size"] == 4 and data["weighted"] is messages
            assert "finite_budget" not in data and data["terminal"] is None
            assert update.gas == 1 and update.global_trajectories == (4 if messages else 0)
            assert update.global_input_tokens < reader.target - reader.size // 2
            assert (update.global_input_tokens == update.global_loss_tokens) is (not messages)
            epoch, offset = divmod(4 * (step + 1) - 1, 8 if messages else 3)
            assert data["planner"]["cursor"] == dict(
                step=step + 1, epoch=epoch, offset=offset + 1, last_row_id=4 * step + 3
            )
            events = [json.loads(line) for line in path.read_text().splitlines()]
            _verify(data, events)
            if step == 1:
                dcp.save({"dataloader": reader}, checkpoint_id=checkpoint, no_dist=True)
                before_restart = saved
            if step == 2:
                with _reader(replace(cfg, window=1)) as restored:
                    dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
                    assert restored.state_dict() == before_restart
                    assert consume(restored) == update
                    restored.commit(step)
                    assert restored.state_dict() == saved
        assert reader.prepare_step() is None

    # The same rows move to DP2 on a new attempt. Only physical accounting changes.
    for event in events[2:]:
        event.update(start=2, attempt=2, parent="saved")
        lengths = [parts[0][4] - 1 for _, parts in event["coordinates"]["rows"]]
        for field, counts in (("rank_inputs", lengths), ("rank_losses", event["record_losses"])):
            event[field] = [sum(counts[:2]), sum(counts[2:])]
        assert logical(event) == event["logical"]
    _verify(data, events, boundary=2)
    for field in ("rank_inputs", "rank_losses"):
        bad = deepcopy(events)
        bad[-1][field][0] -= 1
        bad[-1][field][1] += 1
        with pytest.raises(ValueError):
            _verify(data, bad, boundary=2)
    with pytest.raises(ValueError):
        _verify(data, events, boundary=1)


@pytest.mark.parametrize("messages", [False, True], ids=["text", "sft"])
def test_repeating_record_history_rejects_resealed_drift(tmp_path, messages):
    cfg = _config(tmp_path, messages, True)
    path = tmp_path / "steps.jsonl"
    with _reader(cfg) as reader:
        for _ in range(3):
            _commit(reader, path)
        data = json.loads(reader.state_dict()["data_plan"])
    events = [json.loads(line) for line in path.read_text().splitlines()]
    _verify(data, events)
    for edits in (
        {"record_batch_size": True},
        {"record_batch_size": 2},
        {"weighted": not messages},
        {"finite_budget": [128, 64]},
        {"mode": "strict"},
        {"terminal": {}},
        {"visual": [{"image_id": 42}, 1, False]},
    ):
        with pytest.raises(ValueError):
            _verify(_seal(deepcopy(data) | edits), events)
    for schedule in (
        {"model_parallel": {"pp": 2}},
        {"inkling2_mtp": "1" * 64},
        {"recipe": [{"builtin_mtp_scale": 0.1}]},
    ):
        with pytest.raises(ValueError):
            _verify(data, events, schedule=schedule)
    for fault in ("gas", "loss", "split", "epoch", "duplicate", "excluded", "pending"):
        bad = deepcopy(events)
        event = bad[0]
        parts = [p[0] for _, p in event["coordinates"]["rows"]]
        if fault == "gas":
            event["gas"] = 2
        elif fault == "loss":
            event["record_losses"][0] = 0
        elif fault == "split":
            parts[1][3] = 1
        elif fault == "epoch":
            parts[0][0] = 2
        elif fault == "duplicate":
            parts[1][2] = parts[0][2]
        elif fault == "excluded":
            # Index 1 was never eligible, even if it falls in source bounds.
            event = bad[2]
            event["coordinates"]["rows"][0][1][0][2] = 1
        else:
            sid = cfg.streams[0].stream_id
            occurrence = event["occurrences"][sid]
            occurrence["admitted"] += 1
            occurrence["pending"] = event["pending"][sid] = 1
        event["logical"] = logical(event)
        with pytest.raises(ValueError):
            _verify(data, bad)

    changed = deepcopy(data)
    anchor = changed["planner"]["anchor"]
    anchor["previous"]["cursor"]["offset"] += 1
    anchor["binding"] = digest((anchor["previous"], anchor["step_digest"]))
    with pytest.raises(ValueError):
        _verify(_seal(changed), events)
