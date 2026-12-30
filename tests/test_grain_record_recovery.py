"""Cross-check ordered finite messages in Grain DCP, the committed ledger and offline preflight."""

import json
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.distributed.checkpoint as dcp

from tests.test_grain_loader_cumulative import consume
from tests.test_grain_record_loader import _SIZE, _reader, _text
from tests.test_preflight_recovery import _plan, _seal
from titaninfra.checkpointing.grain import _history, logical
from titaninfra.config import StreamConfig
from titaninfra.engine.grain import record
from titaninfra.planning.inputs import finite_steps


def _ordered(tmp_path, **quota):
    cfg, _ = _text(tmp_path, **quota)
    # Retain the exclusion at index 1. Place the four longest records last,
    # so the first update is far outside a half-row token drift tolerance.
    path = Path(cfg.streams[0].local)
    messages = [json.loads(line) for line in path.read_text().splitlines()]
    for i, row in enumerate(messages[5:]):
        row["messages"][0]["content"] = " yes" * (72 + i)
    path.write_text("".join(json.dumps(row) + "\n" for row in messages))
    return cfg


def _recover(data, next_step=None, *, dp=2, local=2, shuffle=False, global_batch_size=4, **kwargs):
    return _plan(
        data,
        next_step=asdict(next_step) if next_step is not None else None,
        dp=dp,
        seq_len=_SIZE,
        grain_budget_policy="cumulative",
        local_batch_size=local,
        global_batch_size=global_batch_size,
        shuffle=shuffle,
        **kwargs,
    )


def _commit(loader, log):
    update = consume(loader)
    plan = loader.pending
    refs = loader.planner.refs
    loader.commit(update.step)
    trainer = SimpleNamespace(
        transaction=SimpleNamespace(run="records", selection=SimpleNamespace(info=None), seen={}),
        output=SimpleNamespace(identity=SimpleNamespace(attempt=1)),
        dataloader=loader,
        events=log,
    )
    record(trainer, update, float(update.global_loss_tokens), {"lr": 1e-4}, refs)
    return plan, update


def _verify(data, events, *, dp=1, balanced=False):
    info = dict(
        run="records",
        step=len(events),
        end=data["steps"],
        auto=True,
        calibration=0,
        dp=dp,
        boundaries={},
        ancestors=[],
        schedule={},
    )
    if balanced:
        info["record_layout"] = "pairs-v1"
    _history(data, info, [json.dumps(e) for e in events], 0, True, 0)


@pytest.mark.parametrize("ahead", [False, True])
def test_bound_record_placement_survives_peek_and_prefetch(tmp_path, ahead):
    from contextlib import nullcontext

    from tests.test_grain_async_prefetch import _pipeline
    from titaninfra.checkpointing.grain import peek, update_digest
    from titaninfra.engine.grain import _commit_update
    from titaninfra.planning.inputs import place_grain_rows

    cfg = _ordered(tmp_path, repeat=2)
    log = tmp_path / "events.jsonl"
    with _reader(cfg, local=2) as loader, log.open("x") as events:
        loader.bind_record_isolation("flex")
        with _pipeline(loader) if ahead else nullcontext(loader) as dl:
            trainer = SimpleNamespace(
                config=SimpleNamespace(training=SimpleNamespace(steps=dl.main_steps)),
                transaction=SimpleNamespace(run="records", selection=SimpleNamespace(info=None), seen={}),
                output=SimpleNamespace(identity=SimpleNamespace(attempt=1)),
                dataloader=dl, events=events,
            )
            for index in range(2):
                saved = dl.state_dict()
                identity = peek(trainer)
                grid = place_grain_rows(
                    dl.pending, dp=1, local_batch_size=2, record_batch_size=4, balance_records=True,
                )
                assert dl.state_dict() == saved and dl.record_placement == grid
                costs = [[row.segment_squares, row.visual_patches] for row in dl.pending.rows]
                update = consume(dl)
                assert update_digest(update) == identity
                _commit_update(trainer, dl, update, {"lr": 1e-4})
                journal = [json.loads(raw) for raw in log.read_text().splitlines()]
                assert len(journal) == index + 1
                assert journal[-1]["record_placement"] == json.loads(json.dumps(grid))
                assert journal[-1]["record_costs"] == costs
                _verify(json.loads(dl.state_dict()["data_plan"]), journal, balanced=True)


def test_record_isolation_cannot_change_after_checkpoint_peek(tmp_path):
    with _reader(_ordered(tmp_path, repeat=2), local=2) as loader:
        original = loader.prepare_step()
        grid = loader.record_placement
        with pytest.raises(ValueError, match="before.*prepare"):
            loader.prepare_step(record_isolation="flex")
        assert loader.prepare_step() == original and loader.record_placement == grid
        loader.commit(consume(loader).step)
        with pytest.raises(ValueError, match="before.*prepare"):
            loader.bind_record_isolation("flex")
        assert not loader.balanced_records
        assert loader.prepare_step().step == 1 and loader.record_placement == grid


def test_saved_pairing_applies_to_next_plan_on_current_mesh(tmp_path):
    from tests.conftest import make_test_model_config, make_test_train_config
    from titaninfra.engine.grain import _bind_saved_record_pairs
    from titaninfra.models import load_model_spec
    from titaninfra.planning.inputs import place_grain_rows
    from titaninfra.planning.recovery import plan_recovery

    cfg = _ordered(tmp_path, repeat=2)
    with _reader(cfg, local=2) as loader:
        loader.bind_record_isolation("flex")
        loader.commit(consume(loader).step)
        data = loader.state_dict()
        loader.prepare_step()
        plan = loader.pending
        info = {"dp": 1, "record_layout": "pairs-v1"}
        model = make_test_model_config(name="qwen3/debugmodel", attn_mask_type="block_causal")
        train = make_test_train_config(
            seq_len=_SIZE, local_batch_size=2, global_batch_size=4, grain_budget_policy="cumulative", shuffle=False,
        )
        snapshot = {"data": data, "info": info}
        for dp in (1, 2):
            current = plan_recovery(model, train, checkpoint=snapshot, next_step=asdict(plan), dp=dp)
            legacy = _recover({"data": data, "info": {"dp": 1}}, plan, dp=dp)
            assert current.row_indices == place_grain_rows(
                plan, dp=dp, local_batch_size=2, record_batch_size=4, balance_records=True,
            )
            assert current.row_indices != legacy.row_indices
            assert current.cursor == legacy.cursor
            if dp == 1:
                with _reader(cfg, local=2) as cold:
                    spec = load_model_spec(model.family, model.flavor)
                    _bind_saved_record_pairs(cold, info, model, train, spec)
                    cold.load_state_dict(data)
                    assert cold.prepare_step() == loader.info
                    assert cold.record_placement == current.row_indices
        with pytest.raises(ValueError, match="causal visibility"):
            _recover(snapshot, plan, dp=1)
        for invalid in (None, True, "pairs-v2"):
            with pytest.raises(ValueError, match="record_layout"):
                _recover({"data": data, "info": dict(info, record_layout=invalid)}, plan)
        with pytest.raises(ValueError, match="record_layout"):
            _recover({"data": data, "info": info}, plan, dp=1, local=4)


@pytest.mark.parametrize("quota", [{"choose": 8}, {"repeat": 1.5}])
def test_record_dcp_and_offline_replay_preserve_next_update(tmp_path, quota):
    cfg = _ordered(tmp_path, **quota)
    path = tmp_path / "dcp"
    history = tmp_path / "steps.jsonl"
    with _reader(cfg) as loader, history.open("w") as log:
        assert _recover(loader.state_dict()).cursor == (0, 0, 0, -1)
        _commit(loader, log)
        first = loader.state_dict()
        data = json.loads(first["data_plan"])
        total, longest = data["finite_budget"]
        horizon = data["steps"]
        assert horizon == (2 if "choose" in quota else 3)
        consumed = data["planner"]["trained"]["chat"][0]
        assert 2 * (consumed * horizon - total) < -longest * horizon
        assert finite_steps(total, longest, 4 * _SIZE) != horizon
        dcp.save({"dataloader": loader}, checkpoint_id=path, no_dist=True)
        following, update = _commit(loader, log)
        after = loader.state_dict()
        if horizon == 3:
            _commit(loader, log)
        terminal = json.loads(loader.state_dict()["data_plan"])

    events = [json.loads(line) for line in history.read_text().splitlines()]
    _verify(data, events[:1])
    _verify(terminal, events)
    assert _recover(terminal).step == horizon
    drift = deepcopy(terminal)
    drift["terminal"]["totals"]["dropped"][2] = 1
    with pytest.raises(ValueError, match="terminal"):
        _recover(_seal(drift))
    with pytest.raises(ValueError, match="horizon"):
        _recover(terminal, following)
    for dp, local, expected in (
        (1, 4, (((0, 1, 2, 3),),)),
        (2, 2, (((0, 1),), ((2, 3),))),
        (2, 1, (((0,), (2,)), ((1,), (3,)))),
        (4, 1, (((0,),), ((1,),), ((2,),), ((3,),))),
    ):
        plan = _recover(first, following, dp=dp, local=local)
        assert plan.cursor == (1, 0, 4, 3)
        assert plan.row_indices == expected
        assert plan.next_step_digest == update.plan_digest
    for local in (4, 2):
        with _reader(cfg, local=local) as restored:
            dcp.load({"dataloader": restored}, checkpoint_id=path, no_dist=True)
            assert restored.state_dict() == first
            assert consume(restored) == replace(update, gas=4 // local)
            assert restored.state_dict() == first
            restored.commit(update.step)
            assert restored.state_dict() == after


def test_repeat_four_offline_dp8_recovery_rechecks_both_record_waves(tmp_path):
    """Use real ordered CPU records and project the same committed ledger onto eight ranks."""
    cfg = replace(_ordered(tmp_path, repeat=4), global_batch_size=32, window=32)
    path = Path(cfg.streams[0].local)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    del rows[1]  # The oversized row is exercised separately in the filtered-prefix test.
    path.write_text("".join(json.dumps(rows[i % len(rows)] | {"id": f"row-{i}"}) + "\n" for i in range(1392)))
    history = tmp_path / "steps.jsonl"
    with _reader(cfg, local=16) as loader, history.open("w") as log:
        assert loader.main_steps == 174
        first, committed = _commit(loader, log)
        data = json.loads(loader.state_dict()["data_plan"])
        following, update = _commit(loader, log)
    assert committed.gas == update.gas == 2
    assert data["occurrences"]["chat"]["admitted"] == 1392 * 4
    assert data["steps"] == 174 and data["record_batch_size"] == 32
    plan = _recover(data, following, dp=8, local=2, global_batch_size=32)
    expected = tuple(((i, i + 1), (16 + i, 17 + i)) for i in range(0, 16, 2))
    assert plan.cursor == (1, 0, 32, 31)
    assert plan.row_indices == expected and plan.next_step_digest == update.plan_digest

    event = json.loads(history.read_text().splitlines()[0])
    event["rank_inputs"] = [sum(first.rows[i].input_tokens for wave in rank for i in wave) for rank in expected]
    event["rank_losses"] = [sum(first.rows[i].loss_tokens for wave in rank for i in wave) for rank in expected]
    event["rank_input_skew"] = max(event["rank_inputs"]) - min(event["rank_inputs"])
    _verify(data, [event], dp=8)
    # Both alternatives preserve overall work. Neither matches these rank denominators.
    with pytest.raises(ValueError):
        _verify(data, [event | {"gas": 1}], dp=8)
    shifted = event["rank_losses"].copy()
    shifted[0] -= 1
    shifted[1] += 1
    with pytest.raises(ValueError):
        _verify(data, [event | {"rank_losses": shifted}], dp=8)


def test_record_dcp_replays_a_repeat_boundary_between_complete_waves(tmp_path):
    # A source pass can end between two waves of the same update (1392 % 32 == 16).
    cfg = replace(_ordered(tmp_path, repeat=4), global_batch_size=16)
    path = tmp_path / "dcp"
    history = tmp_path / "steps.jsonl"
    with _reader(cfg, local=8) as loader, history.open("w") as log:
        _commit(loader, log)
        dcp.save({"dataloader": loader}, checkpoint_id=path, no_dist=True)
        before = loader.state_dict()
        following, update = _commit(loader, log)
        terminal = loader.state_dict()
    events = [json.loads(line) for line in history.read_text().splitlines()]
    _verify(json.loads(terminal["data_plan"]), events)
    assert update.gas == 2 and update.dummy_slots == 0
    assert [parts[0][0] for _, parts in events[1]["coordinates"]["rows"]] == [2] * 8 + [3] * 8
    plan = _recover(before, following, dp=1, local=8, global_batch_size=16)
    assert plan.cursor == (1, 0, 16, 15)
    assert plan.row_indices == ((tuple(range(8)), tuple(range(8, 16))),)
    with _reader(cfg, local=8) as restored:
        dcp.load({"dataloader": restored}, checkpoint_id=path, no_dist=True)
        assert restored.state_dict() == before
        assert consume(restored) == update
        restored.commit(update.step)
        assert restored.state_dict() == terminal
    # On DP1, even a resealed change to GAS preserves every token total. It still needs a restart boundary.
    with pytest.raises(ValueError):
        _verify(json.loads(terminal["data_plan"]), [events[0], events[1] | {"gas": 1}])


def test_record_history_rechecks_rank_assignment_and_whole_rows(tmp_path):
    cfg = _ordered(tmp_path, choose=8)
    history = tmp_path / "steps.jsonl"
    with _reader(cfg) as loader, history.open("w") as log:
        plan, _ = _commit(loader, log)
        data = json.loads(loader.state_dict()["data_plan"])
    # Repartition the same ordered step as a two-rank historical ledger.
    event = json.loads(history.read_text())
    pairs = (plan.rows[:2], plan.rows[2:])
    event["rank_inputs"] = [sum(r.input_tokens for r in pair) for pair in pairs]
    event["rank_losses"] = [sum(r.loss_tokens for r in pair) for pair in pairs]
    assert event["record_losses"] == [r.loss_tokens for r in plan.rows]
    _verify(data, [event], dp=2)
    a, b = event["rank_inputs"]
    x, y = event["rank_losses"]
    assert x > 2 and y < b
    first, second, third, fourth = event["record_losses"]
    assert second > 1 and third < plan.rows[2].input_tokens
    shifted = [first, second - 1, third + 1, fourth]
    assert logical(event | {"record_losses": shifted}) != event["logical"]
    for wrong in (
        dict(rank_inputs=[a - 1, b + 1]),
        dict(rank_losses=[x - 1, y + 1]),
        dict(record_losses=shifted),
        dict(record_losses=[float(first), second, third, fourth]),
        dict(record_losses=[True, x - 1, third, fourth]),
        dict(record_losses=[0, x, third, fourth]),
        dict(record_losses=[plan.rows[0].input_tokens + 1, second, third, fourth]),
        dict(record_losses=[first, second, third]),
        dict(record_losses=None),
        dict(gas=2),
    ):
        changed = event | wrong
        changed["logical"] = logical(changed)
        with pytest.raises(ValueError):
            _verify(data, [changed], dp=2)
    missing = event.copy()
    del missing["record_losses"]
    missing["logical"] = logical(missing)
    with pytest.raises(ValueError):
        _verify(data, [missing], dp=2)
    for field, value in ((0, 2), (2, 0), (3, 1)):
        wrong = deepcopy(event)
        wrong["coordinates"]["rows"][1][1][0][field] = value
        wrong["logical"] = logical(wrong)
        with pytest.raises(ValueError):
            _verify(data, [wrong], dp=2)


def test_record_history_repeats_exact_filtered_prefix_after_resealing(tmp_path):
    cfg = _ordered(tmp_path, repeat=2.5)
    history = tmp_path / "steps.jsonl"
    with _reader(cfg) as loader, history.open("w") as log:
        assert loader.main_steps == 5
        for _ in range(loader.main_steps):
            _commit(loader, log)
        data = json.loads(loader.state_dict()["data_plan"])
    events = [json.loads(line) for line in history.read_text().splitlines()]
    _verify(data, events)
    for step, epoch in ((2, 1), (4, 2)):
        # Index 1 was excluded. Substituting it for 2 still leaves a strictly
        # increasing sequence of indices and consecutive repeat ordinals.
        changed = deepcopy(events)
        event = changed[step]
        parts = [parts[0] for _, parts in event["coordinates"]["rows"]]
        assert [part[2] for part in parts] == [0, 2, 3, 4]
        assert parts[1][:3] == [epoch, 1, 2]
        parts[1][2] = 1
        event["logical"] = logical(event)
        assert event["logical"] != events[step]["logical"]
        with pytest.raises(ValueError):
            _verify(data, changed)


def test_legacy_cumulative_rejects_record_losses_even_with_recomputed_digest(tmp_path):
    cfg = _ordered(tmp_path, choose=8)
    stream = StreamConfig.model_validate({**cfg.streams[0].model_dump(), "pack_strategy": "full_sample"})
    history = tmp_path / "steps.jsonl"
    with _reader(replace(cfg, streams=[stream])) as loader, history.open("w") as log:
        plan, _ = _commit(loader, log)
        data = json.loads(loader.state_dict()["data_plan"])
    event = json.loads(history.read_text())
    assert "record_losses" not in event
    _verify(data, [event])
    event["record_losses"] = [row.loss_tokens for row in plan.rows]
    event["logical"] = logical(event)
    with pytest.raises(ValueError):
        _verify(data, [event])


def test_record_recovery_rejects_resealed_drift_and_wrong_layout(tmp_path):
    cfg = _ordered(tmp_path, choose=8)
    history = tmp_path / "steps.jsonl"
    with _reader(cfg) as loader, history.open("w") as log:
        _commit(loader, log)
        data = json.loads(loader.state_dict()["data_plan"])
        following, _ = _commit(loader, log)
    event = json.loads(history.read_text().splitlines()[0])
    assert data["weighted"] is True and "mix_unit" not in data and "mix_unit" not in data["planner"]
    explicit = deepcopy(data)
    explicit["mix_unit"] = explicit["planner"]["mix_unit"] = "row"
    assert _recover(_seal(explicit)).step == 1
    _verify(explicit, [event])
    for path, value in (
        (("record_batch_size",), True),
        (("record_batch_size",), 4.0),
        (("record_batch_size",), 0),
        (("record_batch_size",), 2),
        (("weighted",), False),
        (("weighted",), 1),
        (("mix_unit",), "input_tokens"),
        (("planner", "mix_unit"), "loss_tokens"),
        (("steps",), 3),
        (("planner", "target"), 4 * _SIZE - 1),
        (("planner", "cursor", "offset"), 3),
        (("planner", "started", "chat"), 3),
        (("planner", "state", "positions", "chat", 0), 5),
        (("planner", "anchor", "step_digest"), "0" * 64),
        (("planner", "trained", "chat", 2), 3),
        (("planner", "trained", "chat", 1), 0),
        (("occurrences", "chat", "admitted"), 7),
        (("occurrences", "chat", "pending"), 3),
        (("occurrences", "chat", "calibration"), 1),
        (("finite_budget", 0), 4 * _SIZE * 2 + 1),
        (("terminal",), {}),
    ):
        changed = deepcopy(data)
        branch = changed
        for key in path[:-1]:
            branch = branch[key]
        branch[path[-1]] = value
        _seal(changed)
        with pytest.raises(ValueError):
            _recover(changed)
        with pytest.raises(ValueError):
            _verify(changed, [event])

    # Removing the marker restores the original cumulative length checks.
    legacy = deepcopy(data)
    del legacy["record_batch_size"]
    with pytest.raises(ValueError, match="horizon"):
        _recover(_seal(legacy))
    with pytest.raises(ValueError):
        _verify(legacy, [event])
    with pytest.raises(ValueError, match="unshuffled"):
        _recover(data, shuffle=True)
    with pytest.raises(ValueError, match="divisible"):
        _recover(data, local=3)
    with pytest.raises(ValueError, match="automatic steps"):
        _recover(data, steps=data["steps"], scheduler={"warmup_steps": 0})
    for size in (-1, 8):
        with pytest.raises(ValueError, match="global_batch_size"):
            _recover(data, global_batch_size=size)
    with pytest.raises(ValueError, match="must divide"):
        _recover({"data": data, "info": {"dp": 3}})
    with pytest.raises(ValueError, match="stale"):
        _recover(data, replace(following, step=0))
    with pytest.raises(ValueError):
        _recover(data, replace(following, rows=following.rows[:-1]))
    for edit in (dict(trajectories=2), dict(loss_tokens=0), dict(trajectories=0)):
        rows = (replace(following.rows[0], **edit), *following.rows[1:])
        with pytest.raises(ValueError, match="supervised records"):
            _recover(data, replace(following, rows=rows))
