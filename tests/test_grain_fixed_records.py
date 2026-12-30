"""A fixed number of updates with one real no_pack record per slot."""

import json
from dataclasses import replace

import pytest

from tests.test_grain_loader import config
from tests.test_grain_record_loader import _consume, _mutate, _reader, _text
from titaninfra.config import StreamConfig
from titaninfra.data.grain_packing import digest
from titaninfra.data.record_quota import source_index


def _fixed_text(tmp_path):
    path = tmp_path / "fixed.jsonl"
    path.write_text("".join(json.dumps({"text": x}) + "\n" for x in ("ABC", "", "D", "EFGHIJKL", "MN")))
    stream = StreamConfig(
        local=str(path), stream_id="x", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack"
    )
    return config(stream, mode="infinite", budget_policy="cumulative", global_batch_size=2, steps=4)


def _plain_step(loader, expected):
    before = loader.state_dict()
    update = loader.prepare_step()
    assert update.gas == 1 and update.dummy_slots == 0
    n = sum(len(x) - 1 for x in expected)
    assert update.per_stream == {"x": (n, n, 0)}
    assert update.in_row_padding == update.physical_slots - n
    batch = next(iter(loader))
    assert batch.padding_mask.equal(batch.labels.eq(-100))
    for i, text in enumerate(expected):
        part = slice(i * loader.size, (i + 1) * loader.size)
        keep = ~batch.padding_mask[part]
        assert batch.input[part][keep].tolist() == list(map(ord, text[:-1]))
        assert batch.labels[part][keep].tolist() == list(map(ord, text[1:]))
    assert before == loader.state_dict()
    loader.commit(update.step)
    return update


def test_text_crops_once_and_crosses_epochs_without_partial_rows(tmp_path):
    cfg = _fixed_text(tmp_path)
    rows = ["ABC", "EFGHIJ", "MN"]
    with _reader(cfg, local=2, size=5) as loader:
        for step in range(4):
            expected = [rows[i % 3] for i in range(2 * step, 2 * step + 2)]
            _plain_step(loader, expected)
            data = json.loads(loader.state_dict()["data_plan"])
            assert data["record_batch_size"] == 2 and "finite_budget" not in data
            assert data["mode"] == "infinite" and data["steps"] == 4 and data["weighted"] is False
            n = 2 * (step + 1)
            epoch, offset = divmod(n - 1, 3)
            assert data["planner"]["cursor"] == dict(step=step + 1, epoch=epoch, offset=offset + 1, last_row_id=n - 1)
            counts = data["occurrences"]["x"]
            assert counts["trained"] == counts["admitted"] == n
            assert counts["pending"] == counts["partial_tokens"] == counts["dropped"] == 0
            assert counts["excluded"] == 2 * (epoch + int(offset >= 1))
        assert loader.prepare_step() is None


def test_shuffled_message_batches_resume_twice_across_a_filtered_epoch(tmp_path):
    cfg, docs = _text(tmp_path)
    cfg = replace(cfg, global_batch_size=3, mode="infinite", steps=4, shuffle=True, seed=42, lookahead=1)
    admitted = dict(zip([0, *range(2, 9)], docs, strict=True))
    order = [source_index(9, i, "chat", 42, epoch, True) for epoch in range(2) for i in range(9)]
    selected = [admitted[i] for i in order if i in admitted]
    with _reader(cfg, local=3) as baseline:
        for step in (0, 1):
            _consume(baseline, selected[step * 3 : step * 3 + 3], step)
        state = baseline.state_dict()
        for step in (2, 3):
            expected = selected[step * 3 : step * 3 + 3]
            reference, _ = _consume(baseline, expected, step)
            with _reader(replace(cfg, window=3, lookahead=6), local=3) as restored:
                restored.load_state_dict(state)
                actual, _ = _consume(restored, expected, step)
                assert actual == reference
                state = restored.state_dict()
                assert state == baseline.state_dict()
        assert baseline.prepare_step() is None
        data = json.loads(state["data_plan"])
        assert data["planner"]["trained"]["chat"][2] == 12
        assert data["planner"]["cursor"]["epoch"] == 1
        assert data["planner"]["cursor"]["offset"] == 4


def test_fixed_records_reject_resealed_count_or_schedule_drift(tmp_path):
    cfg = _fixed_text(tmp_path)
    with _reader(cfg, local=2, size=5) as loader:
        _plain_step(loader, ["ABC", "EFGHIJ"])
        _plain_step(loader, ["MN", "ABC"])
        state = loader.state_dict()
        for changes in (
            {"record_batch_size": ...}, {"record_batch_size": 2.0}, {"mode": "strict"}, {"finite_budget": [8, 5]},
        ):
            with pytest.raises(ValueError, match="record_batch_size|drift"):
                loader.load_state_dict(_mutate(state, **changes))
        for field in ("position", "labels", "started"):
            planner = json.loads(state["data_plan"])["planner"]
            planner.pop("checksum")
            anchor = planner["anchor"]
            for point in (anchor["previous"], planner):
                if field == "position":
                    point["state"]["audit"]["x"]["extra"] = 1
                elif field == "labels":
                    point["trained"]["x"][1] -= 1
                else:
                    point["started"]["x"] += 1
            anchor["binding"] = digest((anchor["previous"], anchor["step_digest"]))
            planner["checksum"] = digest(planner)
            with pytest.raises(ValueError, match="drift"):
                loader.load_state_dict(_mutate(state, planner=planner))
            assert loader.state_dict() == state
        _plain_step(loader, ["EFGHIJ", "MN"])

    for changes in ({"seed": 7}, {"steps": 5}, {"shuffle": True}):
        with _reader(replace(cfg, **changes), local=2, size=5) as changed:
            with pytest.raises(ValueError, match="snapshot drift"):
                changed.load_state_dict(state)


def test_fixed_records_require_explicit_complete_ordinary_batches(tmp_path):
    cfg = _fixed_text(tmp_path)
    for changes in (
        {"calibration": 1}, {"prefix": cfg}, {"steps": None}, {"steps": 0}, {"num_mtp_layers": 1},
        {"global_batch_size": -1}, {"global_batch_size": 3}, {"weighted": True}, {"mode": "strict"},
    ):
        with pytest.raises(ValueError, match="no_pack"), _reader(replace(cfg, **changes), local=2, size=5):
            pytest.fail(f"unsupported combination {changes.keys()} was accepted")
