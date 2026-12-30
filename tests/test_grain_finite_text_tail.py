"""Finite text quotas with shifted, split or whole records at restart."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.grain_train_support import recipe
from tests.test_grain_loader import config
from tests.test_grain_unified_mix import build
from titaninfra.config import StreamConfig
from titaninfra.config.data import validate_scheduling_combination
from titaninfra.data.elastic_plan import FiniteTail
from titaninfra.engine.grain import bind_schedule


def _source(tmp_path, texts, *, pack_strategy="hard_truncate", **quota):
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps({"id": i, "text": text}) + "\n" for i, text in enumerate(texts)))
    stream = StreamConfig(
        local=str(path), stream_id="x", tokenizer_name="test", add_bos_eos=False, pack_strategy=pack_strategy,
        **quota,
    )
    return config(
        stream, steps=None, global_batch_size=2, budget_policy="cumulative", stream_loss_ids=("x",), window=2,
    )


def _consume(reader, expected):
    before = reader.state_dict()
    step = reader.prepare_step()
    count = sum(len(row) - 1 for row in expected)
    assert step.global_input_tokens == step.global_loss_tokens == count
    assert step.per_stream["x"] == (count, count, 0)
    assert step.in_row_padding == 4 * len(expected) - count
    assert step.dummy_slots == step.physical_slots - 4 * len(expected)
    actual = []
    batches = iter(reader)
    for _ in range(step.gas):
        batch = next(batches)
        owners = batch.as_input_dict()["loss_kwargs"]["stream_ids"]
        assert owners.eq(-1).equal(batch.padding_mask)
        assert batch.labels.eq(-100).equal(batch.padding_mask)
        assert int(batch.loss_token_counts) == int((~batch.padding_mask).sum())
        for x, y, pad in zip(
            batch.input.view(-1, 4), batch.labels.view(-1, 4), batch.padding_mask.view(-1, 4), strict=True
        ):
            if not pad.all():
                actual.append((x[~pad].tolist(), y[~pad].tolist()))
    assert sorted(actual) == sorted((list(map(ord, row[:-1])), list(map(ord, row[1:]))) for row in expected)
    assert reader.state_dict() == before
    reader.commit(step.step)
    return step


@pytest.mark.parametrize("quota", [{"choose": 3}, {"repeat": 1.5}])
def test_cumulative_preserves_shifted_tail_across_two_restarts(tmp_path, quota):
    a, b = "ABCDEFG", "HIJKLMNOPQRSTU"
    extra = ["VWXYZab", "unused"] if "choose" in quota else []
    cfg = _source(tmp_path, [a, "", b, *extra], **quota)
    selected = a + b + (extra[0] if extra else a)
    # 28 source tokens become five rows of four targets plus a last row of two.
    rows = [selected[i : i + 5] for i in range(0, len(selected), 5)]
    train = recipe(seq_len=4, global_batch_size=2, grain_budget_policy="cumulative", shuffle=False)
    validate_scheduling_combination(cfg.streams, train)
    with pytest.raises(FiniteTail), build(replace(cfg, budget_policy="exact"), 4):
        pytest.fail("strict exact must still reject six targets in the final eight-token update")
    with build(cfg, 4) as loader:
        schedule = SimpleNamespace(training=SimpleNamespace(), optim=SimpleNamespace(lr_scheduler=SimpleNamespace()))
        bind_schedule(schedule, train, loader)
        assert schedule.training.steps == loader.main_steps == 3
        assert json.loads(loader.state_dict()["data_plan"])["finite_budget"] == [22, 4]
        assert _consume(loader, rows[:2]).gas == 2
        for step in (1, 2):
            state = loader.state_dict()
            ledger = json.loads(state["data_plan"])["occurrences"]["x"]
            assert ledger["excluded"] == 1 and ledger["trained"] == 1
            assert ledger["partial_tokens"] == (3 if step == 1 else 13)
            expected = rows[2 * step : 2 * step + 2]
            with build(cfg, 4, 3) as restored:
                restored.load_state_dict(state)
                actual = _consume(restored, expected)
                reference = _consume(loader, expected)
                assert actual.gas == 1 and actual.dummy_slots == 4
                assert actual.plan_digest == reference.plan_digest and actual.row_hashes == reference.row_hashes
                assert restored.state_dict() == loader.state_dict()
        assert loader.prepare_step() is None
        totals = loader.terminal_audit["totals"]
        assert totals["trained"] == totals["selected"] == [22, 22, 0]
        assert totals["dropped"] == [0, 0, 0]
        final = json.loads(loader.state_dict()["data_plan"])["occurrences"]["x"]
        assert final["trained"] == 3 and final["pending"] == final["dropped"] == final["partial_tokens"] == 0


def test_cumulative_text_cannot_reinterpret_an_exact_cursor_or_change_packing(tmp_path):
    cfg = _source(tmp_path, ["0123456789"] * 2, choose=2)
    with build(replace(cfg, budget_policy="exact"), 4) as old, build(cfg, 4) as current:
        _consume(old, ["01234", "56789"])
        with pytest.raises(ValueError, match="budget policy mismatch"):
            current.load_state_dict(old.state_dict())
    with pytest.raises(ValueError, match="MTP"), build(replace(cfg, num_mtp_layers=1), 4):
        pytest.fail("finite text support must not enable new MTP layouts")
    short = _source(tmp_path, ["abcdeF"], choose=1)
    with pytest.raises(ValueError, match="short terminal suffix"), build(short, 4):
        pytest.fail("one remaining source token has no shifted target")


@pytest.mark.parametrize(
    ("batch", "strategy", "shuffle"), [(4, "hard_truncate", False), (16, "hard_truncate", False), (4, "no_pack", True)]
)
def test_complete_rows_keep_a_real_tail_after_dcp_and_second_resume(tmp_path, batch, strategy, shuffle):
    from dataclasses import asdict

    import torch.distributed.checkpoint as dcp

    from tests.test_grain_cumulative_cpt import _record, _verify
    from tests.test_grain_loader_cumulative import consume
    from tests.test_preflight_recovery import _plan, _seal
    from titaninfra.engine.grain import resume_options

    # One filtered record, one more usable record than selected.
    rows = ["", *[chr(65 + i) * 5 for i in range(batch + 2)]]
    cfg = replace(
        _source(tmp_path, rows, pack_strategy=strategy, choose=batch + 1), global_batch_size=batch, shuffle=shuffle
    )
    train = recipe(seq_len=4, global_batch_size=batch, grain_budget_policy="cumulative", shuffle=shuffle)
    validate_scheduling_combination(cfg.streams, train)
    path = tmp_path / "steps.jsonl"
    with build(cfg, 4) as loader:
        assert loader.main_steps == 2 and loader.committed_stream_epochs() == {"x": 0.0}
        first = consume(loader)
        refs = loader.planner.refs
        assert first.gas == batch and first.global_loss_tokens == batch * 4
        assert loader.committed_stream_epochs() == {"x": 0.0}
        loader.commit(0)
        _record(path, loader, first, refs)
        data = json.loads(loader.state_dict()["data_plan"])
        assert data["finite_budget"] == [4 * (batch + 1), 4] and "record_batch_size" not in data
        assert loader.committed_stream_epochs() == {"x": batch / (batch + 2)}
        assert resume_options(data, train)["saved_full_row_tail"] is True
        _verify(data, [json.loads(path.read_text())])
        tail = consume(loader)
        assert tail.global_input_tokens == tail.global_loss_tokens == 4
        _plan(
            data, next_step=asdict(loader.pending), seq_len=4, local_batch_size=1, global_batch_size=batch,
            grain_budget_policy="cumulative", shuffle=shuffle, dp=2,
        )
        dcp.save({"dataloader": loader}, checkpoint_id=tmp_path / "first", no_dist=True)
        with build(cfg, 4, 2) as resumed:
            dcp.load({"dataloader": resumed}, checkpoint_id=tmp_path / "first", no_dist=True)
            actual = consume(resumed)
            assert actual.plan_digest == tail.plan_digest and actual.gas == 1 and actual.dummy_slots == 4
            refs = resumed.planner.refs
            resumed.commit(1)
            _record(path, resumed, actual, refs)
            assert resumed.committed_stream_epochs() == {"x": (batch + 1) / (batch + 2)}
            final = json.loads(resumed.state_dict()["data_plan"])
            assert final["terminal"]["totals"]["trained"] == [4 * (batch + 1)] * 2 + [0]
            _verify(final, [json.loads(line) for line in path.read_text().splitlines()])
            dcp.save({"dataloader": resumed}, checkpoint_id=tmp_path / "end", no_dist=True)
        with build(cfg, 4) as restored:
            dcp.load({"dataloader": restored}, checkpoint_id=tmp_path / "end", no_dist=True)
            assert restored.prepare_step() is None and restored.index == restored.main_steps == 2
            for wrong in (None, 1, False):
                data["planner"]["full_row_tail"] = wrong
                with pytest.raises(ValueError, match="full_row_tail"):
                    _plan(
                        _seal(data), seq_len=4, local_batch_size=1, global_batch_size=batch,
                        grain_budget_policy="cumulative", shuffle=shuffle, dp=2,
                    )


def test_no_pack_fractional_repeat_commits_only_selected_rows_and_requires_the_tail_marker(tmp_path):
    from tests.test_preflight_recovery import _encoded, _seal

    a, b, c = "ABCDE", "FGHIJ", "KLMNO"
    cfg = _source(tmp_path, [a, b, c], pack_strategy="no_pack", repeat=1.5)
    with pytest.raises(FiniteTail), build(replace(cfg, budget_policy="exact"), 4):
        pytest.fail("strict exact still needs a complete last update")
    with build(cfg, 4) as loader:
        assert loader.main_steps == 3
        _consume(loader, [a, b])
        _consume(loader, [c, a])
        state = loader.state_dict()
        data = json.loads(state["data_plan"])
        assert data["planner"]["full_row_tail"] is True
        del data["planner"]["full_row_tail"]
        with build(cfg, 4) as invalid, pytest.raises(ValueError, match="full-row tail"):
            invalid.load_state_dict({"data_plan": _encoded(_seal(data))})
        with build(cfg, 4, 2) as resumed:
            resumed.load_state_dict(state)
            tail = _consume(resumed, [b])
            expected = _consume(loader, [b])
            assert tail.dummy_slots == 4 and tail.plan_digest == expected.plan_digest
            assert resumed.prepare_step() is None and resumed.state_dict() == loader.state_dict()
            totals = resumed.terminal_audit["totals"]
            assert totals["trained"] == totals["selected"] == [20, 20, 0]
            assert totals["dropped"] == [0, 0, 0]


def test_no_pack_text_requires_whole_rows_and_a_whole_row_budget(tmp_path):
    from tests.test_grain_plan import plan, stream

    source = stream(tmp_path, ["ABCDE", "FGHIJ"], pack_strategy="no_pack", choose=2)
    for target in (3, 6):
        with pytest.raises(ValueError, match="cumulative"):
            plan([source], 4, target, budget_policy="cumulative")
    for target in (4, 8, 12):
        planner = plan([source], 4, target, budget_policy="cumulative")
        assert planner.main_steps == (2 if target == 4 else 1)
        assert "full_row_tail" not in planner.snapshot()
    # The old exact protocol still admits short records whose shifted lengths hit the target.
    short = stream(tmp_path, ["abc", "def"], name="short", pack_strategy="no_pack", repeat=1)
    assert plan([short], 4, 4).main_steps == 1
    with pytest.raises(ValueError, match="full-width"):
        plan([short], 4, 4, budget_policy="cumulative")
    large = stream(tmp_path, ["ABCDE", "FGHIJK"], name="large", pack_strategy="no_pack", choose=2)
    with pytest.raises(ValueError, match="oversized"):
        plan([large], 4, 8, budget_policy="cumulative")


def test_original_balanced_text_plan_retains_its_horizon_and_next_batch(tmp_path):
    from tests.test_grain_loader_cumulative import consume
    from titaninfra.engine.grain import resume_options

    cfg = replace(_source(tmp_path, ["ABCDE"] * 9, repeat=1), global_batch_size=4)
    train = recipe(seq_len=4, global_batch_size=4, grain_budget_policy="cumulative", shuffle=False)
    with build(replace(cfg, saved_full_row_tail=False), 4) as original:
        assert original.main_steps == 2
        assert consume(original).global_input_tokens == 16
        original.commit(0)
        state = original.state_dict()
        data = json.loads(state["data_plan"])
        assert "full_row_tail" not in data["planner"]
        expected = consume(original)
        assert expected.global_input_tokens == 20
        saved = resume_options(data, train)["saved_full_row_tail"]
        assert saved is False
        with build(replace(cfg, saved_full_row_tail=saved), 4) as restored:
            assert restored.main_steps == 2
            restored.load_state_dict(state)
            assert consume(restored).plan_digest == expected.plan_digest
        with build(cfg, 4) as fresh:
            assert fresh.main_steps == 3
            fresh.load_state_dict(state)
            assert fresh.main_steps == 2 and consume(fresh).plan_digest == expected.plan_digest
