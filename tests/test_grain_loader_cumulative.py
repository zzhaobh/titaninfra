import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from titaninfra.config import StreamConfig
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.engine.grain import Processor


@pytest.fixture
def config(tmp_path):
    root = Path("tests/fixtures/tokenizers/qwen3")
    path = tmp_path / "chat.jsonl"
    row = dict(messages=[dict(role="user", content="hello"), dict(role="assistant", content=" yes" * 25)])
    path.write_text(json.dumps(row) + "\n")
    stream = StreamConfig(
        local=str(path), stream_id="chat", family="qwen3", data_type="messages", pack_strategy="full_sample"
    )
    return GrainLoader.Config(
        streams=[stream],
        processors=[Processor(str(root), True)],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=152064,
        steps=3,
        mode="infinite",
        global_batch_size=1,
        shuffle=False,
    )


def build(cfg, m=1):
    return closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=64,
            num_tokens_per_microbatch=m * 64,
        )
    )


def consume(dl):
    u = dl.prepare_step()
    it = iter(dl)
    batches = [next(it) for _ in range(u.gas)]
    assert u.global_input_tokens == sum(int((~b.padding_mask).sum()) for b in batches) == sum(u.rank_inputs)
    assert u.global_loss_tokens == sum(int(b.labels.ne(-100).sum()) for b in batches) == sum(u.rank_losses) > 0
    return u


def test_resume(config):
    with build(config) as dl:
        exact = dl.state_dict()
        assert "budget_policy" not in json.loads(exact["data_plan"])
        with pytest.raises(ValueError, match="crossing"):
            dl.prepare_step()
    cfg = replace(config, budget_policy="cumulative")
    with build(cfg) as baseline:
        saved = baseline.state_dict()
        assert json.loads(saved["data_plan"])["budget_policy"] == "cumulative"
        for step, m in enumerate((1, 2, 3)):
            with build(cfg, m) as dl:
                dl.load_state_dict(saved)
                u = consume(dl)
                assert dl.state_dict() == saved
                ref = consume(baseline)
                assert u.plan_digest == ref.plan_digest and u.row_hashes == ref.row_hashes
                dl.commit(step)
                baseline.commit(step)
                saved = dl.state_dict()
                assert saved == baseline.state_dict()
                assert abs(dl.planner.trained["chat"].input_tokens - 64 * (step + 1)) <= 32
        assert baseline.planner.kernel.cursor.epoch >= 2 and baseline.prepare_step() is None
    for c, state in [(config, saved), (cfg, exact)]:
        with build(c) as dl, pytest.raises(ValueError, match="policy"):
            dl.load_state_dict(state)
    with build(cfg.for_validation(-1)) as val:
        assert len(list(val)) == 1


def test_commit_drift(config):
    with build(replace(config, budget_policy="cumulative")) as dl:
        saved = dl.state_dict()
        u = consume(dl)
        dl.info = replace(u, global_input_tokens=64, rank_inputs=(64,))
        with pytest.raises(ValueError):
            dl.commit(0)
        object.__setattr__(dl.pending, "global_input_tokens", 64)
        with pytest.raises(ValueError):
            dl.commit(0)
        assert dl.state_dict() == saved


@pytest.fixture
def sentences(tmp_path):
    from tests.test_grain_loader import config as text_config

    # One sentence per packed row. Width 10 leaves two padding positions
    # after shifting. The seventh row ends the first epoch.
    path = tmp_path / "sentences.jsonl"
    path.write_text("".join(json.dumps({"text": letter * 8 + "."}) + "\n" for letter in "ABCDEFG"))
    stream = StreamConfig(
        local=str(path), stream_id="x", tokenizer_name="test", add_bos_eos=False,
        pack_strategy="sentence_boundary", sentence_end_tokens=["."],
    )
    return text_config(stream, mode="infinite", budget_policy="cumulative", global_batch_size=2, steps=4)


def test_complete_groups_round_ties_down_and_carry_both_directions(sentences):
    from tests.test_grain_record_loader import _reader

    # At 40 inputs the second step is exactly between four and six rows.
    # Commit four. The next draw crosses the epoch and recovers the deficit.
    with (
        _reader(sentences, local=2, size=10) as grouped,
        _reader(replace(sentences, saved_group_layout=()), local=2, size=10) as legacy,
    ):
        complete, original = [], []
        for step, (group_rows, old_rows, drift) in enumerate(((2, 2, -4), (2, 3, -8), (4, 2, 4), (2, 3, 0))):
            new, old = consume(grouped), consume(legacy)
            assert new.global_input_tokens == new.global_loss_tokens == group_rows * 8
            assert old.global_input_tokens == old.global_loss_tokens == old_rows * 8
            assert new.gas == group_rows // 2 and new.dummy_slots == 0
            assert old.gas == (old_rows + 1) // 2 and old.dummy_slots == old_rows % 2 * 10
            assert new.in_row_padding == 2 * group_rows
            complete.extend(new.row_hashes)
            original.extend(old.row_hashes)
            for loader in (grouped, legacy):
                loader.commit(step)
            assert grouped.committed_input_tokens == 20 * (step + 1) + drift
            assert abs(legacy.committed_input_tokens - 20 * (step + 1)) <= 5
        assert complete == original and len(complete) == 10
        assert grouped.planner.kernel.cursor == legacy.planner.kernel.cursor
        assert grouped.planner.kernel.cursor.epoch == 1 and grouped.planner.kernel.cursor.offset == 3
        assert grouped.prepare_step() is legacy.prepare_step() is None


@pytest.mark.parametrize("source_local,live_local", [(2, 1), (1, 2), (2, 3)])
def test_infinite_cold_resize_preserves_logical_rows_and_committed_ledger(sentences, source_local, live_local):
    from tests.conftest import make_test_train_config
    from tests.test_grain_record_loader import _reader
    from titaninfra.engine.grain import resume_options

    train = make_test_train_config(
        local_batch_size=live_local, global_batch_size=2, seq_len=10, steps=4, scheduler={"warmup_steps": 0},
        grain_budget_policy="cumulative", grain_end_policy="infinite",
    )
    # On a fresh run one row, or a group wider than the target, uses
    # historical row rounding. A saved two-row group survives either change.
    with _reader(sentences, local=live_local, size=10) as fresh:
        planner = json.loads(fresh.state_dict()["data_plan"])["planner"]
        assert planner.get("group_layout") == ([1, 2, 1] if live_local == 2 else None)
    with _reader(sentences, local=source_local, size=10) as original:
        consume(original)
        original.commit(0)
        saved = original.state_dict()
        for step in range(1, sentences.steps):
            data = json.loads(saved["data_plan"])
            options = resume_options(data, train)
            layout = (1, 2, 1) if source_local == 2 else ()
            assert options["saved_group_layout"] == layout
            assert ("group_layout" in data["planner"]) == bool(layout)
            cfg = replace(
                sentences, saved_group_layout=layout, saved_target=options["saved_target"],
                saved_mix_unit=options["saved_mix_unit"],
            )
            with _reader(cfg, local=live_local, size=10) as cold:
                cold.load_state_dict(saved)
                before = cold.committed_input_tokens
                ref, actual = consume(original), consume(cold)
                assert cold.state_dict() == saved and cold.committed_input_tokens == before
                assert actual.plan_digest == ref.plan_digest and actual.row_hashes == ref.row_hashes
                assert actual.per_stream == ref.per_stream and cold.planner.refs == original.planner.refs
                assert actual.gas == (len(ref.row_hashes) + live_local - 1) // live_local
                assert actual.dummy_slots == (actual.gas * live_local - len(ref.row_hashes)) * 10
                original.commit(step)
                cold.commit(step)
                saved = cold.state_dict()
                assert saved == original.state_dict()


def test_complete_groups_reject_resealed_layout_and_budget_drift(sentences):
    from tests.test_grain_record_loader import _mutate, _reader
    from titaninfra.data.grain_packing import digest

    with _reader(sentences, local=2, size=10) as source:
        for step in range(3):
            consume(source)
            source.commit(step)
        saved = source.state_dict()
    for fault in ("missing", "malformed", "geometry", "ledger"):
        planner = json.loads(saved["data_plan"])["planner"]
        del planner["checksum"]
        if fault == "missing":
            del planner["group_layout"]
        elif fault == "malformed":
            planner["group_layout"] = [True, 2, 1]
        elif fault == "geometry":
            planner["group_layout"] = [2, 1, 1]  # Same capacity, different saved geometry.
        else:
            # The previous commit trained 32 tokens at a cumulative target
            # of 40. A deficit of 11 exceeds the half-group bound of 10.
            anchor = planner["anchor"]
            assert anchor["previous"]["trained"]["x"] == [32, 32, 0]
            anchor["previous"]["trained"]["x"] = [29, 29, 0]
            anchor["binding"] = digest((anchor["previous"], anchor["step_digest"]))
        planner["checksum"] = digest(planner)
        with _reader(sentences, local=2, size=10) as cold:
            before = cold.state_dict()
            with pytest.raises(ValueError, match="group_layout|drift"):
                cold.load_state_dict(_mutate(saved, planner=planner))
            assert cold.state_dict() == before


def _finite_pairs(config):
    from tests.test_grain_record_loader import _documents

    # Eighteen distinct source records, two complete conversations per row.
    stream = config.streams[0].model_copy(update={"choose": 18})
    path = Path(stream.local)
    sample = json.loads(path.read_text())
    path.write_text("".join(json.dumps(dict(sample, id=i)) + "\n" for i in range(18)))
    cfg = replace(config, streams=[stream], global_batch_size=3, steps=None, mode="strict", budget_policy="cumulative")
    doc = _documents(cfg, [sample], 128)[0].document
    tokens = getattr(doc, "tokens", doc)
    return cfg, 2 * len(tokens) - 1, [t[1] for t in (tokens + tokens)[1:]]


@pytest.mark.parametrize("legacy", [False, True], ids=["groups", "legacy-rows"])
def test_finite_packed_commit_and_cold_replay_keep_every_message(config, legacy):
    from tests.test_grain_record_loader import _reader

    cfg, size, labels = _finite_pairs(config)
    source = replace(cfg, saved_group_layout=()) if legacy else cfg
    # The first boundary is exactly three rows. Groups of two break the
    # tie downwards, then recover the two missing conversations on step 2.
    counts = (3, 3, 3) if legacy else (2, 4, 3)
    order = []
    with _reader(source, local=2, size=size) as baseline:
        assert baseline.main_steps == len(counts)
        saved = baseline.state_dict()
        for step, count in enumerate(counts):
            planner = json.loads(saved["data_plan"])["planner"]
            if legacy:
                assert "group_layout" not in planner and "finite_rows" not in planner
            else:
                assert planner["group_layout"] == [1, 2, 1] and planner["finite_rows"] == 9
            with _reader(cfg, local=2, size=size) as restored:
                restored.load_state_dict(saved)
                update = consume(restored)
                assert update == consume(baseline)
                assert restored.state_dict() == saved
                refs = restored.planner.refs
                assert refs == baseline.planner.refs and len(refs) == count
                for ref in refs:
                    assert len(ref.spans) == 2 and ref.row.trajectories == 2
                    order.extend(span.occurrence.index for span in ref.spans)
                assert update.dummy_slots == count % 2 * size
                assert update.per_stream["chat"] == (count * size, count * sum(t != -100 for t in labels), 2 * count)
                actual = [row.tolist() for b in restored.batches for row in b.labels.view(2, size)]
                assert actual == [labels] * count + [[-100] * size] * (count % 2)
                baseline.commit(step)
                restored.commit(step)
                saved = restored.state_dict()
                assert saved == baseline.state_dict()
        assert order == list(range(18))
        assert baseline.prepare_step() is None
    with _reader(cfg, local=2, size=size) as complete:
        complete.load_state_dict(saved)
        assert complete.prepare_step() is None and complete.state_dict() == saved
        totals = complete.terminal_audit["totals"]
        assert totals["selected"] == totals["trained"] == [9 * size, 9 * sum(t != -100 for t in labels), 18]
        assert totals["dropped"] == [0, 0, 0]


def test_finite_packed_phases_resume_legacy_rows_after_calibration(config):
    from tests.test_grain_record_loader import _reader

    cfg, size, _ = _finite_pairs(config)
    stream = cfg.streams[0].model_copy(update={"choose": None, "proportion": 1.0})
    prefix = replace(cfg, streams=[stream], steps=1, mode="infinite")
    phased = replace(cfg, prefix=prefix)
    historical = replace(cfg, saved_group_layout=(), prefix=replace(prefix, saved_group_layout=()))
    with _reader(historical, local=2, size=size) as old, _reader(phased, local=2, size=size) as live:
        # The two checkpoints bind independent planner keys. Either phase
        # rounding three rows to two would change that phase's next draw.
        assert live.state_dict() == old.state_dict()
        for state in live.state_dict().values():
            planner = json.loads(state["data_plan"])["planner"]
            assert "group_layout" not in planner and "finite_rows" not in planner
        for loader in (old.calibration, live.calibration):
            assert len(consume(loader).row_hashes) == 3
            loader.commit(0)
        saved = old.state_dict()
        assert live.state_dict() == saved and live.next_loader(1) is live.main
        expected = []
        for step in range(3):
            expected.append(consume(old.main))
            old.main.commit(step)
        final = old.state_dict()
    with _reader(phased, local=2, size=size) as cold:
        cold.load_state_dict(saved)
        for step, reference in enumerate(expected):
            assert len(reference.row_hashes) == 3 and consume(cold.next_loader(step + 1)) == reference
            cold.main.commit(step)
        assert cold.state_dict() == final and cold.next_loader(4) is None
    for invalid in (
        replace(phased, saved_group_layout=(1, 2, 1)),
        replace(phased, prefix=replace(prefix, saved_group_layout=(1, 2, 1))),
    ):
        with pytest.raises(ValueError, match="group_layout"), _reader(invalid, local=2, size=size):
            pass


def test_finite_packed_rejects_changed_row_count_before_drawing(config):
    from tests.test_grain_record_loader import _mutate, _reader
    from titaninfra.data.grain_packing import digest

    cfg, size, _ = _finite_pairs(config)
    with _reader(cfg, local=2, size=size) as original:
        consume(original)
        original.commit(0)
        saved = original.state_dict()
    with _reader(cfg, local=2, size=size) as cold:
        before = cold.state_dict()
        for n in (None, 8, 10, 9.0):
            planner = json.loads(saved["data_plan"])["planner"]
            del planner["checksum"]
            if n is None:
                del planner["finite_rows"]
            else:
                planner["finite_rows"] = n
            planner["checksum"] = digest(planner)
            with pytest.raises(ValueError, match="finite_rows"):
                cold.load_state_dict(_mutate(saved, planner=planner))
            assert cold.state_dict() == before and cold.drawn == 0


def test_finite_checkpoint(config, tmp_path):
    from tests.test_grain_resume import _schedule_disk
    from titaninfra.data.grain_packing import digest

    stream = config.streams[0].model_copy(update={"repeat": 3})
    cfg = replace(config, streams=[stream], steps=None, mode="strict", budget_policy="cumulative")
    with build(cfg) as dl:
        assert dl.main_steps == 2
        data = json.loads(dl.state_dict()["data_plan"])
        total, longest = data["finite_budget"]
        assert total == 3 * longest and total % dl.target
        for bad in (None, [total + 1, longest], [total, longest - 1]):
            altered = data.copy()
            if bad is None:
                del altered["finite_budget"]
            else:
                altered["finite_budget"] = bad
            altered.pop("checksum")
            altered["checksum"] = digest(altered)
            with pytest.raises(ValueError, match="drift"):
                dl.load_state_dict(dict(data_plan=json.dumps(altered, sort_keys=True, separators=(",", ":")).encode()))
    _schedule_disk(tmp_path, None, None, finite=cfg)
