"""Cumulative CPT uses shifted input counts across text cuts and whole Qwen3 conversations."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.distributed.checkpoint as dcp

from tests.test_grain_plan import plan
from tests.test_grain_unified_mix import build
from tests.test_preflight_recovery import _seal
from tests.test_stream_loss_weighted import _ROOT, _VOCAB, _example
from titaninfra.checkpointing.grain import _history, logical
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.engine.grain import Processor, record


def _sources(root, *, copies=4, scale=0.0):
    # _example constructs the shifted wire reference from literal Qwen3 template fragments.
    tok = Processor(str(_ROOT), True)()
    messages, expected = [], []
    for length in (0, 3, 6):
        chat, wire = _example(root, tok, name="chat", answer="done" + " x" * length, scale=scale)
        messages.append(json.loads(Path(chat.local).read_text()))
        expected.append(wire)
    width = len(expected[-1][0]) + 2
    assert width // 2 < len(expected[0][0]) < len(expected[1][0]) < len(expected[2][0]) < width
    text, _ = _example(root, tok, name="text", answer="", scale=1.0, text_length=3 * (width + 1))
    for source, rows in ((text, [json.loads(Path(text.local).read_text())]), (chat, messages)):
        Path(source.local).write_text(
            "".join(json.dumps(dict(row, id=f"{source.stream_id}-{i}")) + "\n" for i, row in enumerate(rows * copies))
        )
    cfg = GrainLoader.Config(
        streams=[
            text.model_copy(update={"pack_strategy": "hard_truncate"}),
            chat.model_copy(update={"pack_strategy": "full_sample"}),
        ],
        stream_loss_ids=("text", "chat"),
        processors=[Processor(str(_ROOT), flag, add_bos_eos=False) for flag in (False, True)],
        asset_files=[(str(_ROOT / "tokenizer.json"),)] * 2,
        label_vocab_size=_VOCAB,
        steps=5,
        global_batch_size=2,
        shuffle=False,
        budget_policy="cumulative",
    )
    return cfg, width, expected


def _consume(loader, expected):
    saved = loader.state_dict()
    update = loader.prepare_step()
    refs = loader.planner.refs
    # Physical waves can be reordered by placement. Check the original occurrence
    # of every message before comparing the multiset of actual collated examples.
    wanted = []
    for ref in refs:
        if ref.row.stream_id == "chat":
            (span,) = ref.spans
            wire = expected[span.occurrence.index % len(expected)]
            assert (span.start, span.stop, ref.row.trajectories) == (0, len(wire[0]) + 1, 1)
            wanted.append(wire)
    got = []
    it = iter(loader)
    for _ in range(update.gas):
        batch = next(it)
        kw = batch.as_input_dict()["loss_kwargs"]
        keep = ~batch.padding_mask
        owner = kw["stream_ids"]
        assert owner.eq(-1).equal(batch.padding_mask)
        assert kw["loss_weights"].gt(0).equal(batch.labels.ne(-100))
        if owner[keep].eq(1).all():
            got.append((batch.input[keep].tolist(), batch.labels[keep].tolist(), kw["loss_weights"][keep].tolist()))
        else:
            assert owner.eq(0).all() and batch.labels.ne(-100).all()
    assert sorted(got) == sorted(wanted)
    inputs = sum(len(ids) for ids, _, _ in wanted)
    supervised = sum(label != -100 for _, labels, _ in wanted for label in labels)
    assert update.per_stream["chat"] == (inputs, supervised, len(wanted))
    text = (update.gas - len(wanted)) * loader.size
    assert update.per_stream["text"] == (text, text, 0)
    assert update.global_input_tokens == inputs + text
    assert update.global_loss_tokens == supervised + text
    assert loader.state_dict() == saved
    loader.commit(update.step)
    return update, refs


def _record(path, loader, update, refs):
    with path.open("a") as log:
        trainer = SimpleNamespace(
            transaction=SimpleNamespace(run="cpt", selection=SimpleNamespace(info=None), seen={}),
            output=SimpleNamespace(identity=SimpleNamespace(attempt=1)),
            dataloader=loader,
            events=log,
        )
        record(trainer, update, float(update.global_loss_tokens), {"lr": 1e-4}, refs)


def _verify(data, events):
    info = dict(run="cpt", step=len(events), end=data["steps"], dp=1, boundaries={}, ancestors=[])
    _history(data, info, [json.dumps(e) for e in events], 0, "finite_budget" in data, 0)


def test_mixed_history_and_shifted_labels_across_two_dcp_restarts(tmp_path):
    cfg, width, expected = _sources(tmp_path)
    history = tmp_path / "steps.jsonl"
    with build(cfg, width) as baseline:
        for step in range(3):
            before = baseline.state_dict()
            reference = _consume(baseline, expected)
            with build(replace(cfg, window=1, lookahead=1), width) as restored:
                if step:
                    dcp.load({"dataloader": restored}, checkpoint_id=tmp_path / str(step), no_dist=True)
                assert restored.state_dict() == before
                current = _consume(restored, expected)
                assert current == reference and restored.state_dict() == baseline.state_dict()
                _record(history, restored, *current)
                events = [json.loads(line) for line in history.read_text().splitlines()]
                data = json.loads(restored.state_dict()["data_plan"])
                _verify(data, events)
                if step < 2:
                    dcp.save({"dataloader": restored}, checkpoint_id=tmp_path / str(step + 1), no_dist=True)
    first = events[0]
    assert first["occurrences"]["text"]["partial_tokens"] == width + 1
    assert first["occurrences"]["text"]["pending"] == 1
    assert first["per_stream"]["text"] == [width, width, 0]
    assert first["row_counts"]["chat"] == first["per_stream"]["chat"][2] == 1


def test_mixed_history_rejects_resealed_counts_and_split_drift(tmp_path):
    cfg, width, expected = _sources(tmp_path)
    path = tmp_path / "steps.jsonl"
    with build(cfg, width) as loader:
        _record(path, loader, *_consume(loader, expected))
        data = json.loads(loader.state_dict()["data_plan"])
    original = json.loads(path.read_text())
    _verify(data, [original])
    for fault in ("labels", "pending", "position", "coordinates", "chat_span", "text_span"):
        event, saved = deepcopy(original), deepcopy(data)
        if fault == "labels":
            # Preserve the global and rank denominators and the stream totals
            # in the cursor while misattributing one real text target to chat.
            for counts in (event["per_stream"], saved["planner"]["trained"]):
                counts["text"][1] -= 1
                counts["chat"][1] += 1
        elif fault == "pending":
            for occurrence in (event["occurrences"]["text"], saved["occurrences"]["text"]):
                occurrence.update(admitted=0, pending=0)
            event["pending"]["text"] = 0
        elif fault == "position":
            saved["planner"]["state"]["positions"]["text"][1] -= 1
        elif fault == "coordinates":
            del event["coordinates"]
        elif fault == "chat_span":
            event["spans"]["chat"].append([0, width])
        else:
            event["spans"]["text"][0][1] -= 1
        event["logical"] = logical(event)
        with pytest.raises(ValueError, match="inconsistent Grain FULL"):
            _verify(_seal(saved), [event])


def test_finite_text_history_counts_completed_records_separately_from_trajectories(tmp_path):
    from tests.test_grain_finite_text_tail import _source
    from tests.test_grain_loader_cumulative import consume

    cfg = _source(tmp_path, ["ABCDEFG", "", "HIJKLMNOPQRSTU", "VWXYZab"], choose=3)
    path = tmp_path / "steps.jsonl"
    with build(cfg, 4) as loader:
        for step in range(3):
            update = consume(loader)
            refs = loader.planner.refs
            loader.commit(step)
            _record(path, loader, update, refs)
            data = json.loads(loader.state_dict()["data_plan"])
            _verify(data, [json.loads(line) for line in path.read_text().splitlines()])
            assert data["occurrences"]["x"]["partial_tokens"] == (3, 13, 0)[step]
    assert data["occurrences"]["x"]["trained"] == 3
    assert data["terminal"]["totals"]["trained"] == [22, 22, 0]


@pytest.mark.parametrize("mode", ["strict", "infinite"])
def test_split_text_whole_messages_and_exact_next_update_across_restart(tmp_path, mode):
    cfg, width, expected = _sources(tmp_path, copies=4 if mode == "strict" else 1)
    cfg = replace(cfg, mode=mode)
    with build(cfg, width) as loader:
        assert loader.mix_unit == "input_tokens"
        text = chat = 0
        epochs = {"text": set(), "chat": set()}
        for step in range(cfg.steps):
            saved = loader.state_dict()
            update, refs = _consume(loader, expected)
            if not step:
                assert update.global_input_tokens != loader.target
                assert loader.planner.state["positions"]["text"] == [0, width + 1]
            if step in (1, 3):
                with build(replace(cfg, mix_unit="input_tokens", window=1, lookahead=1), width) as resumed:
                    resumed.load_state_dict(saved)
                    assert _consume(resumed, expected) == (update, refs)
                    assert resumed.state_dict() == loader.state_dict()
            for ref in refs:
                sid = ref.row.stream_id
                # Equal input weights retain their deficit across source boundaries.
                assert sid == ("text" if text <= chat else "chat")
                epochs[sid].update(span.occurrence.epoch for span in ref.spans)
                if sid == "text":
                    text += ref.row.input_tokens
                else:
                    chat += ref.row.input_tokens
            assert -width <= 2 * (text + chat - (step + 1) * 2 * width) < width
        assert loader.prepare_step() is None
        assert loader.planner.kernel.cursor.epoch == 0
        assert all((max(seen) > 0) == (mode == "infinite") for seen in epochs.values())
        assert 0 < loader.planner.trained["chat"].loss_tokens < chat
        assert abs(text - chat) <= width


def test_changed_mask_keeps_input_draws_but_cannot_reuse_cursor(tmp_path):
    runs = []
    for scale in (0.0, 1.0):
        cfg, width, expected = _sources(tmp_path, scale=scale)
        with build(cfg, width) as loader:
            draws = []
            for _ in range(cfg.steps):
                _, refs = _consume(loader, expected)
                draws.extend((r.row.stream_id, r.row.input_tokens, r.spans[0].occurrence.index) for r in refs)
            runs.append((draws, loader.planner.trained["chat"].loss_tokens, loader.state_dict()))
    assert runs[0][0] == runs[1][0] and runs[0][1] < runs[1][1]
    with build(cfg, width) as loader, pytest.raises(ValueError, match="snapshot drift"):
        loader.load_state_dict(runs[0][2])


def test_strict_does_not_repeat_to_complete_a_mixed_update(tmp_path):
    cfg, width, expected = _sources(tmp_path, copies=1)
    with build(cfg, width) as loader:
        for _ in range(2):
            _consume(loader, expected)
        before = loader.state_dict()
        with pytest.raises(ValueError, match="horizon shortfall"):
            loader.prepare_step()
        assert loader.state_dict() == before


def test_exact_boundary_and_unshiftable_text_suffix_still_fail(tmp_path):
    cfg, width, expected = _sources(tmp_path)
    with build(replace(cfg, budget_policy="exact"), width) as loader, pytest.raises(ValueError, match="crossing"):
        loader.prepare_step()
    # The final single text token cannot supply a target and cannot borrow an assistant token.
    Path(cfg.streams[0].local).write_text(json.dumps({"text": " x" * (width + 2)}) + "\n")
    with build(cfg, width) as loader:
        _consume(loader, expected)
        before = loader.state_dict()
        with pytest.raises(ValueError, match="short terminal suffix"):
            loader.prepare_step()
        assert loader.state_dict() == before


def test_mixed_budget_does_not_open_other_layouts_or_quotas(tmp_path):
    from titaninfra.data.grain_workers import streams as open_streams

    cfg, _, _ = _sources(tmp_path)
    opened = open_streams(cfg)
    text, chat = opened["text"], opened["chat"]

    def changed(source, **kw):
        return replace(source, config=source.config.model_copy(update=kw))

    for streams in (
        [text],
        [changed(text, pack_strategy="full_sample"), chat],
        [text, changed(chat, pack_strategy="no_pack")],
        [changed(text, proportion=0.0), chat],
        [changed(s, proportion=None) for s in (text, chat)],
        [changed(s, proportion=None, repeat=1) for s in (text, chat)],
    ):
        with pytest.raises(ValueError, match="cumulative"):
            plan(streams, 4, 8, steps=2, budget_policy="cumulative")
    for options in (dict(mode="drop_last"), dict(calibration=1), dict(steps=None)):
        with pytest.raises(ValueError, match="cumulative"):
            plan([text, chat], 4, 8, budget_policy="cumulative", **(dict(steps=2) | options))
