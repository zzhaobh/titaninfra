"""Replay a real Qwen3 text pass across Streaming and in-memory Grain delivery."""

import json
from dataclasses import replace

import pytest
import torch.distributed.checkpoint as dcp

from tests.test_grain_materialization_integrity import _count_builds
from tests.test_grain_unified_mix import ASSETS, build
from titaninfra.config import StreamConfig
from titaninfra.data import grain_workers
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_processors import Processor

_WIDTH = 128
_ROOM = 1 << 40


@pytest.fixture(autouse=True)
def local_producer(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: _ROOM)


def _config(tmp_path, budget, *, suffix=0):
    # Qwen3 tokenizes each digit and the final period separately. Sentence
    # cuts give two and three native groups for alternating 256-token draws.
    lengths = (128, 128, 80, 84, 92) if budget == "cumulative" else (128,) * 4
    text = "".join(str(i) * n + "." for i, n in enumerate(lengths)) + "9" * suffix
    path = tmp_path / "text.jsonl"
    path.write_text("".join(
        json.dumps(dict(id=f"doc-{i}", text=doc)) + "\n"
        for i, doc in enumerate((text[:70], text[70:]))
    ))
    source = StreamConfig(
        local=str(path), stream_id="math", tokenizer_name="qwen3", add_bos_eos=False,
        pack_strategy="sentence_boundary" if budget == "cumulative" else "hard_truncate",
        sentence_end_tokens=["."] if budget == "cumulative" else [],
    )
    return GrainLoader.Config(
        streams=[source], processors=[Processor(str(ASSETS), False, add_bos_eos=False)],
        asset_files=[(str(ASSETS / "tokenizer.json"),)], label_vocab_size=152064,
        shuffle=False, global_batch_size=2, steps=10, mode="infinite", budget_policy=budget,
    )


def _step(loader):
    update = loader.prepare_step()
    refs = tuple(loader.planner.refs)
    it = iter(loader)
    batches = [next(it) for _ in range(update.gas)]
    assert sum(int(b.labels.ne(-100).sum()) for b in batches) == update.global_loss_tokens
    assert sum(int((~b.padding_mask).sum()) for b in batches) == update.global_input_tokens
    payload = [tuple(x.tolist() for x in (b.input, b.positions, b.labels, b.padding_mask)) for b in batches]
    loader.commit(update.step)
    return update, refs, payload, loader.state_dict()


@pytest.mark.parametrize("budget", ["cumulative", "exact"])
def test_repeated_delivery_reuses_only_complete_native_text_rows(tmp_path, monkeypatch, budget):
    cfg = _config(tmp_path, budget)
    with monkeypatch.context() as patch:
        patch.setattr(grain_workers, "_available_host_bytes", lambda: 0)
        with build(cfg, _WIDTH) as cold:
            expected = [_step(cold) for _ in range(cfg.steps)]
            assert cold.worker_stats["cache"]["math"]["row_hits"] == 0
    calls = _count_builds(monkeypatch)
    with build(cfg, _WIDTH) as hot:
        assert not calls
        actual = [_step(hot) for _ in range(2)]
        assert hot.worker_stats["cache"]["math"]["materialization"] == "streaming"
        actual.extend(_step(hot) for _ in range(cfg.steps - 2))
        stats = hot.worker_stats["cache"]["math"]
    assert actual == expected
    assert {update.gas for update, *_ in actual} == ({2, 3} if budget == "cumulative" else {2})
    assert any(span.start for _, refs, *_ in actual for ref in refs for span in ref.spans)
    assert any(len(ref.spans) > 1 for _, refs, *_ in actual for ref in refs)
    rows = 5 if budget == "cumulative" else 4
    assert stats["materialization"] == "preload" and stats["prepared_rows"] == rows
    assert 0 < stats["prepared_bytes"] <= stats["capacity_bytes"]
    assert stats["row_hits"] == 3 * rows
    assert len(calls) == 2 * rows == stats["row_deliveries"] - stats["row_hits"]


@pytest.mark.parametrize("budget", ["cumulative", "exact"])
@pytest.mark.parametrize("warm", [False, True])
def test_text_dcp_switches_delivery_in_the_middle_of_a_document(tmp_path, monkeypatch, budget, warm):
    cfg = _config(tmp_path, budget)
    checkpoint = tmp_path / "checkpoint"
    with monkeypatch.context() as patch:
        patch.setattr(grain_workers, "_available_host_bytes", lambda: _ROOM if warm else 0)
        with build(cfg, _WIDTH) as source:
            for _ in range(5):
                _step(source)
            assert bool(source.worker_stats["cache"]["math"]["row_hits"]) == warm
            dcp.save({"dataloader": source}, checkpoint_id=checkpoint, no_dist=True)
            expected = [_step(source) for _ in range(5)]
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 0 if warm else _ROOM)
    with build(replace(cfg, window=1), _WIDTH) as restored:
        dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
        assert [_step(restored) for _ in range(5)] == expected
        assert bool(restored.worker_stats["cache"]["math"]["row_hits"]) != warm


@pytest.mark.parametrize("suffix", [1, 47])
def test_non_aligned_hard_truncate_keeps_the_real_cross_epoch_fragment(tmp_path, monkeypatch, suffix):
    cfg = _config(tmp_path, "exact", suffix=suffix)
    with monkeypatch.context() as patch:
        patch.setattr(grain_workers, "_available_host_bytes", lambda: 0)
        with build(cfg, _WIDTH) as cold:
            expected = [_step(cold) for _ in range(cfg.steps)]
    with build(cfg, _WIDTH) as loader:
        assert [_step(loader) for _ in range(cfg.steps)] == expected
        stats = loader.worker_stats["cache"]["math"]
    assert any(
        r.spans[0].occurrence.epoch != r.spans[-1].occurrence.epoch for _, refs, *_ in expected for r in refs
    )
    assert stats["materialization"] == "streaming"
    assert stats["prepared_rows"] == stats["row_hits"] == 0


@pytest.mark.parametrize("steps", [3, 5])
def test_pressure_drops_in_progress_and_published_text_rows(tmp_path, monkeypatch, steps):
    cfg = _config(tmp_path, "cumulative")
    with build(cfg, _WIDTH) as loader:
        for _ in range(steps):
            _step(loader)
        saved = loader.state_dict()
        before = loader.worker_stats["cache"]["math"]
        assert before["resident_bytes"] + before["prepared_bytes"] > 0
        monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 0)
        loader.workers._refresh_budget(force=True)
        actual = _step(loader)
        after = loader.worker_stats["cache"]["math"]
        assert after["row_hits"] == before["row_hits"]
        assert after["prepared_bytes"] == after["resident_bytes"] == after["pending_eviction_bytes"] == 0
        assert after["materialization"] == "streaming"
    with build(cfg, _WIDTH) as reference:
        reference.load_state_dict(saved)
        assert actual == _step(reference)


def test_rebound_text_fragments_keep_native_seals_and_validate_the_whole_document(tmp_path):
    cfg = _config(tmp_path, "cumulative")
    with build(cfg, _WIDTH) as loader:
        for _ in range(4):
            _step(loader)
        _, refs, *_ = _step(loader)
        pool = loader.workers._inline_records["math"].prepared
        ref = next(r for r in refs if r.spans[0].start)
        (span,) = ref.spans
        output, targets, seal = pool.fetch(ref)
        original = targets.clone()
        targets.zero_()
        output["positions"].fill_(-1)
        output, targets, again = pool.fetch(ref)
        assert again == seal and targets.equal(original) and output["positions"][0].item() == 0
        changed = span._replace(occurrence=span.occurrence._replace(epoch=span.occurrence.epoch + 1))
        with pytest.raises(ValueError, match="native content drift"):
            pool.fetch(ref._replace(spans=(changed,)))
        with pytest.raises(ValueError, match="illegal prepared span"):
            pool.fetch(ref._replace(spans=(span._replace(start=-1),)))
        with pytest.raises(ValueError, match="packed row drift"):
            pool.fetch(ref._replace(row=replace(ref.row, loss_tokens=0)))


def test_sentence_terminal_single_token_keeps_the_native_rejection(tmp_path):
    cfg = _config(tmp_path, "cumulative")
    (tmp_path / "text.jsonl").write_text(json.dumps({"text": "0" * 128 + ".1"}) + "\n")
    with pytest.raises(ValueError, match="short terminal suffix"), build(cfg, _WIDTH) as loader:
        _step(loader)


def test_text_epoch_never_promotes_a_live_projection(tmp_path):
    cfg = _config(tmp_path, "exact")
    path = tmp_path / "text.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["rl_replay"] = []
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with build(cfg, _WIDTH) as loader:
        for _ in range(cfg.steps):
            _step(loader)
        stats = loader.worker_stats["cache"]["math"]
    assert stats["materialization_reason"] == "unavailable_record"
    assert stats["prepared_rows"] == stats["row_hits"] == 0
