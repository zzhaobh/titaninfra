"""Continuous interleaved records retain shifted targets and whole media across rows."""

import json
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from tests.data.test_split_decode import _jpeg
from tests.test_grain_interleaved_budget import WIDTH, _config, _open
from tests.test_grain_prepared_media import _interleaved, _stream
from tests.test_grain_unified_input_vision import _split
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_packing import next_row
from titaninfra.data.grain_workers import streams


def _record(*, last=None):
    return dict(
        id=0,
        text_segments=["q " * 14, "a " * 10, "q " * 20],
        images=[_jpeg("red"), _jpeg("blue") if last is None else last],
        image_positions=[1, 2],
    )


def _source(tmp_path, rows, *, mixed=False):
    cfg, tokenizer = _config(tmp_path, mixed)
    pq.write_table(pa.Table.from_pylist(rows), Path(cfg.streams[0].local))
    stream = streams(cfg)["vlm"]
    assert stream.continuous_interleaved
    return cfg, tokenizer, stream


def _request(stream, n=1):
    return tuple(Occurrence(stream.source.digest, stream.sid, 0, i, i) for i in range(n))


def _refs(stream, probe, width=WIDTH):
    refs = []
    pos = [0, 0]
    while not pos[0]:
        ref = next_row(stream, width, len(refs), pos, lambda i: (probe, i) if i == 0 else None)
        assert ref is not None and len(ref.spans) == 1
        assert ref.spans[0].occurrence == probe.occurrence
        assert ref.spans[0].start == (refs[-1].spans[0].stop if refs else 0)
        refs.append(ref)
    assert pos == [1, 0]
    return refs


def test_shifted_targets_and_physical_pixels_match_a_single_long_document(tmp_path):
    cfg, _, stream = _source(tmp_path, [_record()])
    req = _request(stream)
    old = replace(stream, continuous_interleaved=False)
    assert old.identity != stream.identity
    (pinned,) = streams(replace(cfg, pinned=(old.identity,))).values()
    assert pinned.identity == old.identity and not pinned.continuous_interleaved
    assert old.probe(req, WIDTH)[0].reason == "overlength"
    gold = old._read(req, 256)[0].document
    whole_width = len(gold.tokens) - 1
    (whole,) = stream.probe(req, whole_width)
    assert old.probe(req, whole_width) == (whole,) and not whole.cuts
    with pytest.raises(ValueError, match="chunk offset"):
        next_row(stream, whole_width, 1, [0, 3], lambda i: (whole, i))
    (probe,) = stream.probe(req, WIDTH)
    assert probe.valid_cuts(continuous_interleaved=True, seq_len=WIDTH)
    assert not probe.valid_cuts(continuous_interleaved=False, seq_len=WIDTH)
    assert not probe._replace(labels=probe.labels + 1).valid_cuts(continuous_interleaved=True, seq_len=WIDTH)
    refs = _refs(stream, probe)
    assert [r.row.input_tokens for r in refs] == [14, 14, 16, 8]
    assert [r.row.visual_patches for r in refs] == [0, 8, 8, 0]
    inputs, targets, pixels, grids = [], [], [], []
    for ref in refs:
        output, labels = stream.materialize(ref, WIDTH, pad_id=0)
        valid = ~output["padding_mask"]
        assert output["positions"][valid].tolist() == list(range(ref.row.input_tokens))
        assert labels.ne(-100).sum().item() == ref.row.loss_tokens
        assert labels[~valid].eq(-100).all()
        inputs.extend(output["input"][valid].tolist())
        targets.extend(labels[valid].tolist())
        if ref.row.visual_patches:
            pixels.append(output["pixel_values"])
            grids.extend(output["grid_thw"])
        else:
            assert "pixel_values" not in output
    assert inputs == [i for i, _ in gold.tokens[:-1]]
    assert targets == [label for _, label in gold.tokens[1:]]
    assert grids == gold.images[1] and torch.equal(torch.cat(pixels), gold.images[0])
    with pytest.raises(ValueError, match="chunk offset"):
        next_row(stream, WIDTH, 1, [0, 3], lambda i: (probe, i))
    forged = refs[1]._replace(spans=(refs[1].spans[0]._replace(stop=refs[1].spans[0].stop - 1),))
    with pytest.raises(ValueError, match="chunk boundary"):
        stream.materialize(forged, WIDTH, pad_id=0)


def test_split_decode_returns_identical_probe_and_sealed_fragments(tmp_path):
    _, _, stream = _source(tmp_path, [_record()])
    req = _request(stream)
    (probe,) = stream.probe(req, WIDTH)
    assert _split(stream, req, WIDTH) == (probe,)
    for ref in _refs(stream, probe):
        split = _split(stream, ref, WIDTH, pad=0)
        assert split[2] == stream.materialize(ref, WIDTH, pad_id=0, sealed=True)[2]


def test_nearby_paragraph_ends_the_first_row_before_both_images(tmp_path):
    from titaninfra.data.grain_documents import _validate_vision

    stream = _interleaved(tmp_path, "inkling2_loop")
    doc = stream._read(_request(stream), 512)[0].document
    separator = stream.tokenizer.encode("\n\n", add_bos=False, add_eos=False)
    assert separator
    width = 32
    left = [(1, 1)] * (width - 2 - len(separator)) + [(x, x) for x in separator]
    tokens = left + [(2, 2)] * 4 + doc.tokens
    chunks = _validate_vision(doc._replace(tokens=tokens), stream.tokenizer, chunk_width=width)
    assert len(chunks) == 2
    assert chunks[0].stop == len(left) + 1 and chunks[0].patches == 0
    assert chunks[1].patches == len(doc.images[0])


@pytest.mark.parametrize("family", ["inkling2_loop", "kimi_vl"])
def test_native_media_block_exact_fit_and_one_token_over(tmp_path, family):
    from itertools import groupby

    stream = replace(_interleaved(tmp_path, family), continuous_interleaved=True)
    req = _request(stream)
    gold = stream._read(req, 512)[0].document
    blocks = [list(group) for masked, group in groupby(gold.tokens, lambda x: x[1] == -100) if masked]
    assert len(blocks) == 2 and len(blocks[0]) == len(blocks[1])
    width = len(blocks[0])
    # A single word between two full-width images already supplies the
    # preceding image's next target. Its own row would have no target left.
    (impossible,) = stream.probe(req, width)
    assert impossible.reason == "overlength_no_supervised_split" and not impossible.cuts
    assert _split(stream, req, width) == (impossible,)

    root = tmp_path / "supervised"
    root.mkdir()
    row = stream.source.take([0])[0].data | {"text_segments": ["a a", "b b", "c"]}
    stream = replace(
        _stream(root, row, family, stream.tokenizer, data_type="text", add_bos_eos=True),
        continuous_interleaved=True,
    )
    req = _request(stream)
    gold = stream._read(req, 512)[0].document
    (probe,) = stream.probe(req, width)
    assert probe.reason is None and probe.valid_cuts(continuous_interleaved=True, seq_len=width)
    assert all(chunk.labels > 0 for chunk in probe.cuts)
    data = [stream.materialize(ref, width, pad_id=0) for ref in _refs(stream, probe, width)]
    images = [out for out, _ in data if "pixel_values" in out]
    assert [out["input"].tolist() for out in images] == [[tok for tok, _ in block] for block in blocks]
    assert torch.equal(torch.cat([out["pixel_values"] for out in images]), gold.images[0])
    assert [g for out in images for g in out["grid_thw"]] == gold.images[1]
    assert [v for out, labels in data for v in labels[~out["padding_mask"]].tolist()] == [
        label for _, label in gold.tokens[1:]
    ]
    (too_big,) = stream.probe(req, width - 1)
    assert too_big.reason == "overlength" and not too_big.cuts


@pytest.mark.parametrize("last,reason", [(b"truncated", "invalid_image"), (_jpeg("blue", (160, 128)), "overlength")])
def test_unusable_second_image_cannot_commit_a_valid_prefix(tmp_path, last, reason):
    rows = [_record(last=last), _record() | {"id": 1}]
    cfg, tokenizer, stream = _source(tmp_path, rows)
    request = _request(stream, 2)
    dropped, next_doc = stream.probe(request, WIDTH)
    assert dropped.reason == reason and not dropped.length and not dropped.cuts
    assert next_doc.reason is None and next_doc.cuts
    assert _split(stream, request, WIDTH) == (dropped, next_doc)
    with _open(cfg, tokenizer) as loader:
        _, refs = _consume(loader)
        assert refs and all(span.occurrence.index == 1 for ref in refs for span in ref.spans)
        assert json.loads(loader.state_dict()["data_plan"])["occurrences"]["vlm"]["excluded"] == 1


@pytest.mark.parametrize("text_length", [2, 12, 13, 17, 20])
def test_terminal_image_without_eos_keeps_its_closing_marker(tmp_path, text_length):
    row = dict(id=0, text_segments=["q " * text_length], images=[_jpeg("red")], image_positions=[1])
    _, _, stream = _source(tmp_path, [row])
    stream = replace(stream, config=stream.config.model_copy(update={"add_bos_eos": False}))
    request = _request(stream)
    gold = stream._read(request, 256)[0].document
    assert len(gold.tokens) == text_length + 4
    (probe,) = stream.probe(request, WIDTH)
    assert probe.valid_cuts(continuous_interleaved=True, seq_len=WIDTH)
    assert all(chunk.labels > 0 for chunk in probe.cuts)
    assert _split(stream, request, WIDTH) == (probe,)
    rows = [stream.materialize(ref, WIDTH, pad_id=0) for ref in _refs(stream, probe)]
    assert [x for out, _ in rows for x in out["input"][~out["padding_mask"]].tolist()] == [
        tok for tok, _ in gold.tokens
    ]
    assert [y for out, labels in rows for y in labels[~out["padding_mask"]].tolist()] == [
        *(y for _, y in gold.tokens[1:]),
        -100,
    ]
    assert torch.equal(rows[-1][0]["pixel_values"], gold.images[0])
    assert sum(int(labels.ne(-100).sum()) for _, labels in rows) == text_length - 1
    assert stream.probe(request, 3)[0].reason == "overlength"
    if text_length + 4 <= WIDTH:
        assert len(rows) == 1
        # Historical whole-row admission is pinned to the original shift.
        old = replace(stream, continuous_interleaved=False)
        (legacy,) = old.probe(request, WIDTH)
        assert legacy.length == len(gold.tokens) and not legacy.cuts


def _consume(loader):
    before = loader.state_dict()
    update = loader.prepare_step()
    refs = loader.planner.refs
    batches = iter(loader)
    actual = {sid: [0, 0, 0] for sid in loader.cfg.stream_loss_ids}
    for _ in range(update.gas):
        batch = next(batches)
        valid = ~batch.padding_mask
        (owner,) = batch.model_kwargs["loss_kwargs"]["stream_ids"][valid].unique().tolist()
        sid = loader.cfg.stream_loss_ids[owner]
        actual[sid][0] += int(valid.sum())
        actual[sid][1] += int(batch.labels.ne(-100).sum())
    assert update.per_stream == {k: tuple(v) for k, v in actual.items()}
    assert before == loader.state_dict()
    loader.commit(update.step)
    return update, refs


def test_terminal_image_with_empty_target_tail_rebalances_before_commit_and_restore(tmp_path):
    row = dict(id=0, text_segments=["q " * WIDTH], images=[_jpeg("red")], image_positions=[1])
    cfg, tokenizer, _ = _source(tmp_path, [row])
    cfg = replace(cfg, streams=[cfg.streams[0].model_copy(update={"add_bos_eos": False})], global_batch_size=1)
    stream = streams(cfg)["vlm"]
    request = _request(stream)
    (probe,) = stream.probe(request, WIDTH)
    assert _split(stream, request, WIDTH) == (probe,)
    assert [chunk.labels for chunk in probe.cuts] == [14, 1]
    head, tail = probe.cuts
    forged = probe._replace(cuts=(head._replace(labels=15), tail._replace(labels=0)))
    assert not forged.valid_cuts(continuous_interleaved=True, seq_len=WIDTH)
    gold = stream._read(request, 256)[0].document
    rows = [stream.materialize(ref, WIDTH, pad_id=0) for ref in _refs(stream, probe)]
    assert [y for out, labels in rows for y in labels[~out["padding_mask"]].tolist()] == [
        *(y for _, y in gold.tokens[1:]),
        -100,
    ]
    with _open(cfg, tokenizer) as loader:
        first = _consume(loader)
        saved = loader.state_dict()
        remaining = [_consume(loader) for _ in range(cfg.steps - 1)]
        final = loader.state_dict()
    history = [first, *remaining]
    assert all(update.global_loss_tokens > 0 for update, _ in history)
    assert [(s.occurrence.epoch, s.start, s.stop) for _, refs in history for ref in refs for s in ref.spans] == [
        (epoch, a, b) for epoch in range(12) for a, b in [(0, 15), (15, 22)]
    ]
    assert sum(u.global_input_tokens for u, _ in history) == 12 * 20
    assert sum(u.global_loss_tokens for u, _ in history) == 12 * 15
    with _open(replace(cfg, window=1, lookahead=1), tokenizer) as restored:
        restored.load_state_dict(saved)
        assert [_consume(restored) for _ in remaining] == remaining
        assert restored.state_dict() == final


def test_unsplittable_zero_supervision_tail_rejects_whole_record_before_the_first_step(tmp_path):
    # Four touching images leave no room for any preceding text in their final row.
    row = dict(id=0, text_segments=["q " * WIDTH], images=[_jpeg("red")] * 4, image_positions=[1] * 4)
    cfg, tokenizer, _ = _source(tmp_path, [row, _record() | {"id": 1}])
    cfg = replace(cfg, streams=[cfg.streams[0].model_copy(update={"add_bos_eos": False})], global_batch_size=1)
    stream = streams(cfg)["vlm"]
    rejected, kept = stream.probe(_request(stream, 2), WIDTH)
    assert rejected.reason == "overlength_no_supervised_split" and not rejected.length and not rejected.cuts
    assert not kept.reason
    with _open(cfg, tokenizer) as loader:
        _, refs = _consume(loader)
        assert refs and all(span.occurrence.index == 1 for ref in refs for span in ref.spans)
        assert json.loads(loader.state_dict()["data_plan"])["occurrences"]["vlm"]["excluded"] == 1


@pytest.mark.parametrize("mixed", [False, True], ids=["pretrain", "cpt"])
def test_cold_restore_between_chunks_preserves_physical_and_mixed_ledgers(tmp_path, mixed):
    cfg, tokenizer, _ = _source(tmp_path, [_record(last=b"bad"), _record() | {"id": 1}], mixed=mixed)
    cfg = replace(cfg, global_batch_size=1)
    with _open(cfg, tokenizer) as loader:
        for _ in range(cfg.steps - 1):
            _, refs = _consume(loader)
            for ref in refs:
                if ref.row.stream_id == "vlm":
                    assert all(span.occurrence.index == 1 for span in ref.spans)
            saved = loader.state_dict()
            payload = json.loads(saved["data_plan"])
            entry = payload["occurrences"]["vlm"]
            if entry["partial_tokens"]:
                break
        assert entry["partial_tokens"] == 15 and entry["excluded"] == 1
        assert (entry["admitted"], entry["pending"], entry["trained"]) == (1, 1, 0)
        expected = [_consume(loader) for _ in range(cfg.steps - loader.index)]
        assert any(s.start == 15 for _, rows in expected for ref in rows for s in ref.spans)
        assert any(
            s.occurrence.epoch > 0
            for _, rows in expected
            for ref in rows
            for s in ref.spans
            if ref.row.stream_id == "vlm"
        )
        end = loader.state_dict()
    with _open(replace(cfg, window=1, lookahead=1), tokenizer) as restored:
        restored.load_state_dict(saved)
        assert [_consume(restored) for _ in expected] == expected
        assert restored.state_dict() == end


def _replay_peers(rank, root, cfg, expected):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "gloo").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        with closing(
            cfg.build(
                dp_rank=rank,
                dp_world_size=2,
                tokenizer=cfg.processors[0](),
                max_context_length=WIDTH,
                num_tokens_per_microbatch=WIDTH,
            )
        ) as loader:
            dcp.load({"dataloader": loader}, checkpoint_id=root / "between")
            for original, state in expected:
                update = loader.prepare_step()
                assert (update.plan_digest, update.row_hashes, update.per_stream) == (
                    original.plan_digest,
                    original.row_hashes,
                    original.per_stream,
                )
                batches = iter(loader)
                inputs = labels = 0
                for _ in range(update.gas):
                    batch = next(batches)
                    inputs += int((~batch.padding_mask).sum())
                    labels += int(batch.labels.ne(-100).sum())
                assert (inputs, labels) == (update.rank_inputs[rank], update.rank_losses[rank])
                loader.commit(update.step)
                assert loader.state_dict() == state
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_dcp_replay_from_one_to_two_ranks_preserves_chunk_plan_and_seals(tmp_path):
    cfg, tokenizer, _ = _source(tmp_path, [_record()], mixed=True)
    with _open(cfg, tokenizer) as loader:
        _consume(loader)
        assert json.loads(loader.state_dict()["data_plan"])["occurrences"]["vlm"]["partial_tokens"] == 15
        dcp.save({"dataloader": loader}, checkpoint_id=tmp_path / "between", no_dist=True)
        expected = []
        for _ in range(4):
            update, _ = _consume(loader)
            expected.append((update, loader.state_dict()))
    torch.multiprocessing.spawn(_replay_peers, args=(tmp_path, replace(cfg, window=1, lookahead=1), expected), nprocs=2)
