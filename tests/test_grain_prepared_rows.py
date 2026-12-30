"""Compare indexed Grain rows with independent native planning and delivery."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import msgspec
import pytest
import torch
from transformers import PreTrainedTokenizerFast

from titaninfra.config import StreamConfig
from titaninfra.data import grain_documents
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_materialization import build_rows, fetch_prepacked, prepack
from titaninfra.data.grain_packing import Stream, row_seal
from titaninfra.data.grain_plan import Planner
from titaninfra.data.grain_preparation import encode_records, reuse_records
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.data.grain_workers import Admission

_PAD = 7
_ROOM = 1 << 20


@pytest.fixture(scope="module")
def tokenizer():
    path = Path(__file__).parent / "fixtures/tokenizers/qwen3"
    return PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)


def _stream(tmp_path, tokenizer, rule="full_sample", *, repeat=None, count=3, reject=None):
    path = tmp_path / "messages.jsonl"
    turn = [
        {"role": "user", "blocks": [{"type": "text", "text": "q"}]},
        {"role": "assistant", "weight": 0.4, "blocks": [{"type": "text", "text": "answer"}]},
    ]
    path.write_text("".join(
        json.dumps(dict(id=f"row-{i}", messages=turn if i != reject else "{")) + "\n" for i in range(count)
    ))
    cfg = StreamConfig(
        local=str(path), stream_id="chat", family="qwen3", tokenizer_name="qwen3",
        data_type="messages", pack_strategy=rule, sft_mask_mode="manual", repeat=repeat,
    )
    stream = Stream(cfg, IndexedSource.from_stream(cfg), tokenizer, "assets")
    (probe,) = stream.probe((Occurrence(stream.source.digest, stream.sid, 0, 0, 0),), 512)
    assert probe.length > 2
    # Two complete documents plus padding. The third is a lookahead.
    return stream, 2 * probe.length + 1


def _refs(stream, width):
    schedule = {} if stream.config.repeat else dict(mode="infinite", steps=6)
    planner = Planner([stream], seq_len=width, target=width, budget_policy="cumulative", shuffle=False, **schedule)
    refs = []
    while step := planner.plan():
        refs.extend(planner.refs)
        planner.ack(step)
    return refs


def _read(stream, seen):
    def read(req, width):
        (occ,) = req
        assert occ.ordinal == occ.index and occ.epoch == 0
        seen.append(occ.index)
        return stream._read(req, width, admit=Admission(_ROOM, 0))

    return read


def _compare(ref, got, expected):
    output, labels, seal = got
    native, targets, independent = expected
    assert seal == independent == row_seal(ref, output, labels)
    assert output.keys() == native.keys()
    for key in native:
        assert torch.equal(output[key], native[key])
    assert torch.equal(labels, targets)
    assert output["padding_mask"].any() and labels[output["padding_mask"]].eq(-100).all()
    assert output["loss_weights"].eq(0.4).any()


@pytest.mark.parametrize("rule", ["no_pack", "full_sample"])
def test_prepared_natural_rows_match_native_across_epochs(tmp_path, tokenizer, monkeypatch, rule):
    stream, width = _stream(tmp_path, tokenizer, rule)
    refs = _refs(stream, width)
    assert any(ref.spans[0].occurrence.epoch > 0 for ref in refs)
    expected = [stream.materialize(ref, width, pad_id=_PAD, sealed=True) for ref in refs]
    request = tuple(Occurrence(stream.source.digest, stream.sid, 5, i, i) for i in range(3))
    original = stream._read(request, width)
    seen = []
    pool = build_rows(stream, width, _PAD, read=_read(stream, seen), budget=_ROOM)
    assert seen == [0, 1, 2] and len(pool) == (3 if rule == "no_pack" else 2)
    assert len(pool) * width * 29 < pool.size_bytes <= _ROOM
    monkeypatch.setattr(grain_documents, "_document", lambda *a, **k: pytest.fail("re-encoded after preparation"))
    monkeypatch.setattr(Stream, "materialize", lambda *a, **k: pytest.fail("repacked after preparation"))
    assert stream._read(request, width, process=pool.process) == original
    with pytest.raises(ValueError, match="budget"):
        stream._read(request, width, admit=Admission(1, 0), process=pool.process)
    for ref, native in zip(refs, expected, strict=True):
        delivered = pool.fetch(ref)
        _compare(ref, delivered, native)
        for value in (*delivered[0].values(), delivered[1]):
            value.zero_()
        _compare(ref, pool.fetch(ref), native)


def test_finite_repeat_repacking_is_a_miss_not_another_rows_payload(tmp_path, tokenizer):
    stream, width = _stream(tmp_path, tokenizer, repeat=2)
    pool = build_rows(stream, width, _PAD, read=stream._read, budget=_ROOM)
    first, crossing, tail = _refs(stream, width)
    assert [s.occurrence.epoch for s in crossing.spans] == [0, 1]
    _compare(first, pool.fetch(first), stream.materialize(first, width, pad_id=_PAD, sealed=True))
    assert pool.fetch(crossing) is None and pool.fetch(tail) is None


def test_preparation_is_all_or_nothing_with_bounded_reads(tmp_path, tokenizer):
    stream, width = _stream(tmp_path, tokenizer)
    seen = []
    read = _read(stream, seen)
    assert build_rows(stream, width, _PAD, read=read, budget=0) is None and not seen
    # Real overlength rejection. No truncated prefix or partial pool survives.
    assert build_rows(stream, 1, _PAD, read=read, budget=_ROOM) is None and seen == [0]
    seen.clear()
    pool = build_rows(stream, width, _PAD, read=read, budget=_ROOM)
    assert seen == [0, 1, 2]
    assert build_rows(stream, width, _PAD, read=stream._read, budget=pool.size_bytes - 1) is None
    assert build_rows(stream, width, _PAD, read=stream._read, budget=pool.size_bytes).size_bytes == pool.size_bytes

    def interrupted(req, size):
        if req[0].index == 1:
            raise RuntimeError("host pressure")
        return read(req, size)

    seen.clear()
    with pytest.raises(RuntimeError, match="host pressure"):
        build_rows(stream, width, _PAD, read=interrupted, budget=_ROOM)
    assert seen == [0]


def test_preparation_rejects_corrupt_documents_or_native_seals(tmp_path, tokenizer, monkeypatch):
    stream, width = _stream(tmp_path, tokenizer)

    def changed(req, size):
        (item,) = stream._read(req, size)
        return [replace(item, business_id="other")]

    with pytest.raises(ValueError, match="document drift"):
        build_rows(stream, width, _PAD, read=changed, budget=_ROOM)
    materialize = Stream.materialize

    def changed_row(*args, **kwargs):
        output, labels, seal = materialize(*args, **kwargs)
        labels[-1] = 42
        return output, labels, seal

    monkeypatch.setattr(Stream, "materialize", changed_row)
    with pytest.raises(ValueError, match="seal drift"):
        build_rows(stream, width, _PAD, read=stream._read, budget=_ROOM)


def test_fetch_verifies_occurrence_and_independent_native_row(tmp_path, tokenizer):
    stream, width = _stream(tmp_path, tokenizer)
    pool = build_rows(stream, width, _PAD, read=stream._read, budget=_ROOM)
    ref = next(r for r in _refs(stream, width) if r.spans[0].occurrence.epoch == 1)
    span = ref.spans[0]
    for change in ({"snapshot": "foreign"}, {"stream_id": "other"}, {"ordinal": 1}, {"epoch": 2}):
        # Recompute a valid outer row ID for a forged document identity.
        spans = (span._replace(occurrence=span.occurrence._replace(**change)), *ref.spans[1:])
        forged = stream.reference(ref.row.row_id, spans, width, ref.row.loss_tokens, 0)
        with pytest.raises(ValueError, match="drift"):
            pool.fetch(forged)
    with pytest.raises(ValueError, match="illegal prepared span"):
        pool.fetch(ref._replace(spans=(span._replace(stop=span.stop - 1), *ref.spans[1:])))
    repeated = stream.reference(ref.row.row_id, (span, span), width, ref.row.loss_tokens, 0)
    with pytest.raises(ValueError, match="occurrence order drift"):
        pool.fetch(repeated)
    with pytest.raises(ValueError, match="packed row drift"):
        pool.fetch(ref._replace(row=replace(ref.row, segment_squares=0)))
    next(iter(pool._rows.values())).output["input"][0] += 1
    with pytest.raises(ValueError, match="seal drift"):
        pool.fetch(ref)


@pytest.mark.parametrize("drift", ["snapshot", "config"])
def test_prepared_hit_does_not_mask_live_drift(tmp_path, tokenizer, drift):
    stream, width = _stream(tmp_path, tokenizer)
    ref = _refs(stream, width)[0]
    pool = build_rows(stream, width, _PAD, read=stream._read, budget=_ROOM)
    if drift == "snapshot":
        Path(stream.config.local).write_text("{}\n")
    else:
        stream.config.local = "other.jsonl"
    with pytest.raises(ValueError, match="drift"):
        pool.fetch(ref)


def _offline(stream, width):
    native = encode_records(stream, width, max_bytes=_ROOM, max_pixels=0)
    return msgspec.msgpack.decode(msgspec.msgpack.encode(list(prepack(stream, width, _PAD, native))))


@pytest.mark.parametrize("rule", ["no_pack", "full_sample"])
def test_offline_rows_feed_streaming_and_preload_without_repacking(tmp_path, tokenizer, monkeypatch, rule):
    stream, width = _stream(tmp_path, tokenizer, rule)
    refs = _refs(stream, width)
    expected = [stream.materialize(ref, width, pad_id=_PAD, sealed=True) for ref in refs]
    stored = _offline(stream, width)
    assert [record["index"] for record in stored if "row" in record] == ([0, 1, 2] if rule == "no_pack" else [0, 2])
    seen = []

    def read(req, size):
        (occ,) = req
        seen.append(occ.index)
        process = partial(reuse_records, stream, [stored[occ.index]])
        return stream._read(req, size, admit=Admission(_ROOM, 0), process=process)

    def fetch(ref):
        records = [stored[s.occurrence.index] for s in ref.spans]
        return fetch_prepacked(stream, ref, width, _PAD, records)

    monkeypatch.setattr(grain_documents, "_document", lambda *a, **k: pytest.fail("encoded a stored document"))
    monkeypatch.setattr(Stream, "materialize", lambda *a, **k: pytest.fail("repacked an offline row"))
    pool = build_rows(stream, width, _PAD, read=read, budget=_ROOM, fetch=fetch)
    assert seen == [0, 1, 2]
    for ref, native in zip(refs, expected, strict=True):
        result = fetch(ref)
        _compare(ref, result, native)
        result[1].zero_()
        _compare(ref, fetch(ref), native)
        _compare(ref, pool.fetch(ref), native)


@pytest.mark.parametrize("live", [False, True])
def test_offline_prepack_streams_complete_prefix_before_exclusion(tmp_path, tokenizer, live):
    stream, width = _stream(tmp_path, tokenizer, count=8, reject=None if live else 3)
    records = list(encode_records(stream, width, max_bytes=_ROOM, max_pixels=0))
    if live:
        records[3]["live"] = True
    else:
        assert records[3]["reason"] == "invalid_messages"
    seen = []

    def source():
        for record in records:
            seen.append(record["index"])
            yield record

    prepared = prepack(stream, width, _PAD, source())
    first = next(prepared)
    assert seen == [0, 1, 2]
    assert "row" in first and "row" not in records[0]
    assert list(prepared) == records[1:]
    assert seen == list(range(len(records)))
    with pytest.raises(ValueError):
        list(prepack(stream, width, _PAD, records[:-1]))


def test_offline_changed_order_reuses_tokens_and_rebuilds_only_missed_rows(tmp_path, tokenizer, monkeypatch):
    stream, width = _stream(tmp_path, tokenizer)
    stored = _offline(stream, width)
    first = _refs(stream, width)[0]
    order = (0, 2)
    req = tuple(Occurrence(stream.source.digest, stream.sid, 1, i, index) for i, index in enumerate(order))
    probes = stream.probe(req, width)
    spans = tuple(
        span._replace(occurrence=probe.occurrence, digest=probe.digest)
        for span, probe in zip(first.spans, probes, strict=True)
    )
    changed = stream.reference(9, spans, width, first.row.loss_tokens, 0)
    assert fetch_prepacked(stream, changed, width, _PAD, [stored[i] for i in order]) is None
    assert fetch_prepacked(stream, first, width, _PAD + 1, stored[:2]) is None
    expected = stream.materialize(changed, width, pad_id=_PAD, sealed=True)
    monkeypatch.setattr(grain_documents, "_document", lambda *a, **k: pytest.fail("encoded a stored document"))

    def read(group, size):
        process = partial(reuse_records, stream, [stored[occ.index] for occ in group])
        return stream._read(group, size, process=process)

    _compare(changed, stream.materialize(changed, width, pad_id=_PAD, sealed=True, read=read), expected)
    built = []
    materialize = Stream.materialize

    def count(self, ref, *args, **kwargs):
        built.append(ref.spans[0].occurrence.index)
        return materialize(self, ref, *args, **kwargs)

    def fetch(ref):
        return fetch_prepacked(stream, ref, width, _PAD, [stored[s.occurrence.index] for s in ref.spans])

    stored[2].pop("row")
    monkeypatch.setattr(Stream, "materialize", count)
    assert len(build_rows(stream, width, _PAD, read=read, budget=_ROOM, fetch=fetch)) == 2
    assert built == [2]


@pytest.mark.parametrize("fault", ["index", "tokens", "span", "stored_span", "digest", "seal", "length", "label"])
def test_offline_row_rejects_content_and_wire_drift(tmp_path, tokenizer, fault):
    stream, width = _stream(tmp_path, tokenizer)
    stored = _offline(stream, width)
    ref = _refs(stream, width)[0]
    row = stored[0]["row"]
    if fault == "index":
        stored[1]["index"] = 0
    elif fault == "tokens":
        stored[1]["tokens"][0][0] += 1
    elif fault == "span":
        ref = ref._replace(spans=(ref.spans[0]._replace(stop=1), ref.spans[1]))
    elif fault == "stored_span":
        row["spans"][1][2] -= 1
    elif fault == "digest":
        ref = ref._replace(spans=(ref.spans[0], ref.spans[1]._replace(digest="bad")))
    elif fault == "seal":
        row["seal"] = "bad"
    elif fault == "length":
        row["data"]["positions"] = b""
    else:
        labels = row["data"]["labels"]
        row["data"]["labels"] = bytes([labels[0] ^ 1]) + labels[1:]
    error = "illegal prepared span" if fault == "span" else "drift|invalid prepacked"
    with pytest.raises(ValueError, match=error):
        fetch_prepacked(stream, ref, width, _PAD, stored[:2])
