"""Offline Grain records preserve physical identity and the native draw semantics."""

import json
from dataclasses import replace
from functools import partial

import msgspec
import pytest
import torch

from tests.test_grain_plan import stream as text_stream
from tests.test_grain_unified_mix import ASSETS
from titaninfra.config import StreamConfig
from titaninfra.data import grain_documents
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_packing import Span, Stream
from titaninfra.data.grain_preparation import encode_records, reuse_records
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.data.grain_workers import Admission
from titaninfra.engine.grain import Processor

_LIMIT = 1 << 20
_WIDTH = 128


def _records(stream, width):
    rows = list(encode_records(stream, width, max_bytes=_LIMIT, max_pixels=_LIMIT))
    assert [r["index"] for r in rows] == list(range(len(stream.source)))
    return msgspec.msgpack.decode(msgspec.msgpack.encode(rows))


def _draw(stream, indices, *, epoch=0, start=0):
    return tuple(Occurrence(stream.source.digest, stream.sid, epoch, i, j) for i, j in enumerate(indices, start))


def _read(stream, records, request, width, *, budget=_LIMIT):
    selected = [records[occ.index] for occ in request]
    return stream._read(
        request, width, admit=Admission(budget, _LIMIT), process=partial(reuse_records, stream, selected)
    )


def _no_encode(*args, **kwargs):
    pytest.fail("training re-encoded a deterministic prepared record")


@pytest.mark.parametrize("strategy", ["hard_truncate", "sentence_boundary", "no_pack"])
def test_rebinds_shuffled_text_and_repeated_ids_without_reencoding(tmp_path, monkeypatch, strategy):
    options = {"sentence_end_tokens": ["."]} if strategy == "sentence_boundary" else {}
    stream = text_stream(
        tmp_path, ["ab.cd.efg", "", "x", "different"], ids=[7, 8, 9, 7], pack_strategy=strategy, **options
    )
    records = _records(stream, 4)
    assert records[1]["reason"] == "empty" and records[1]["tokens"] is None
    # Keep the complete physical document. The current packer owns cuts.
    assert len(records[0]["tokens"]) == 9
    request = _draw(stream, [3, 1, 0, 3, 2], epoch=5, start=17)
    expected = stream._read(request, 4)
    probes = stream.probe(request, 4)
    monkeypatch.setattr(grain_documents, "_document", _no_encode)
    actual = _read(stream, records, request, 4)
    assert actual == expected
    assert actual[0].document == actual[3].document and actual[0].digest != actual[3].digest
    assert all(type(token) is tuple for result in actual for token in result.document or [])
    assert stream.probe(request, 4, read=partial(_read, stream, records)) == probes


def _chat(path, *, replay=False):
    with path.open("w") as output:
        for i, length in enumerate((1, 2, _WIDTH * 2)):
            sample = dict(
                sample_id=f"id-{i}",
                messages=[
                    dict(role="user", blocks=[dict(type="text", text=f"question {i}")]),
                    dict(role="assistant", blocks=[dict(type="text", text=" answer" * length)], weight=0.5),
                ],
            )
            if replay:
                sample["rl_replay"] = "not json"
            output.write(json.dumps(sample) + "\n")
    cfg = StreamConfig(
        local=str(path),
        stream_id="chat",
        data_type="messages",
        tokenizer_name="qwen3",
        family="qwen3",
        sft_mask_mode="manual",
        pack_strategy="full_sample",
    )
    return Stream(cfg, IndexedSource.from_stream(cfg), Processor(str(ASSETS), True)(), "assets")


def test_native_sft_packing_preserves_boundaries_weights_and_exclusion(tmp_path, monkeypatch):
    stream = _chat(tmp_path / "messages.jsonl")
    records = _records(stream, _WIDTH)
    assert [r["business_id"] for r in records] == ["id-0", "id-1", "id-2"]
    assert records[2]["reason"] == "overlength" and records[2]["tokens"] is None
    request = _draw(stream, [1, 0, 2], epoch=3, start=9)
    probes = stream.probe(request, _WIDTH)
    a, b, _ = probes
    spans = tuple(Span(p.occurrence, p.digest, 0, p.length) for p in (a, b))
    ref = stream.reference(14, spans, _WIDTH, a.labels + b.labels - a.first, 0)
    expected = stream.materialize(ref, _WIDTH, pad_id=0, sealed=True)
    monkeypatch.setattr(grain_documents, "_document", _no_encode)
    read = partial(_read, stream, records)
    assert stream.probe(request, _WIDTH, read=read) == probes
    actual = stream.materialize(ref, _WIDTH, pad_id=0, sealed=True, read=read)
    assert actual[2] == expected[2]
    torch.testing.assert_close(actual[:2], expected[:2], rtol=0, atol=0)
    assert int(actual[0]["positions"].eq(0).sum()) == 2
    assert actual[0]["loss_weights"].eq(0.5).any()


def test_tool_replay_reenters_native_validation(tmp_path, monkeypatch):
    stream = _chat(tmp_path / "replay.jsonl", replay=True)
    records = _records(stream, _WIDTH)
    request = _draw(stream, [0], epoch=1)
    expected = stream._read(request, _WIDTH)
    assert records[0]["live"] is True and expected[0].reason is not None
    document = grain_documents._document
    calls = []

    def observe(*args, **kwargs):
        calls.append(1)
        return document(*args, **kwargs)

    monkeypatch.setattr(grain_documents, "_document", observe)
    assert _read(stream, records, request, _WIDTH) == expected
    assert len(calls) == 1


def test_prepared_record_faults_cannot_replace_the_live_projection(tmp_path):
    stream = text_stream(tmp_path, ["first", "second"])
    records = _records(stream, 8)
    rows = stream.source.take([0])
    reuse = partial(
        reuse_records, stream, config=stream.config, tokenizer=stream.tokenizer, seq_len=8, epoch=4, start_ordinal=12
    )
    for bad in (
        {"snapshot": "other"},
        {"stream_id": "other"},
        {"index": False},
        {"index": 1},
        {"business_id": "changed"},
        {"seq_len": 9},
        {"live": True},
        {"reason": "empty"},
        {"digest": "0" * 64},
        {"tokens": [[7, 7]]},
        {"tokens": [[7]]},
        {"media": {}},
    ):
        with pytest.raises(ValueError, match="prepared"):
            reuse([records[0] | bad], rows)
    with pytest.raises(ValueError, match="window"):
        reuse([], rows)
    with pytest.raises(ValueError, match="projection"):
        reuse(records[:1], [replace(rows[0], data={"id": 0})])
    with pytest.raises(ValueError, match="prepared"):
        reuse(records[:1], [replace(rows[0], data={"id": 1, "text": "first"})])


def test_source_and_admission_guards_run_before_reuse(tmp_path):
    path = tmp_path / "messages.jsonl"
    stream = _chat(path)
    request = _draw(stream, [0])
    with pytest.raises(ValueError, match="budget"):
        list(encode_records(stream, _WIDTH, max_bytes=1, max_pixels=_LIMIT))
    records = _records(stream, _WIDTH)
    with pytest.raises(ValueError, match="budget"):
        _read(stream, records, request, _WIDTH, budget=1)
    path.write_bytes(path.read_bytes().replace(b"question", b"modified"))
    with pytest.raises(ValueError, match="drift"):
        _read(stream, records, request, _WIDTH)
