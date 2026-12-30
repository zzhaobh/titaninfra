"""Check the same live row and projected identity against both prepared representations."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from tests.test_grain_prepared_rows import _PAD, _ROOM, _compare, _offline, _refs, _stream
from tests.test_grain_prepared_rows import tokenizer as tokenizer
from titaninfra.data import grain_documents
from titaninfra.data.grain_materialization import build_rows, fetch_prepacked
from titaninfra.data.grain_preparation import reuse_records
from titaninfra.data.grain_sources import IndexedSource


def test_live_row_counts_shift_only_once_across_documents(tmp_path, tokenizer, monkeypatch):
    stream, width = _stream(tmp_path, tokenizer, count=2)
    encode = grain_documents._document

    def supervised_start(*args, **kwargs):
        # Ordinary chat templates mask both document starts, hiding an extra shift.
        tokens = list(encode(*args, **kwargs))
        first = tokens[0][0]
        tokens[0] = first, first, 1.0
        return tokens

    monkeypatch.setattr(grain_documents, "_document", supervised_start)
    ref = next(r for r in _refs(stream, width) if r.spans[0].occurrence.epoch == 1)
    native = stream.materialize(ref, width, pad_id=_PAD, sealed=True)
    pool = build_rows(stream, width, _PAD, read=stream._read, budget=_ROOM)
    stored = _offline(stream, width)
    supervised = sum(t[1] != -100 for record in stored for t in record["tokens"])
    assert len(ref.spans) == 2
    assert ref.row.loss_tokens == native[1].ne(-100).sum().item() == supervised - 1

    def offline(draw):
        return fetch_prepacked(stream, draw, width, _PAD, stored)

    first, second = ref.spans
    stale = first._replace(occurrence=first.occurrence._replace(epoch=0))
    for fetch in (pool.fetch, offline):
        _compare(ref, fetch(ref), native)
        for wrong in (supervised, supervised - 2):
            with pytest.raises(ValueError, match="packed row drift"):
                fetch(stream.reference(3, ref.spans, width, wrong, 0))
        with pytest.raises(ValueError, match="native content drift"):
            fetch(stream.reference(3, (stale, second), width, supervised - 1, 0))
        with pytest.raises(ValueError, match="illegal prepared span"):
            fetch(ref._replace(spans=(first, second._replace(start=False))))


def test_both_processors_require_exact_projected_id_type(tmp_path, tokenizer):
    stream, width = _stream(tmp_path, tokenizer, count=1)
    source = json.loads(Path(stream.config.local).read_text())
    path = tmp_path / "integer.jsonl"
    path.write_text(json.dumps(dict(source, id=1)) + "\n")
    config = stream.config.model_copy(update={"local": str(path)})
    stream = replace(stream, config=config, source=IndexedSource.from_stream(config))
    pool = build_rows(stream, width, _PAD, read=stream._read, budget=_ROOM)
    offline = partial(reuse_records, stream, _offline(stream, width))
    (row,) = stream.source.take([0])
    changed = replace(row, data=dict(row.data, id=True))
    kwargs = dict(seq_len=width, epoch=0, start_ordinal=0)
    for process in (pool.process, offline):
        assert process([row], config, tokenizer, **kwargs)[0].business_id == 1
        with pytest.raises(ValueError, match="business ID drift"):
            process([changed], config, tokenizer, **kwargs)
