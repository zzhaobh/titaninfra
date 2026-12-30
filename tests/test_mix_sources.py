"""Real indexed sources and one global update, with CPU placement at several DP sizes."""

import json
from collections import Counter
from types import SimpleNamespace

import lance
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from titaninfra.config import StreamConfig
from titaninfra.data.elastic_plan import place_rows
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_packing import Stream
from titaninfra.data.grain_plan import Planner
from titaninfra.data.grain_sources import IndexedSource

WIDTH = 32768 + 4096


class Characters:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(ord, text))


def _source(root, name, count, length, shards, weight):
    rows = [dict(id=f"{name}-{i}", text=f"{name}-{i}".ljust(length + 1, "x")) for i in range(count)]
    path = root / name
    if name == "rare":
        path = path.with_suffix(".lance")
        dataset = lance.write_dataset(pa.Table.from_pylist(rows), path)
        assert len(list(dataset.get_fragments())) == shards
    else:
        path.mkdir()
        for i in range(shards):
            part = rows[i * count // shards : (i + 1) * count // shards]
            if name == "common":
                (path / f"{i:03}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in part))
            else:
                pq.write_table(pa.Table.from_pylist(part), path / f"{i:03}.parquet")
    cfg = StreamConfig(
        local=str(path),
        stream_id=name,
        tokenizer_name="test",
        add_bos_eos=False,
        pack_strategy="no_pack",
        proportion=weight,
    )
    source = IndexedSource.from_stream(cfg)
    assert len(source) == count
    if name != "rare":
        assert len(source.manifest["files"]) == shards
    assert [row.data for row in source.take(list(range(count)))] == rows
    return Stream(cfg, source, Characters(), "characters"), rows


@pytest.mark.parametrize("shards", [1, 3, 128])
def test_shared_source_skew(tmp_path, shards):
    cases = [
        _source(tmp_path, "common", 1000, 128, shards, 0.90),
        _source(tmp_path, "medium", 10, 256, 2, 0.09),
        _source(tmp_path, "rare", 1, 32768, 1, 0.01),
    ]
    streams = [stream for stream, _ in cases]
    originals = {stream.sid: rows for stream, rows in cases}
    # The first tie goes to common. After medium and n common rows the
    # common/rare deficits in units of 128/100 are 180-10n and 2+n.
    # Rare wins at n=17. Its whole row then makes common catch up.
    order = ["common", "medium"] + ["common"] * 16 + ["rare"] + ["common"] * 13
    options = dict(seq_len=WIDTH, target=WIDTH, steps=1, seed=97, shuffle=True, mix_unit="input_tokens")
    planner = Planner(streams, **options)
    snapshot = json.loads(json.dumps(planner.snapshot()))
    plan = planner.plan()
    refs = planner.refs
    assert [row.stream_id for row in plan.rows] == order
    assert tuple(ref.row for ref in refs) == plan.rows
    seen = set()
    consumed = Counter()
    for ref in refs:
        sid = ref.row.stream_id
        stream = planner.streams[sid]
        (span,) = ref.spans
        occurrence = span.occurrence
        assert occurrence[:4] == (stream.source.digest, sid, 0, consumed[sid])
        consumed[sid] += 1
        raw = originals[sid][occurrence.index]
        assert raw["id"] not in seen
        seen.add(raw["id"])
        tokens = list(map(ord, raw["text"]))
        assert (span.start, span.stop) == (0, len(tokens))
        x, y = stream.materialize(ref, WIDTH, pad_id=0)
        n = len(tokens) - 1
        pad = WIDTH - n
        assert x["input"].tolist() == tokens[:-1] + [0] * pad
        assert x["padding_mask"].tolist() == [False] * n + [True] * pad
        assert y.tolist() == tokens[1:] + [-100] * pad
        assert ref.row.input_tokens == ref.row.loss_tokens == n
    assert plan.global_input_tokens == plan.global_loss_tokens == WIDTH
    planner.ack(plan)
    assert planner.state["consumed"] == {"common": 30 * 128, "medium": 256, "rare": 32768}
    assert planner.plan() is None

    for dp in (1, 2, 8, 64):
        restored = Planner(streams, snapshot=snapshot, **options)
        step = restored.plan()
        assert step == plan and restored.refs == refs
        grid = place_rows(step, dp=dp)
        slots = [slot for rank in grid for (slot,) in rank]
        assert len(grid) == dp and all(len(rank) == max(1, len(order) // dp) for rank in grid)
        assert sorted(i for i in slots if i is not None) == list(range(len(order)))
        assert slots.count(None) == (32 if dp == 64 else 0)
        if None in slots:
            # Use the loader's actual empty-slot constructor without starting a process group.
            empty, labels = GrainLoader._dummy(SimpleNamespace(size=WIDTH, cfg=SimpleNamespace(pad_id=0)))
            assert labels.shape == (WIDTH,) and labels.eq(-100).all()
            assert empty["padding_mask"].all() and empty["positions"].eq(-1).all()
            assert not empty["input"].any()
