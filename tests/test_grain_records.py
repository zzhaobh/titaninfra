import json
from dataclasses import replace
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from titaninfra.data.grain_sources import IndexedSource


def test_native_imports(tmp_path):
    data = [{"text": x, "id": 1, "unknown": {"z": True, "a": [1.5]}} for x in ("好\n", "b", "b")]
    table = pa.Table.from_pylist(data)
    root = tmp_path / "train"
    root.mkdir()
    for i in (1, 0):
        (root / f"{i}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in (data[1:] if i else data[:1])))
    parquet = tmp_path / "x.parquet"
    pq.write_table(table, parquet, row_group_size=1)
    ds = tmp_path / "x.lance"
    lance.write_dataset(table, str(ds))
    from titaninfra.data.grain_records import inspect, read

    source = read(tmp_path, "jsonl", split="train", stream_id="x")
    rows = source.take([2, 0, 2, 1])
    assert [r.ordinal for r in rows] == [2, 0, 2, 1]
    assert all(r.stream_id == "x" and r.split == "train" for r in rows)
    assert [r.payload for r in source] == data
    assert rows[0].digest != rows[-1].digest
    report = inspect(source, baseline=source, batch_size=1)
    assert report.count == 3 and report.same_content and report.same_identity
    for path in (parquet, ds):
        other = read(path, path.suffix[1:])
        assert other[0].source_id != source[0].source_id
        result = inspect(other, baseline=source)
        assert result.same_content and not result.same_identity
        assert result.content_digest == report.content_digest and result.digest != report.digest
        assert (result.ordinal, result.field) == (0, "source_id")
    with pytest.raises(ValueError, match="format"):
        read(parquet, "lance")
    with pytest.raises(ValueError, match="budget"):
        source.take([0], max_bytes=1)
    (root / "0.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="drift"):
        inspect(source)


def test_typed_payload(tmp_path):
    from titaninfra.data.grain_records import read

    p = tmp_path / "images.parquet"
    images = [b"\x00", b"\xff"]
    pq.write_table(pa.table({"images": [images]}), p)
    row = read(p)[0]
    assert row.payload == {"images": images}
    values = [True, 1, 1.0, 0.0, -0.0, b"a", "a", {"bytes": "61"}, {"a": 1, "b": 2}, {"b": 2, "a": 1}, None, [], 2**100]
    assert len({replace(row, payload={"v": v}).content_digest for v in values}) == len(values)
    for value in [float("nan"), float("inf"), (1,), {1: "x"}]:
        with pytest.raises(ValueError, match="ordinal 0.*v"):
            _ = replace(row, payload={"v": value}).digest


@pytest.mark.parametrize(("tail", "field"), [([], "count"), ([{}], "id"), ([{"id": None, "m": ["private"]}], "m")])
def test_first_difference(tmp_path, tail, field):
    from titaninfra.data.grain_records import inspect

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for p, rest in [(a, [{"id": None, "m": ["original"]}]), (b, tail)]:
        p.write_text("".join(json.dumps(x) + "\n" for x in [{"id": 2**90}, *rest]))
    r = inspect(b, baseline=a)
    assert not r.same_content and not r.same_identity and r.ordinal == 1 and field in r.field
    assert "private" not in repr(r) and "original" not in repr(r)


def test_order_and_bounds(tmp_path, monkeypatch):
    from titaninfra.data.grain_records import inspect, read

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    lines = [json.dumps({"x": i}) + "\n" for i in range(7)]
    a.write_text("".join(lines))
    b.write_text("".join(reversed(lines)))
    called = []
    take = IndexedSource.take

    def observe(self, indices, **kwargs):
        called.append(len(indices))
        return take(self, indices, **kwargs)

    monkeypatch.setattr(IndexedSource, "take", observe)
    r = inspect(a, baseline=b, batch_size=2)
    assert not r.same_content and r.ordinal == 0 and max(called) <= 2 and sum(called) == 14
    with pytest.raises(ValueError):
        inspect(a, batch_size=0)
    assert not inspect(read(a, stream_id="s"), baseline=read(a, stream_id="t")).same_identity


@pytest.mark.parametrize("kind", ["pretrain", "sft"])
@pytest.mark.parametrize("split", ["train", "eval"])
def test_aime(kind, split):
    from titaninfra.data.grain_records import inspect, read

    root = Path(__file__).parent / "fixtures/datasets/aime" / kind
    view = read(root, split=split)
    expected = [json.loads(line) for line in (root / split / "aime.jsonl").read_bytes().splitlines()]
    assert [r.payload for r in view] == expected
    assert inspect(view).count == len(expected)
