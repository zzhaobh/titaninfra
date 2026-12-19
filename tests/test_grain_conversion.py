import json
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from titaninfra.data import grain_records as api
from titaninfra.data.grain_sources import IndexedSource

FORMATS = ("jsonl", "parquet", "lance")


@pytest.mark.parametrize("src", FORMATS)
@pytest.mark.parametrize("dst", FORMATS)
def test_native(tmp_path, src, dst):
    data = [{"text": t, "id": i} for i, t in [(1, "好\n"), (2, "b"), (2, "b")]]
    root = tmp_path / "source"
    root.mkdir()
    path = root / f"x.{src}"
    if src == "jsonl":
        path.write_text("".join(json.dumps(row) + "\n" for row in data))
    elif src == "parquet":
        pq.write_table(pa.Table.from_pylist(data), path)
    else:
        lance.write_dataset(pa.Table.from_pylist(data), str(path))
    origin = api.read(path, stream_id="train")
    target = tmp_path / f"out.{dst}"
    m = api.convert(path, target, src, dst, stream_id="train", batch_size=2)
    assert m.count == m.accepted == m.written == m.read_back == 3 and m.excluded == m.pending == 0
    assert [r.data for r in IndexedSource(m.data_path).take([2, 0, 2])] == [data[2], data[0], data[2]]
    assert api.read(target).take([2, 0, 2]) == origin.take([2, 0, 2])
    report = api.inspect(target, baseline=origin)
    assert report.same_identity and report.same_content and report.digest == api.inspect(origin).digest == m.digest
    assert not api.inspect(m.data_path, baseline=origin).same_identity


def test_chain(tmp_path):
    root = tmp_path / "raw"
    (root / "train").mkdir(parents=True)
    data = [
        {"z": {"b": True, "a": 2**90}, "source_id": "own", "ordinal": 23, "id": None},
        {"ordinal": 22, "z": [1, 1.0, False, None, ""]},
        {},
    ]
    (root / "train/x.jsonl").write_text("".join(json.dumps(row) + "\n" for row in data))
    original = api.read(root, split="train", stream_id="x")
    prev = tmp_path / "first"
    api.write(original, prev, "parquet", batch_size=1)
    for fmt in ("lance", "jsonl"):
        out = tmp_path / f"next.{fmt}"
        m = api.convert(prev, out)
        assert api.inspect(out, baseline=original).same_identity
        assert api.read(out)[0].split == "train"
        prev = out
    assert [json.loads(line) for line in m.data_path.read_bytes().splitlines()] == data


def test_labels(tmp_path):
    raw = tmp_path / "raw.jsonl"
    payload = {"name": 1, "tokenization": [False, None], "text": "好"}
    raw.write_text(json.dumps(payload))
    a, b, c = [tmp_path / f"out.{fmt}" for fmt in FORMATS[1:] + FORMATS[:1]]
    token = {"name": "Qwen/Qwen3-8B"}
    rows = api.read(raw, name="raw", tokenization=token)
    m = api.write(rows, a, name="first")
    assert (m.name, m.tokenization) == ("first", token)
    path = a / "manifest.json"
    obj = json.loads(path.read_text())
    obj.update(name="手改", tokenization={"name": "new"})
    path.write_text(json.dumps(obj, indent=2))
    n = api.convert(a, b)
    assert n.name == "手改" and n.tokenization == {"name": "new"}
    api.convert(b, c, tokenization=token)
    view = api.read(c)
    assert view.name == "手改" and view.tokenization == token
    assert view[0].payload == payload and view[0] == rows[0]
    report = api.inspect(view, baseline=rows, name="preview")
    assert report.name == "preview" and report.tokenization == token
    assert report.same_identity and report.same_content and report.digest == m.digest == n.digest
    obj["count"] += 1
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="checksum"):
        api.read(a)


def test_labels_legacy(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text('{"name":"own"}')
    dst = tmp_path / "out.jsonl"
    api.convert(raw, dst)
    path = dst / "manifest.json"
    obj = json.loads(path.read_text())
    assert "name" not in obj and "tokenization" not in obj
    assert api.inspect(dst).tokenization is None and api.read(dst).name is None
    obj["tokenization"] = {"name": 3}
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="tokenization"):
        api.read(dst)


@pytest.mark.parametrize("bad", [{"name": 1}, {"name": " "}, {"tokenization": False}, {"tokenization": {"name": "x", "fingerprint": "y"}}])
def test_labels_invalid(tmp_path, bad):
    raw = tmp_path / "raw.jsonl"
    raw.write_text('{}')
    with pytest.raises(ValueError, match="name|tokenization"):
        api.read(raw, **bad)


def test_media(tmp_path):
    p = tmp_path / "x.parquet"
    pq.write_table(pa.table({"images": [[b"\xff", b"a", b"\x00"]], "tags": [["YQ==", "bytes"]]}), p)
    origin = api.read(p)
    for fmt in ("jsonl", "lance", "parquet"):
        out = tmp_path / f"img.{fmt}"
        api.convert(p, out)
        assert api.read(out)[0] == origin[0]
        p = out


@pytest.mark.parametrize("kind", ["manifest", "data"])
def test_corruption(tmp_path, kind):
    p = tmp_path / "src.jsonl"
    p.write_text('{"text":"a"}\n')
    out = tmp_path / "out.jsonl"
    m = api.convert(p, out)
    opened = api.read(out)
    if kind == "manifest":
        path = out / "manifest.json"
        obj = json.loads(path.read_text())
        obj["source_id"] = "f" * 64
        path.write_text(json.dumps(obj))
    else:
        m.data_path.write_text('{"text":"b"}\n')
    with pytest.raises(ValueError):
        api.read(out)
    with pytest.raises(ValueError):
        opened[0]


def test_protection(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    p = root / "x.jsonl"
    p.write_text('{"text":"x"}')
    view = api.read(root)
    with pytest.raises(ValueError):
        api.write(view, root / "out.jsonl")
    with pytest.raises(FileExistsError):
        api.write(view, p)
    with pytest.raises(ValueError):
        api.write(view, tmp_path / "a.jsonl", "parquet")
    with pytest.raises(TypeError):
        api.write([view[0]], tmp_path / "a.jsonl")
    p.write_text('{"image_refs":["a.png"]}')
    with pytest.raises(ValueError, match="drift"):
        api.write(view, tmp_path / "a.jsonl")
    with pytest.raises(ValueError, match="image_refs"):
        api.convert(p, tmp_path / "b.jsonl")
    assert list(tmp_path.iterdir()) == [root]


@pytest.mark.parametrize("kind", ["sft", "pretrain"])
def test_aime(tmp_path, kind):
    src = Path(__file__).parent / "fixtures/datasets/aime" / kind
    m = api.convert(src, tmp_path / "a.parquet", split="eval")
    assert IndexedSource(m.data_path)[0].data == api.read(src, split="eval")[0].payload


def test_incomplete_and_missing_manifest(tmp_path):
    from dataclasses import replace

    p = tmp_path / "input.jsonl"
    p.write_text('{"text":"x","extra":1}')
    src = api.read(p)
    with pytest.raises(ValueError):
        api.write(replace(src, _source=src._source.project(["text"])), tmp_path / "partial.jsonl")
    target = tmp_path / "full.jsonl"
    api.write(src, target)
    (target / "manifest.json").unlink()
    with pytest.raises(ValueError):
        api.read(target)


def test_race(tmp_path, monkeypatch):
    p = tmp_path / "input.jsonl"
    p.write_text('{"text":"x"}')
    target = tmp_path / "out.jsonl"
    install = api.bundle.install

    def race(stage, dst):
        target.mkdir()
        install(stage, dst)

    monkeypatch.setattr(api.bundle, "install", race)
    with pytest.raises(FileExistsError):
        api.convert(p, target)
    assert not list(target.iterdir()) and set(tmp_path.iterdir()) == {p, target}


def test_wrong_output(tmp_path, monkeypatch):
    p = tmp_path / "input.jsonl"
    p.write_text('{"text":"x"}')

    def corrupt(batches, path, *args):
        path.write_text('{"text":"y"}')
        return 1

    monkeypatch.setattr(api.bundle, "emit", corrupt)
    with pytest.raises(ValueError):
        api.convert(p, tmp_path / "out.jsonl")
    assert list(tmp_path.iterdir()) == [p]
