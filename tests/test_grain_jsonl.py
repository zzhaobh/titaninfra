import json
import pickle
from pathlib import Path

import pytest

from titaninfra.config.data import StreamConfig
from titaninfra.data.grain_sources import IndexedSource


def test_jsonl_windows(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    a.write_bytes('{"text":"好","id":null}\r\n{"text":"b"}'.encode())
    data = {"extra": {"z": [False, 0.5, 2**70], "a": ""}, "text": "c"}
    raw = json.dumps(data).encode()
    b.write_bytes(raw)
    source = IndexedSource(tmp_path)
    restored = IndexedSource(tmp_path, manifest=source.manifest)
    assert restored.digest == source.digest and len(source) == 3
    rows = pickle.loads(pickle.dumps(source)).windows([[2, 0, 2, 1]])[0]
    assert [r.index for r in rows] == [2, 0, 2, 1]
    assert all(r.digest == source.digest for r in rows)
    assert [r.data for r in rows] == [data, {"text": "好", "id": None}, data, {"text": "b"}]
    assert json.dumps(rows[0].data).encode() == raw
    view = source.project(["text"])
    assert view.take([2], max_bytes=len(raw))[0].data == {"text": "c"}
    with pytest.raises(ValueError, match="budget"):
        view.windows([[2, 2]], max_bytes=2 * len(raw) - 1)[0]
    with pytest.raises(ValueError, match="budget"):
        view.take([0], max_bytes=float("nan"))
    with pytest.raises(ValueError, match="missing"):
        view.project(["unknown"])
    assert set(tmp_path.iterdir()) == {a, b}
    b.write_bytes(raw.replace(b'"c"', b'"d"'))
    with pytest.raises(ValueError, match="drift"):
        source[0]
    with pytest.raises(ValueError, match="manifest"):
        IndexedSource(tmp_path, manifest=source.manifest)


@pytest.mark.parametrize(
    "bad",
    [
        b" ",
        b"[]",
        b"{",
        b'{"x":"\xff"}',
        b'{"a":[{"b":1,"b":2}]}',
        b'{"x":NaN}',
        b'{"x":1e999}',
        b'{"x":1e-999}',
        b'{"x":0.1234567890123456789}',
        b'{"x":"\\ud800"}',
    ],
)
def test_strict_jsonl(tmp_path, bad):
    path = tmp_path / "bad.jsonl"
    path.write_bytes(b"{}\n" + bad + b"\n")
    with pytest.raises(ValueError, match=r"bad.jsonl.*line 2.*offset 3"):
        IndexedSource(path)


@pytest.mark.parametrize(("name", "kind"), [("pretrain", "text"), ("sft", "messages")])
@pytest.mark.parametrize("split", ["train", "eval"])
def test_aime(name, kind, split):
    root = Path(__file__).parent / "fixtures/datasets/aime" / name
    config = StreamConfig(local=str(root), split=split, stream_id="aime", tokenizer_name="test", data_type=kind)
    source = IndexedSource.from_stream(config)
    lines = (root / split / "aime.jsonl").read_bytes().splitlines()
    order = [len(lines) - 1, 0, 1, 0]
    assert len(source) == len(lines)
    assert [r.data for r in source.windows([order])[0]] == [json.loads(lines[i]) for i in order]


def test_jsonl_remote(tmp_path):
    config = StreamConfig(local=str(tmp_path), remote="s3://bucket/a.jsonl", stream_id="x", tokenizer_name="test")
    with pytest.raises(ValueError, match="local"):
        IndexedSource.from_stream(config)


@pytest.mark.parametrize("field", ["blocks", "content"])
def test_inkling_inline_messages(tmp_path, field):
    import base64
    import io
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from titaninfra.config.data import ResolutionPolicy, StreamConfig
    from titaninfra.data.grain_sources import IndexedSource
    from titaninfra.data.grain_workers import Admission

    buf = io.BytesIO()
    Image.new("RGB", (80, 40), "red").save(buf, format="PNG")
    image = dict(type="image", source=dict(type="base64", data=base64.b64encode(buf.getvalue()).decode()))
    rows = []
    for i, parts in enumerate(([image], [dict(type="text", text="ask")])):
        messages = [{"role": "user", field: parts}, dict(role="assistant", content="yes")]
        rows.append(dict(id=str(i), chat=json.dumps(messages), loss_config=dict(type_overrides=dict(text=0.5))))
    raw = tmp_path / "chat.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
    parquet = tmp_path / "chat.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    options = dict(
        family="inkling2_loop",
        data_type="messages",
        messages_key="chat",
        resolution_policy=ResolutionPolicy(min_pixels=1),
    )
    budgets = []
    for path in (raw, parquet):
        cfg = StreamConfig(local=str(path), **options)
        media, text = IndexedSource.from_stream(cfg).take([0, 1])
        assert [media.data, text.data] == rows
        budget = Admission(1 << 20, 1 << 20)
        budget.check(media.data, cfg)
        assert budget.pixels == (1 << 20) - 6400
        budgets.append((budget.remaining, budget.pixels))
        budget.check(text.data, cfg)
        assert budget.pixels == budgets[-1][1]
        for limits in [(1, 1 << 20), (1 << 20, 1)]:
            with pytest.raises(ValueError, match="budget"):
                Admission(*limits).check(media.data, cfg)
    assert budgets[0] == budgets[1]
    for other in (dict(family="kimi_vl"), dict(data_type="text", pack_strategy="full_sample")):
        with pytest.raises(ValueError, match="JSONL"):
            IndexedSource.from_stream(StreamConfig(local=str(raw), **(options | other)))
