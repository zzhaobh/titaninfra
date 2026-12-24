import json
import pickle
from pathlib import Path

import pytest

from titaninfra.config import StreamConfig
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
    from pydantic import ValidationError

    options = dict(local=str(tmp_path), remote="s3://bucket/a.jsonl", stream_id="x", tokenizer_name="test")
    with pytest.raises(ValidationError, match="JSONL requires local input"):
        StreamConfig(**options)
    config = StreamConfig.model_construct(**options)
    with pytest.raises(ValueError, match="local"):
        IndexedSource.from_stream(config)


def _png_image():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (80, 40), "red").save(buf, format="PNG")
    return buf.getvalue()


def _binary_messages_table(rows):
    import pyarrow as pa

    source = pa.struct([("type", pa.string()), ("data", pa.binary())])
    block = pa.struct([("type", pa.string()), ("text", pa.string()), ("source", source)])
    message = pa.struct([("role", pa.string()), ("content", pa.string()), ("blocks", pa.list_(block))])
    return pa.table({"chat": pa.array([row["chat"] for row in rows], type=pa.list_(message))})


def _multimodal_jsonl_row(data_type):
    import base64

    raw = base64.b64encode(_png_image()).decode("ascii")
    if data_type == "messages":
        messages = [
            {
                "role": "user",
                "blocks": [
                    {"type": "image", "source": {"type": "base64", "data": raw}},
                    {"type": "text", "text": "ask"},
                ],
            },
            {"role": "assistant", "content": "yes"},
        ]
        return {"chat": messages}
    return {"text_segments": ["q", "a"], "images": [raw], "image_positions": [1]}


@pytest.mark.parametrize("data_type", ["messages", "text"])
def test_jsonl_multimodal_rejected(tmp_path, data_type):
    import json

    from titaninfra.config import ResolutionPolicy
    from titaninfra.data.grain_sources import IndexedSource

    path = tmp_path / "multimodal.jsonl"
    path.write_text(json.dumps(_multimodal_jsonl_row(data_type)) + "\n")
    options = dict(data_type=data_type, pack_strategy="full_sample")
    if data_type == "messages":
        options["messages_key"] = "chat"
    with pytest.raises(ValueError, match=r"JSONL.*plain text.*Parquet.*Lance.*binary") as caught:
        IndexedSource.from_stream(
            StreamConfig(
                local=str(path),
                family="qwen3_5",
                resolution_policy=ResolutionPolicy(min_pixels=1),
                **options,
            )
        )
    message = str(caught.value)
    assert "images" in message and "media.media_bytes" in message


@pytest.mark.parametrize("data_type", ["messages", "text"])
def test_jsonl_row_media_rejected_before_decode(tmp_path, data_type):
    import json

    from titaninfra.config import ResolutionPolicy
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import IndexedSource

    path = tmp_path / "multimodal.jsonl"
    path.write_text(json.dumps(_multimodal_jsonl_row(data_type)) + "\n")
    source = IndexedSource(path)
    (row,) = source.take([0])
    assert row.source_format == "jsonl"
    config = StreamConfig(
        local=str(path),
        family="qwen3_5",
        data_type=data_type,
        messages_key="chat" if data_type == "messages" else "messages",
        pack_strategy="full_sample",
        resolution_policy=ResolutionPolicy(min_pixels=1),
    )
    with pytest.raises(ValueError, match="JSONL.*Parquet"):
        process_window([row], config, None, seq_len=64, epoch=0, start_ordinal=0)


@pytest.mark.parametrize("suffix", ["parquet", "lance"])
def test_binary_messages_multimodal_allowed(tmp_path, suffix):
    import lance
    import pyarrow.parquet as pq

    from titaninfra.config import ResolutionPolicy
    from titaninfra.data.grain_workers import Admission

    raw = _png_image()
    rows = [
        {
            "chat": [
                {"role": "user", "blocks": [{"type": "image", "source": {"type": "bytes", "data": raw}}]},
                {"role": "assistant", "content": "yes"},
            ]
        },
        {
            "chat": [
                {"role": "user", "blocks": [{"type": "text", "text": "ask"}]},
                {"role": "assistant", "content": "yes"},
            ]
        },
    ]
    table = _binary_messages_table(rows)
    path = tmp_path / f"chat.{suffix}"
    if suffix == "parquet":
        pq.write_table(table, path)
    else:
        lance.write_dataset(table, str(path))
    options = dict(
        family="inkling2_loop",
        data_type="messages",
        messages_key="chat",
        resolution_policy=ResolutionPolicy(min_pixels=1),
    )
    cfg = StreamConfig(local=str(path), **options)
    media, text = IndexedSource.from_stream(cfg).take([0, 1])
    assert media.data["chat"][0]["blocks"][0]["source"]["data"] == raw
    budget = Admission(1 << 20, 1 << 20)
    budget.check(media.data, cfg)
    # The charge is the decoded pixel grid of the image: one 40x40 block per
    # vision token for this family. The pre-charge the worker applies and the
    # real admission charge the same amount, so the ledger closes.
    from titaninfra.data.budget import image_charge_from_tokens
    from titaninfra.data.multimodal.image_processor import estimate_image_tokens

    tokens = estimate_image_tokens(40, 80, family="inkling2_loop")
    _, charged_pixels = image_charge_from_tokens(tokens, "inkling2_loop")
    assert budget.pixels == (1 << 20) - charged_pixels
    pixels_before = budget.pixels
    budget.check(text.data, cfg)
    assert budget.pixels == pixels_before
    for limits in [(1, 1 << 20), (1 << 20, 1)]:
        with pytest.raises(ValueError, match="budget"):
            Admission(*limits).check(media.data, cfg)
    # Binary message sources work for every multimodal family.
    for family in ("kimi_vl", "qwen3_5"):
        cfg = StreamConfig(local=str(path), **(options | dict(family=family)))
        media, text = IndexedSource.from_stream(cfg).take([0, 1])
        assert media.data["chat"][0]["blocks"][0]["source"]["data"] == raw
