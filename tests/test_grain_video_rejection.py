"""Grain has no video training path. Never drop video when projecting or collating."""

import json
from contextlib import closing

import lance
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from tests.test_grain_loader import build, config
from titaninfra.config import StreamConfig
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_sources import IndexedSource, RawRow
from titaninfra.data.grain_workers import Admission
from titaninfra.data.multimodal.mm_collate import MMCollator


@pytest.mark.parametrize("fmt", ["parquet", "lance", "jsonl"])
@pytest.mark.parametrize("column", ["video", "videos", "video_refs", "video_positions"])
def test_training_and_projection_cannot_drop_a_video_column(tmp_path, fmt, column):
    path = tmp_path / f"train.{fmt}"
    rows = [
        {"text": "hello", column: value}
        for value in (None, [], [0] if column == "video_positions" else ["clip.mp4"])
    ]
    if fmt == "jsonl":
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        write = pq.write_table if fmt == "parquet" else lance.write_dataset
        write(pa.Table.from_pylist(rows), path)
    stream = StreamConfig(local=str(path), tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack")
    view = IndexedSource(path).project(["text"])
    assert [r.data for r in view.take([1, 0])] == [{"text": "hello"}] * 2
    with pytest.raises(ValueError, match="unsupported video"):
        view.take([2])
    with pytest.raises(ValueError, match="unsupported video"):
        with closing(build(config(stream, validation=True, steps=None))) as loader:
            list(loader)


@pytest.mark.parametrize("json_messages", [False, True])
@pytest.mark.parametrize("block", [
    {"type": "video", "source": {"type": "base64", "data": "AAAA"}},
    {"type": "video_url", "video_url": {"url": "clip.mp4"}},
    {"type": "input_video", "source": {"type": "url", "url": "clip.mp4"}},
    {"type": "image", "source": {"media_type": "video/mp4", "data": "AAAA"}},
])
def test_message_video_rejected_before_processing(tmp_path, json_messages, block):
    path = tmp_path / "mixed.parquet"
    messages = [{"role": "user", "content": [{"type": "text", "text": "hello"}, block]}]
    pq.write_table(pa.Table.from_pylist([{"chat": json.dumps(messages) if json_messages else messages}]), path)
    stream = StreamConfig(
        local=str(path), data_type="messages", messages_key="chat", family="qwen3_5",
        resolution_policy={"min_pixels": 1024}, pack_strategy="full_sample",
    )
    row = IndexedSource.from_stream(stream)[0]
    with pytest.raises(ValueError, match="unsupported video"):
        Admission(1 << 20, 4096).check(row.data, stream)
    with pytest.raises(ValueError, match="unsupported video"):
        process_window([row], stream, None, seq_len=64, epoch=0, start_ordinal=0)


@pytest.mark.parametrize("policy", [None, {"min_pixels": 1024}])
def test_unreadable_image_does_not_hide_a_later_video(policy):
    stream = StreamConfig(
        local="fixture", data_type="messages", family="qwen3_5", resolution_policy=policy, pack_strategy="full_sample",
    )
    blocks = [
        {"type": "image_url", "image_url": "image.png"},
        {"type": "video", "source": {"type": "bytes", "data": b"clip"}},
    ]
    row = RawRow("origin", 0, {"messages": [{"role": "user", "blocks": blocks}]})
    with pytest.raises(ValueError, match="unsupported video"):
        Admission(1 << 20, 4096).check(row.data, stream)
    with pytest.raises(ValueError, match="unsupported video"):
        process_window([row], stream, None, seq_len=64, epoch=0, start_ordinal=0)


def test_interleaved_video_is_not_decoded_as_an_image(tmp_path):
    path = tmp_path / "clips.parquet"
    row = dict(
        metadata={"mml_text": "q[IMG_0]a"}, image_sizes=[[32, 32]],
        media=[{"media_type": "video/mp4", "media_bytes": b"clip"}],
    )
    pq.write_table(pa.Table.from_pylist([row]), path)
    stream = StreamConfig(
        local=str(path), family="qwen3_5", resolution_policy={"min_pixels": 1024}, pack_strategy="full_sample",
    )
    with pytest.raises(ValueError, match="unsupported video"):
        process_window([IndexedSource.from_stream(stream)[0]], stream, None, seq_len=64, epoch=0, start_ordinal=0)


def test_empty_video_columns_preserve_real_image_batches(tmp_path):
    from tests.test_grain_interleaved_budget import _config, _consume, _open

    cfg, tokenizer = _config(tmp_path, mixed=False)
    path = cfg.streams[0].local
    table = pq.read_table(path)
    slots = pa.array([None, [], [], None], type=pa.list_(pa.binary()))
    pq.write_table(table.append_column("videos", slots), path)
    with _open(cfg, tokenizer) as loader:
        # Checks shifted labels, image order, patches, positions and real commit.
        _consume(loader, tokenizer)


def test_unrelated_video_metadata_preserves_text_training(tmp_path):
    path = tmp_path / "text.parquet"
    row = {"text": "video!", "video_id": 12, "metadata": {"video": "source.mp4"}, "video_duration": 3}
    pq.write_table(pa.Table.from_pylist([row]), path)
    stream = StreamConfig(local=str(path), tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack")
    assert IndexedSource.from_stream(stream).project(["text"])[0].data == {"text": "video!"}
    loader = build(config(stream, validation=True, steps=None))
    try:
        batch = next(iter(loader))
        assert batch.input.tolist() == list(map(ord, "video"))
        assert batch.labels.tolist() == list(map(ord, "ideo!"))
    finally:
        loader.close()


class _Tokenizer:
    def get_vocab(self):
        return {"<|vision_start|>": 3, "<|image_pad|>": 4, "<|vision_end|>": 5, "<|video_pad|>": 6}


@pytest.mark.parametrize("payload", [
    {"pixel_values_videos": torch.zeros(2, 8)},
    {"grid_thw_videos": torch.tensor([[1, 2, 2]])},
    {"video_grid_thw": [(1, 2, 2)]},
    {"videos": [b"clip"]},
    {"input": torch.tensor([6, 6])},
    {"input": torch.tensor([4, 4]), "pixel_values": torch.ones(8, 8), "grid_thw": [(2, 2, 2)]},
])
def test_collator_rejects_video_in_any_row_without_mrope(payload):
    collate = MMCollator(
        _Tokenizer(), num_tokens_per_microbatch=4, max_context_length=2, pad_id=0, build_mrope_positions=False,
    )
    tokens = torch.tensor([1, 2])
    with pytest.raises(ValueError, match="unsupported video"):
        collate([({"input": tokens}, tokens), ({"input": tokens, **payload}, tokens)])


def test_empty_video_slots_and_shared_media_token_keep_the_image():
    class Shared:
        def get_vocab(self):
            return {"<|media_start|>": 3, "<|media_pad|>": 4}

    collate = MMCollator(Shared(), num_tokens_per_microbatch=2, max_context_length=2, pad_id=0)
    tokens = torch.tensor([3, 4])
    image = {"input": tokens, "pixel_values": torch.ones(4, 8), "grid_thw": [(1, 2, 2)]}
    empty = {"pixel_values_videos": torch.empty(0, 8), "grid_thw_videos": None, "videos": []}
    result = collate([({**image, **empty}, tokens)])
    assert result.model_kwargs["grid_thw"].tolist() == [[1, 2, 2]]
    assert torch.equal(result.model_kwargs["pixel_values"], image["pixel_values"])
    assert result.loss_token_counts.item() == 2
