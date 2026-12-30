"""Frozen video delivery, separate from the image-only Grain schema and collator."""

import hashlib
import pickle
from dataclasses import replace

import msgspec
import pytest
import torch

from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.multimodal.video_decoder import VideoClip, VideoPart, decode_video_part, join_video_parts
from titaninfra.data.schema import Message


def _clip(raw=b"source"):
    return VideoClip(
        Occurrence("snapshot", "videos", 0, 7, 3),
        2,
        hashlib.sha256(raw).hexdigest(),
        (0, 1, 4, 7),
        (0.0, 0.125, 0.5, 0.875),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"media_index": True},
        {"sha256": "unknown"},
        {"indices": [0, 1, 4, 7]},
        {"indices": (0, False, 4, 7)},
        {"indices": (0, 4, 1, 7)},
        {"indices": (0, 0, 4, 7)},
        {"timestamps": (0.0, float("nan"), 0.5, 0.875)},
        {"timestamps": (0.0, 0.5, 0.125, 0.875)},
        {"timestamps": (0.0, 0.125)},
        {"indices": (), "timestamps": ()},
    ],
)
def test_freeze_rejects_ambiguous_or_mutable_selection(changes):
    with pytest.raises(ValueError):
        replace(_clip(), **changes)


def test_missing_conflicting_or_stale_deliveries_never_emit_a_partial_video():
    clip = _clip()
    frames = torch.arange(4, dtype=torch.uint8).view(4, 1, 1, 1).expand(4, 2, 2, 3)
    left = VideoPart(clip, 0, clip.timestamps[:2], frames[:2])
    right = VideoPart(clip, 2, clip.timestamps[2:], frames[2:])
    assert torch.equal(join_video_parts(clip, [right, left]), frames)
    for deliveries in ([], [left], [right], [right, left, left]):
        with pytest.raises(ValueError, match="frame positions"):
            join_video_parts(clip, deliveries)
    for other in (
        replace(clip, occurrence=clip.occurrence._replace(epoch=1)),
        replace(clip, media_index=5),
        replace(clip, sha256="0" * 64),
        replace(clip, indices=(0, 1, 3, 7)),
    ):
        with pytest.raises(ValueError, match="drift"):
            join_video_parts(clip, [left, replace(right, clip=other)])
    for bad in (
        replace(right, timestamps=right.timestamps[::-1]),
        replace(right, frames=right.frames[:1]),
        replace(right, frames=right.frames[:, :1]),
        replace(right, frames=right.frames.float()),
        replace(right, frames=right.frames[..., :1]),
    ):
        with pytest.raises(ValueError):
            join_video_parts(clip, [left, bad])
    with pytest.raises(ValueError, match="source drift"):
        decode_video_part(clip, b"corrupted")
    with pytest.raises(ValueError, match="positions"):
        decode_video_part(clip, b"source", 1, 5)


def test_video_block_is_not_a_supported_training_message():
    message = {"role": "user", "blocks": [{"type": "video", "source": {"type": "bytes", "data": b"video"}}]}
    with pytest.raises(msgspec.ValidationError, match="video"):
        msgspec.convert(message, type=Message)


class _Tokens:
    """Single-character markers let us check exact spans without a tokenizer download."""

    video_start_token = "<"
    video_frame_separator_token = "|"
    video_token = "#"
    video_end_token = ">"
    video_end_id = ord(">")
    eos_token = "!"

    def encode(self, text):
        return [ord(c) for c in text]


def _muse(frames, timestamps):
    from torchtitan.components.data.multimodal.vision_processor import VisionProcessor

    from titaninfra.models.muse_glimmer1_5 import MUSE_GLIMMER1_5_DEBUG_VISION_PROCESSOR_KWARGS
    from titaninfra.models.muse_glimmer1_5.video import process_video_text_sample

    processor = VisionProcessor.Config(**MUSE_GLIMMER1_5_DEBUG_VISION_PROCESSOR_KWARGS).build()
    item = process_video_text_sample("caption", frames, timestamps, _Tokens(), processor)
    assert item is not None
    patches, grid = processor.patchify(item["pixel_values_videos"][0])
    assert grid[0].item() == len(timestamps) // 2
    assert patches.shape[0] == grid.prod().item()
    text = "".join(map(chr, item["input_ids"].tolist()))
    tokens_per_pair = grid[1:].prod().item() // 16  # 2x2 spatial merge, then 2x2 pooling.
    spans = [f"Time: {t:.1f}s" + "#" * tokens_per_pair for t in timestamps[::2]]
    assert text == "<" + "|".join(spans) + ">caption"
    end = text.index(">")
    assert item["labels"][:end].eq(-100).all()
    assert item["labels"][end:].tolist() == _Tokens().encode("caption!")
    return patches, grid, item["input_ids"], item["positions"], item["labels"]


def test_torchcodec_exact_batch_and_cold_retry_match_serial_muse_input():
    pytest.importorskip("torchcodec")
    from torchcodec.decoders import VideoDecoder
    from torchcodec.encoders import VideoEncoder

    frames = torch.randint(256, (10, 3, 72, 96), dtype=torch.uint8, generator=torch.Generator().manual_seed(31))
    raw = VideoEncoder(frames, frame_rate=8.0).to_tensor("mp4", codec="mpeg4").numpy().tobytes()
    clip = _clip(raw)
    decoder = VideoDecoder(raw, dimension_order="NHWC", device="cpu", seek_mode="exact")
    reference = [decoder.get_frame_at(i) for i in clip.indices]
    assert tuple(f.pts_seconds for f in reference) == clip.timestamps
    expected = torch.stack([f.data for f in reference])
    whole = decode_video_part(clip, raw)
    assert torch.equal(join_video_parts(clip, [whole]), expected)

    # Lose a delivery, serialize the original selection, then retry with a fresh decoder.
    lost = decode_video_part(clip, raw, 1)
    recovered = pickle.loads(pickle.dumps(clip))
    retry = decode_video_part(recovered, raw, 1)
    assert retry.timestamps == lost.timestamps and torch.equal(retry.frames, lost.frames)
    actual = join_video_parts(clip, [retry, decode_video_part(clip, raw, 0, 1)])
    assert torch.equal(actual, expected)
    for observed, baseline in zip(_muse(actual, clip.timestamps), _muse(expected, clip.timestamps), strict=True):
        assert torch.equal(observed, baseline)

    with pytest.raises(ValueError, match="timestamp drift"):
        decode_video_part(replace(clip, timestamps=(0.0, 0.125, 0.501, 0.875)), raw)
    with pytest.raises(ValueError, match="frame missing"):
        decode_video_part(replace(clip, indices=(0, 1, 4, 10)), raw)
