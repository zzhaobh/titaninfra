"""CPU decoding of frozen frame selections, independent of scheduling and collation."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from titaninfra.data.grain_documents import Occurrence


@dataclass(frozen=True, slots=True)
class VideoClip:
    """One occurrence and media slot, including the expected clip-local presentation times."""

    occurrence: Occurrence
    media_index: int
    sha256: str
    indices: tuple[int, ...]
    timestamps: tuple[float, ...]

    def __post_init__(self) -> None:
        if type(self.media_index) is not int or self.media_index < 0:
            raise ValueError("invalid video media index")
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.sha256)
        ):
            raise ValueError("invalid video sha256")
        if not isinstance(self.indices, tuple) or not self.indices or not isinstance(self.timestamps, tuple):
            raise ValueError("video requires frozen frame indices and timestamps")
        if len(self.timestamps) != len(self.indices):
            raise ValueError("expected one timestamp per selected frame")
        for pos, (index, pts) in enumerate(zip(self.indices, self.timestamps, strict=True)):
            if type(index) is not int or index < 0 or type(pts) not in (float, int) or not math.isfinite(pts):
                raise ValueError("invalid video frame index or timestamp")
            # A temporal patch may explicitly repeat a frame from a short clip.
            if pos:
                prev_index, prev_pts = self.indices[pos - 1], self.timestamps[pos - 1]
                if index < prev_index or pts < prev_pts or (index == prev_index) != (pts == prev_pts):
                    raise ValueError("video indices and timestamps disagree on frame order")


@dataclass(frozen=True, slots=True)
class VideoPart:
    clip: VideoClip
    start: int
    timestamps: tuple[float, ...]
    frames: torch.Tensor

    def check(self) -> None:
        stop = self.start + len(self.timestamps)
        if type(self.start) is not int or not 0 <= self.start < stop <= len(self.clip.indices):
            raise ValueError("invalid video frame positions")
        if self.timestamps != self.clip.timestamps[self.start : stop]:
            raise ValueError("video frame timestamp drift")
        x = self.frames
        if (
            x.device.type != "cpu"
            or x.dtype != torch.uint8
            or x.ndim != 4
            or x.shape[0] != len(self.timestamps)
            or x.shape[-1] != 3
            or not x.numel()
        ):
            raise ValueError("expected one CPU RGB frame per video timestamp")


def decode_video_part(clip: VideoClip, raw: bytes, start: int = 0, stop: int | None = None) -> VideoPart:
    """Decode all selected positions in one call by default. Keep source bytes local to the decoder."""
    stop = len(clip.indices) if stop is None else stop
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(clip.indices):
        raise ValueError("invalid video frame positions")
    if not isinstance(raw, bytes) or not raw or hashlib.sha256(raw).hexdigest() != clip.sha256:
        raise ValueError("video source drift")
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(raw, device="cpu", dimension_order="NHWC", seek_mode="exact", num_ffmpeg_threads=1)
    if clip.indices[-1] >= len(decoder):
        raise ValueError("selected video frame missing from source")
    batch = decoder.get_frames_at(indices=list(clip.indices[start:stop]))
    part = VideoPart(clip, start, tuple(batch.pts_seconds.tolist()), batch.data)
    if len(part.timestamps) != stop - start:
        raise ValueError("incomplete video decode")
    part.check()
    return part


def join_video_parts(clip: VideoClip, results: Iterable[VideoPart]) -> torch.Tensor:
    """Restore THWC order after retries. No partial result survives a missing or conflicting delivery."""
    frames = []
    offset = 0
    for part in sorted(results, key=lambda item: item.start):
        if part.clip != clip:
            raise ValueError("video occurrence, media slot or selection drift")
        part.check()
        if part.start != offset:
            raise ValueError("missing or overlapping video frame positions")
        if frames and frames[0].shape[1:] != part.frames.shape[1:]:
            raise ValueError("video frame dimensions changed")
        frames.append(part.frames)
        offset += len(part.timestamps)
    if offset != len(clip.indices):
        raise ValueError("incomplete video frame positions")
    return frames[0] if len(frames) == 1 else torch.cat(frames)
