"""Bind prepared image spans to ordered source bytes and native, live image grids."""

import math
from hashlib import sha256
from itertools import groupby

from titaninfra.config import StreamConfig
from titaninfra.data.budget import patches_per_token
from titaninfra.data.grain_documents import (
    _interleaved_layout,
    _messages,
    _vision_tokenizer,
    image_dimensions,
    image_family,
    kimi_chat_images,
)
from titaninfra.data.grain_packing import digest
from titaninfra.data.grain_sources import RawRow
from titaninfra.data.message_family import THINKING_2506
from titaninfra.data.multimodal.image_processor import estimate_image_tokens
from titaninfra.data.multimodal.vision_tokens import _resolve_vision_token_ids
from titaninfra.data.native_documents import _message_images_of, _messages_settings, _prepare_messages_row
from titaninfra.data.packer import MMDoc


def _images(row: RawRow, config: StreamConfig, seq_len: int) -> list[bytes]:
    if config.data_type != "messages":
        return _interleaved_layout(row.data, config).images
    sample = _messages(row.data, config.messages_key, family=config.family or config.tokenizer_name)
    if image_family(config) == "kimi_vl":
        return kimi_chat_images(sample[config.messages_key], thinking=config.family == THINKING_2506)
    settings = _messages_settings(config, seq_len, strict=True)
    prepared = _prepare_messages_row(sample, settings)
    if prepared is None:
        raise ValueError("invalid prepared media messages")
    return _message_images_of(prepared, settings)


def _inputs(row, config, tokenizer, seq_len):
    family = image_family(config)
    policy = config.resolution_policy
    if policy is None:
        raise ValueError("prepared media requires a resolution policy")
    _, pad, _ = _resolve_vision_token_ids(_vision_tokenizer(tokenizer))
    images = []
    for raw in _images(row, config, seq_len):
        width, height = image_dimensions(raw)
        # A rendered-message budget can resize the image. Only its live processor
        # knows the resulting grid. Never infer that grid from the raw size.
        estimate = None
        if config.image_budget is None:
            estimate = estimate_image_tokens(
                width, height, family=family, min_pixels=policy.min_pixels, max_pixels=policy.max_pixels
            )
        images.append(dict(sha256=sha256(raw).hexdigest(), size=[width, height], estimated_tokens=estimate))
    return dict(family=family, pad_id=pad, images=images)


def _layout(document: MMDoc, pad: int) -> list[dict]:
    # process_window has already checked the native header, masked span, merge
    # factor and patch tensor. Record the observed positions in that document.
    spans = []
    for is_pad, run in groupby(enumerate(document.tokens), key=lambda item: item[1][0] == pad):
        if is_pad:
            start, _ = next(run)
            spans.append((start, 1 + sum(1 for _ in run)))
    return [
        dict(pad_start=start, visual_tokens=count, grid_thw=list(grid), patches=math.prod(grid))
        for (start, count), grid in zip(spans, document.images[1], strict=True)
    ]


def _check_layout(inputs, layout, seq_len):
    images = inputs["images"]
    if not isinstance(layout, list) or not images or len(images) != len(layout):
        raise ValueError("prepared media image count drift")
    previous_end = 0
    for image, span in zip(images, layout, strict=True):
        if not isinstance(span, dict) or set(span) != {"pad_start", "visual_tokens", "grid_thw", "patches"}:
            raise ValueError("invalid prepared media layout")
        grid = span["grid_thw"]
        start, count = span["pad_start"], span["visual_tokens"]
        if (
            not isinstance(grid, list)
            or len(grid) != 3
            or any(type(n) is not int or n <= 0 for n in grid)
            or type(span["patches"]) is not int
            or span["patches"] != math.prod(grid)
            or type(start) is not int
            or start <= previous_end
            or type(count) is not int
            or count <= 0
            or count * patches_per_token(inputs["family"]) != span["patches"]
            or start + count > seq_len
            or image["estimated_tokens"] not in (None, count)
        ):
            raise ValueError("invalid prepared media grid or span")
        previous_end = start + count


def media_metadata(row, config, tokenizer, document, *, seq_len: int) -> dict | None:
    """Keep image references and geometry only. Pixel data stays in the live document."""
    if not isinstance(document, MMDoc) or not document.images[1]:
        return None
    inputs = _inputs(row, config, tokenizer, seq_len)
    layout = _layout(document, inputs["pad_id"])
    _check_layout(inputs, layout, seq_len)
    return dict(inputs=inputs, layout=layout)


def verify_media_inputs(metadata, row, config, tokenizer, *, seq_len: int) -> None:
    """Check the ordered sources and predicted token counts before live decode."""
    inputs = _inputs(row, config, tokenizer, seq_len)
    if (
        not isinstance(metadata, dict)
        or set(metadata) != {"inputs", "layout"}
        or digest(metadata["inputs"]) != digest(inputs)
    ):
        raise ValueError("prepared media source drift")
    _check_layout(inputs, metadata["layout"], seq_len)


def verify_media(metadata, row, config, tokenizer, document, *, seq_len: int) -> None:
    """Complete verify_media_inputs against the actual, freshly processed document."""
    if not isinstance(document, MMDoc) or not document.images[1]:
        if metadata is not None:
            raise ValueError("unexpected prepared media")
        return
    _, pad, _ = _resolve_vision_token_ids(_vision_tokenizer(tokenizer))
    if metadata is None or metadata["layout"] != _layout(document, pad):
        raise ValueError(f"prepared media layout drift at {config.stream_id} row {row.index}")
