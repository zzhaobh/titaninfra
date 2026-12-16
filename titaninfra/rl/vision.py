"""Kimi-VL image blocks and the native token-in multimodal wire format."""

from __future__ import annotations

import base64
import hashlib
import io
import math
from dataclasses import dataclass, field

MEDIA_PAD = 163605


@dataclass(frozen=True, slots=True)
class RenderedImage:
    png: str = field(repr=False)
    grid_thw: tuple[int, int, int]
    digest: str

    @property
    def length(self) -> int:
        _, h, w = self.grid_thw
        return h * w // 4


def _image(block: dict) -> RenderedImage:
    from PIL import Image

    from titaninfra.data.multimodal.image_processor import sft_images_of

    raw, = sft_images_of({'messages': [{'blocks': [block]}]}, strict=True)
    try:
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert('RGB')
    except OSError as exc:
        raise ValueError('invalid image data') from exc
    w, h = image.size
    patches = (w // 14) * (h // 14)
    if patches > 4096:
        scale = math.sqrt(4096 / patches)
        w, h = int(w * scale), int(h * scale)
    grid = (1, 2 * math.ceil(h / 28), 2 * math.ceil(w / 28))
    if min(w, h) < 1 or max(grid) >= 512:
        raise ValueError('image exceeds Kimi-VL spatial limits')
    out = io.BytesIO()
    image.info.clear()
    image.save(out, 'PNG')
    data = out.getvalue()
    return RenderedImage(base64.b64encode(data).decode('ascii'), grid, hashlib.sha256(data).hexdigest())


def prepare_images(messages: list[dict]) -> tuple[RenderedImage, ...]:
    images = []
    for message in messages:
        blocks = message.get('blocks') or message.get('content')
        if not isinstance(blocks, (list, tuple)):
            continue
        rendered = []
        before = len(images)
        for block in blocks:
            if not isinstance(block, dict) or block.get('type') != 'image':
                rendered.append(block)
                continue
            if message['role'] != 'user':
                raise ValueError('image blocks require a user message')
            image = _image(block)
            images.append(image)
            text = '<|media_start|>image<|media_content|>' + '<|media_pad|>' * image.length + '<|media_end|>'
            rendered.append({'type': 'text', 'text': text})
        if len(images) != before:
            if message.get('blocks') and message.get('content'):
                raise ValueError('image messages must put all text and images in one block list')
            message['blocks'] = rendered
            message.pop('content', None)
    return tuple(images)


def placeholder_ranges(ids, images):
    start = 0
    ranges = []
    for image in images:
        offset = ids.index(MEDIA_PAD, start)
        start = offset + image.length
        if tuple(ids[offset:start]) != (MEDIA_PAD,) * image.length:
            raise ValueError('image placeholder length mismatch')
        ranges.append((offset, image.length))
    if ids.count(MEDIA_PAD) != sum(image.length for image in images):
        raise ValueError('unexpected image placeholder count')
    return ranges


def image_payload(ids, images):
    # vLLM's content_parts processor expands one pad per image on the server.
    wire = list(ids)
    for offset, length in reversed(placeholder_ranges(ids, images)):
        del wire[offset + 1:offset + length]
    parts = [{'type': 'image_url', 'url': 'data:image/png;base64,' + image.png} for image in images]
    return {'token_ids': wire, 'content_parts': parts}
