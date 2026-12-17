"""Family image blocks and the native token-in multimodal wire format."""

from __future__ import annotations

import base64
import hashlib
import io
import math
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class VisionSpec:
    token: int
    patch: int
    merge: int
    processor: str
    marker: int | None = None


SPECS = {
    'kimi_vl': VisionSpec(163605, 14, 2, 'hf'),
    'inkling2_loop': VisionSpec(200054, 40, 1, 'sft', marker=200005),
}
MEDIA_PAD = SPECS['kimi_vl'].token


@dataclass(frozen=True, slots=True)
class RenderedImage:
    png: str = field(repr=False)
    grid_thw: tuple[int, int, int]
    digest: str
    family: str = "kimi_vl"

    @property
    def length(self) -> int:
        _, h, w = self.grid_thw
        return h * w // SPECS[self.family].merge**2


def _image(block: dict, family: str, decoded) -> RenderedImage:
    from PIL import Image

    from titaninfra.data.multimodal.image_processor import sft_images_of

    raw, = sft_images_of({'messages': [{'blocks': [block]}]}, strict=True)
    try:
        with Image.open(io.BytesIO(raw)) as source:
            spec = SPECS[family]
            image = source.convert('RGBA' if spec.processor == 'sft' else 'RGB')
    except OSError as exc:
        raise ValueError('invalid image data') from exc
    if spec.processor == 'sft':
        from titaninfra.data.multimodal.image_processor import preprocess_image

        decoded.append(preprocess_image(raw, family=family))
        grid = tuple(decoded[-1][1].tolist())
    else:
        unit = spec.patch * spec.merge
        w, h = image.size
        patches = (w // spec.patch) * (h // spec.patch)
        if patches > 4096:
            scale = math.sqrt(4096 / patches)
            w, h = int(w * scale), int(h * scale)
        grid = (1, spec.merge * math.ceil(h / unit), spec.merge * math.ceil(w / unit))
        if min(w, h) < 1 or max(grid) >= 512:
            raise ValueError('image exceeds Kimi-VL spatial limits')
    out = io.BytesIO()
    image.info.clear()
    image.save(out, 'PNG')
    data = out.getvalue()
    return RenderedImage(base64.b64encode(data).decode('ascii'), grid, hashlib.sha256(data).hexdigest(), family)


def prepare_images(messages: list[dict], family="kimi_vl", *, decoded=None) -> tuple[RenderedImage, ...]:
    images = []
    decoded = [] if decoded is None else decoded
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
            image = _image(block, family, decoded)
            images.append(image)
            if SPECS[family].processor == 'sft':
                rendered.append(block)
                continue
            text = '<|media_start|>image<|media_content|>' + '<|media_pad|>' * image.length + '<|media_end|>'
            rendered.append({'type': 'text', 'text': text})
        if len(images) != before:
            if message.get('blocks') and message.get('content'):
                raise ValueError('image messages must put all text and images in one block list')
            message['blocks'] = rendered
            message.pop('content', None)
    return tuple(images)


def placeholder_ranges(ids, images):
    family = images[0].family if images else 'kimi_vl'
    if any(image.family != family for image in images):
        raise ValueError('mixed image families')
    spec = SPECS[family]
    token = spec.token
    start = 0
    ranges = []
    for image in images:
        offset = ids.index(token, start)
        if spec.marker is not None and (offset == 0 or ids[offset - 1] != spec.marker):
            raise ValueError('missing image marker before embedding cells')
        start = offset + image.length
        if tuple(ids[offset:start]) != (token,) * image.length:
            raise ValueError('image placeholder length mismatch')
        ranges.append((offset, image.length))
    if ids.count(token) != sum(image.length for image in images):
        raise ValueError('unexpected image placeholder count')
    if spec.marker is not None and ids.count(spec.marker) != len(images):
        raise ValueError('unexpected image marker count')
    return ranges


def server_ranges(ids, images):
    spans = []
    for image, (offset, length) in zip(images, placeholder_ranges(ids, images), strict=True):
        if SPECS[image.family].marker is None:
            spans.append({'offset': offset, 'length': length})
        else:
            spans.append({'offset': offset - 1, 'length': length + 1, 'is_embed': [False] + [True] * length})
    return spans


def image_payload(ids, images):
    wire = list(ids)
    for span in reversed(server_ranges(ids, images)):
        offset = span['offset']
        del wire[offset + 1:offset + span['length']]
    parts = [{'type': 'image_url', 'url': 'data:image/png;base64,' + image.png} for image in images]
    return {'token_ids': wire, 'content_parts': parts}
