"""Ordered, pre-shift document admission for one indexed source window."""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import msgspec
from PIL import Image, UnidentifiedImageError

from titaninfra.config import StreamConfig
from titaninfra.config.data import is_finite_record_stream
from titaninfra.config.message_mask import block_multiplier
from titaninfra.data.error_wire import pack_error, unpack_error
from titaninfra.data.grain_sources import (
    JSONL_MEDIA_ERROR,
    RawRow,
    message_parts,
    reject_video,
    row_has_media,
    video_media,
)
from titaninfra.data.message_family import THINKING_2506
from titaninfra.data.multimodal.image_processor import normalized_kimi_pixels, preprocess_image
from titaninfra.data.multimodal.mm_doc_iter import _build_interleaved_doc
from titaninfra.data.multimodal.mml import _IMG_MARKER_RE, parse_mml_text
from titaninfra.data.multimodal.vision_tokens import _resolve_vision_token_ids
from titaninfra.data.native_documents import (
    DocumentRejected,
    _encode_text_to_pairs,
    _make_messages_doc_iter,
    _message_images_of,
    _messages_settings,
    _prepare_messages_json,
    _prepare_messages_row,
)
from titaninfra.data.packer import MMDoc
from titaninfra.data.schema import InvalidSampleError, Message, ThinkingIntent
from titaninfra.data.sft.assembler import TruncatedToEmptyError
from titaninfra.data.sft.dispatch import EmptyAssistantError, finish_tokenize_sample, prepare_tokenize_sample

Document = list[tuple[int, int]] | list[tuple[int, int, float]] | MMDoc


class Occurrence(NamedTuple):
    snapshot: str
    stream_id: str
    epoch: int
    ordinal: int
    index: int


class InterleavedChunk(NamedTuple):
    """Exclusive offset in unshifted packed rows, with this row's supervision and patch counts."""

    stop: int
    labels: int
    patches: int


@dataclass(frozen=True)
class Outcome:
    occurrence: Occurrence
    business_id: str | int | None
    reason: str | None
    digest: str
    document: Document | None
    chunks: tuple[InterleavedChunk, ...] = ()

    @property
    def record_id(self) -> tuple[str, int]:
        return self.occurrence.snapshot, self.occurrence.index


def _digest(occurrence, business_id, reason, doc):
    tokens, pixels, grids = doc, None, []
    if isinstance(doc, MMDoc):
        tokens = doc.tokens
        pixels, grids = doc.images
    shape = None if pixels is None else (str(pixels.dtype), list(pixels.shape))
    fields = ("document-v1", occurrence, business_id, reason, tokens, grids, shape)
    h = hashlib.sha256(json.dumps(fields, separators=(",", ":"), allow_nan=False).encode())
    if pixels is not None:
        h.update(memoryview(pixels.contiguous().numpy()).cast("B"))
    return h.hexdigest()


def _messages(data, key, *, family):
    mini = family == "inkling2_loop"
    sample = dict(data)
    for field, kind in ((key, list), ("tools", list), ("thinking_intent", dict), ("loss_config", dict)):
        value = data.get(field)
        if field != key and value in (None, ""):
            continue
        reason = "invalid_messages" if field == key else "invalid_" + field
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                raise DocumentRejected(reason) from exc
        if not isinstance(value, kind) or (kind is list and not all(isinstance(m, dict) for m in value)):
            raise DocumentRejected(reason)
        sample[field] = value
    if sample.get("system") is not None and not isinstance(sample["system"], str):
        raise DocumentRejected("invalid_system")

    def present(obj):
        return {k: v for k, v in obj.items() if v is not None}

    tools = []
    for raw in sample.get("tools") or []:
        tool = present(raw)
        if "function" in tool:
            if not isinstance(tool["function"], dict) or "name" in tool:
                raise DocumentRejected("invalid_tools")
            tool["function"] = present(tool["function"])
        tools.append(tool)
        spec = tool.get("function", tool)
        if (
            not isinstance(spec, dict)
            or not isinstance(spec.get("name"), str)
            or not spec["name"].strip()
            or not isinstance(spec.get("description", ""), str)
            or any(not isinstance(spec.get(k, {}), dict) for k in ("parameters", "input_schema"))
        ):
            raise DocumentRejected("invalid_tools")
    if tools:
        sample["tools"] = tools
    if sample.get("thinking_intent"):
        try:
            msgspec.convert(sample["thinking_intent"], ThinkingIntent)
        except msgspec.ValidationError as exc:
            raise DocumentRejected("invalid_thinking_intent") from exc
    sample[key] = [{k: v for k, v in msg.items() if v is not None} for msg in sample[key]]
    for msg in sample[key]:
        content = msg.get("content", "")
        if not isinstance(content, str) and not (
            isinstance(content, list)
            and all(isinstance(part, dict) and isinstance(part.get("type"), str) for part in content)
        ):
            raise DocumentRejected("invalid_messages")
        if isinstance(content, list) and not mini:
            assistant = family == "qwen3" and msg.get("role") == "assistant"
            allowed = ("text", "action", "thinking") if assistant else ("text",)
            if not content or any(
                part["type"] not in allowed or not isinstance(part.get("text"), str) for part in content
            ):
                raise DocumentRejected("invalid_messages")
            if assistant and any(part["type"] != "text" or part.get("weight") is not None for part in content):
                if "blocks" in msg:
                    raise DocumentRejected("invalid_messages")
                msg["blocks"] = msg.pop("content")
            else:
                msg["content"] = "".join(part["text"] for part in content)
        blocks = msg.get("blocks", [])
        if (
            msg.get("role") not in ("system", "user", "assistant", "tool", "developer", "reminder", "latest_reminder")
            or not isinstance(blocks, list)
            or not all(isinstance(b, dict) for b in blocks)
        ):
            raise DocumentRejected("invalid_messages")
        if "blocks" in msg:
            if any(k in msg for k in ("content", "reasoning_content", "tool_calls")):
                raise DocumentRejected("invalid_messages")
            msg["blocks"] = [{k: v for k, v in b.items() if v is not None} for b in blocks]
            try:
                msgspec.convert(msg, Message)
            except msgspec.ValidationError as exc:
                raise DocumentRejected("invalid_messages") from exc
        for part in [msg, *blocks]:
            weight = part.get("weight")
            if weight is not None and (type(weight) not in (float, int) or not math.isfinite(weight)):
                raise DocumentRejected("invalid_messages")
    loss = sample.get("loss_config")
    if loss:
        overrides = loss.get("type_overrides", {})
        if not isinstance(overrides, dict) or any(
            type(v) not in (float, int) or not math.isfinite(v) for v in overrides.values()
        ):
            raise DocumentRejected("invalid_loss_config")
        sample["loss_config"] = {**loss, "type_overrides": dict(overrides)}
    return sample


def image_family(config):
    family = config.family or config.tokenizer_name
    return "kimi_vl" if family == THINKING_2506 else family


def image_dimensions(raw):
    if not isinstance(raw, bytes) or not raw:
        raise DocumentRejected("invalid_image")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            return im.size
    except OSError as exc:
        if not isinstance(exc, UnidentifiedImageError) and not (
            exc.errno is None
            and str(exc).startswith(("Truncated File Read", "image file is truncated", "broken data stream"))
        ):
            raise
        raise DocumentRejected("invalid_image") from exc
    except Image.DecompressionBombError as exc:
        raise DocumentRejected("invalid_image") from exc


def _decode(raw, config, size=None):
    width, height = image_dimensions(raw)
    if isinstance(size, dict):
        size = [size.get("width"), size.get("height")]
    if size is not None and size != [width, height]:
        raise DocumentRejected("image_size")
    family = image_family(config)
    if family != "inkling2_loop" and max(width, height) > 200 * min(width, height):
        raise DocumentRejected("image_aspect_ratio")
    policy = config.resolution_policy
    try:
        pixels, grid = preprocess_image(
            raw, family=family, min_pixels=policy.min_pixels, max_pixels=policy.max_pixels
        )
        if family == "kimi_vl":
            pixels = normalized_kimi_pixels(pixels)
        return pixels, grid
    except RuntimeError as exc:
        if str(exc).startswith(
            (
                "Image is incomplete or truncated",
                "Invalid JPEG",
                "Not a JPEG",
                "Unsupported image file",
                "Content is not png",
                "Internal error: failed to parse JPEG",
            )
        ):
            raise DocumentRejected("invalid_image") from exc
        raise


class _PointVocabulary:
    """Supply the vocabulary lookups used by the shared vision token resolver."""

    def __init__(self, lookup):
        self._lookup = lookup

    def get_vocab(self):
        return self

    def get(self, token, default=None):
        token_id = self._lookup(token)
        return default if token_id is None else token_id

    def __contains__(self, token):
        return self._lookup(token) is not None

    def __getitem__(self, token):
        token_id = self._lookup(token)
        if token_id is None:
            raise KeyError(token)
        return token_id


def _vision_tokenizer(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    lookup = getattr(backend, "token_to_id", None)
    return _PointVocabulary(lookup) if callable(lookup) else tokenizer


def _image_header(tokenizer):
    vocab = _vision_tokenizer(tokenizer).get_vocab()
    if "<|media_pad|>" not in vocab:
        return ()
    image = (
        tokenizer.encode("image", add_special_tokens=False)
        if hasattr(tokenizer, "convert_tokens_to_ids")
        else tokenizer.encode("image", add_bos=False, add_eos=False)
    )
    return (*image, vocab["<|media_content|>"])


@dataclass(frozen=True)
class InterleavedLayout:
    """The shape of one interleaved multimodal row.

    The text segments, the media bytes and the insertion points live in
    separate fields, so the text side never depends on the decoded images:
    only the final document needs the decoded grids to size the image pads.
    """

    segments: list[str]
    images: list[Any]
    positions: list[int]
    sizes: list | None


def _interleaved_layout(data, config) -> InterleavedLayout:
    """Parse an interleaved row into its text, media and insertion points."""
    sizes = data.get("image_sizes")
    if "text_segments" in data:
        if "media" in data or "metadata" in data:
            raise ValueError("ambiguous image layout")
        segments, images, positions = (data.get(k) for k in ("text_segments", "images", "image_positions"))
    else:
        meta, media = data.get("metadata"), data.get("media")
        text = meta.get("mml_text") if isinstance(meta, dict) else None
        if not isinstance(text, str) or not isinstance(media, list) or sizes is None:
            raise DocumentRejected("invalid_media")
        segments, positions = parse_mml_text(text)
        if any("[IMG_" in s for s in segments) or any(
            m[1] != str(i) for i, m in enumerate(_IMG_MARKER_RE.finditer(text))
        ):
            raise DocumentRejected("image_order")
        images = [m.get("media_bytes") if isinstance(m, dict) else None for m in media]
    if not all(isinstance(v, list) for v in (segments, images, positions)) or not all(
        isinstance(s, str) for s in segments
    ):
        raise DocumentRejected("invalid_media")
    if (
        len(images) != len(positions)
        or any(type(p) is not int or not 0 <= p <= len(segments) for p in positions)
        or sorted(positions) != positions
    ):
        raise DocumentRejected("image_order")
    if sizes is not None and (not isinstance(sizes, list) or len(sizes) != len(images) or None in sizes):
        raise DocumentRejected("image_size")
    return InterleavedLayout(segments, images, positions, sizes)


def _interleaved_sources(layout: InterleavedLayout):
    for i, raw in enumerate(layout.images):
        yield raw, None if layout.sizes is None else layout.sizes[i]


def check_interleaved_stream(config):
    if (
        config.data_type != "text"
        or config.resolution_policy is None
        or config.pack_strategy.value != "full_sample"
        or config.choose is not None
        or config.repeat is not None
    ):
        raise ValueError("continuous interleaved chunks require full_sample image text without record quotas")


def _decode_interleaved_images(layout: InterleavedLayout, config) -> list[tuple[Any, Any]]:
    """Decode every medium of an interleaved row."""
    return [_decode(raw, config, size) for raw, size in _interleaved_sources(layout)]


def _interleaved_vocabulary(tokenizer, config):
    ids = _resolve_vision_token_ids(_vision_tokenizer(tokenizer))
    header = _image_header(tokenizer)
    family = image_family(config)
    if bool(header) != (family == "kimi_vl") or (ids[1] == 200054) != (family == "inkling2_loop"):
        raise ValueError("image family and tokenizer mismatch")
    return ids, header


def _assemble_interleaved(
    segments: list[str],
    positions: list[int],
    decoded: list,
    tokenizer: Any,
    config: StreamConfig,
    vocabulary: tuple[tuple[int, int, int], tuple[int, ...]],
    seq_len: int | None,
) -> MMDoc:
    """Keep the same complete image spans and admission limit on both worker paths."""
    ids, header = vocabulary
    doc = _build_interleaved_doc(
        segments,
        positions,
        decoded,
        tokenizer,
        ids,
        spatial_merge_size=1 if ids[1] == 200054 else 2,
        add_bos_eos=config.add_bos_eos,
        image_header=header,
    )
    if not doc or len(doc.tokens) < 2:
        raise DocumentRejected("too_short")
    if seq_len is not None and len(doc.tokens) > seq_len + 1:
        raise DocumentRejected("overlength")
    return doc


def _interleaved(data, tokenizer, config, seq_len):
    vocabulary = _interleaved_vocabulary(tokenizer, config)
    layout = _interleaved_layout(data, config)
    decoded = _decode_interleaved_images(layout, config)
    return _assemble_interleaved(
        layout.segments, layout.positions, decoded, tokenizer, config, vocabulary, seq_len
    )


def _validate_projection(row, config):
    fields = row.fields or row.data.keys()
    required = {"id", "sample_id"} & fields
    if config.data_type == "messages":
        required.add(config.messages_key)
        if config.family == "qwen3" and "rl_replay" in fields:
            required.add("rl_replay")
        required.update(fields & {"system", "tools", "thinking_intent", "loss_config"})
    elif config.resolution_policy is None:
        required.add(config.text_key)
    elif "text_segments" in fields:
        required.update({"text_segments", "image_positions", "images"})
        required.update(fields & {"image_sizes", "metadata", "media", "image_refs"})
    else:
        required.update({"metadata", "media", "image_sizes"})
    if missing := required - row.data.keys():
        raise ValueError(f"incomplete projection: {sorted(missing)}")


def _supervised_ends(tokens, media, width, length):
    """Repair an empty-target row with the furthest feasible cut for each suffix."""
    # ends[i] is positive iff [i, length) can be covered. A cut may not
    # fall inside an image. A row [i, j) needs a shifted label in (i, j].
    ends = [0] * (length + 1)
    ends[length] = length
    image = len(media) - 1
    target = length + 1
    stop = length
    for start in range(length - 1, -1, -1):
        if start + 1 < len(tokens) and tokens[start + 1][1] != -100:
            target = start + 1
        if image >= 0:
            begin, end, _ = media[image]
            if begin < start < end:
                continue
            if start == begin:
                image -= 1
        # Moving left can only decrease the upper bound. Skip invalid
        # suffixes once across the entire record, even for a long text run.
        stop = min(stop, start + width)
        while stop >= target and not ends[stop]:
            stop -= 1
        if stop >= target:
            ends[start] = stop
    if not ends[0]:
        raise DocumentRejected("overlength_no_supervised_split")
    return ends


def _interleaved_chunks(tokens, media, tokenizer, width):
    """Plan every cut before exposing the first row. All offsets here refer to model inputs."""
    # A record with no trailing text or EOS still needs its closing marker as
    # an input. Its final target is masked in the packer.
    terminal_image = bool(media) and media[-1][1] == len(tokens)
    if not terminal_image and len(tokens) <= width + 1:
        return ()
    if any(end - begin > width for begin, end, _ in media):
        raise DocumentRejected("overlength")
    length = len(tokens) if terminal_image else len(tokens) - 1
    paragraph = tokenizer.encode("\n\n", add_bos=False, add_eos=False) if length > width else ()
    chunks = []
    repaired = None
    start = image = 0
    while start < length:
        stop = min(start + width, length) if repaired is None else repaired[start]
        patches = 0
        while image < len(media) and media[image][1] <= stop:
            patches += media[image][2]
            image += 1
        if image < len(media) and media[image][0] < stop:
            # Keep the next image and its caption together on the next row.
            stop = media[image][0]
        elif repaired is None and paragraph and stop < length:
            # Prefer a nearby paragraph break in the trailing text. Never
            # move a cut back into a media span or tokenize the text again.
            lo = max(start, stop - width // 4, media[image - 1][1] if image else 0)
            for end in range(stop, lo + len(paragraph) - 1, -1):
                if [tok for tok, _ in tokens[end - len(paragraph) : end]] == paragraph:
                    stop = end
                    break
        # The last token supplies only a target. It becomes the next row's
        # first input, so every shifted text label is supervised exactly once.
        labels = sum(label != -100 for _, label in tokens[start + 1 : stop + 1])
        if not labels and length > width:
            # The next global step could consist of this one fragment.
            # Rebalance before the first row is visible to the sampler.
            if repaired is not None:
                raise ValueError("interleaved supervision plan drift")
            repaired = _supervised_ends(tokens, media, width, length)
            start = image = 0
            chunks.clear()
            continue
        chunks.append(InterleavedChunk(stop + len(chunks) + 1, labels, patches))
        start = stop
    return tuple(chunks)


def _validate_vision(doc, tokenizer, *, chunk_width=None):
    start, pad, end = _resolve_vision_token_ids(_vision_tokenizer(tokenizer))
    tokens = doc.tokens if isinstance(doc, MMDoc) else doc
    pixels, grids = doc.images if isinstance(doc, MMDoc) else (None, [])
    merge = 1 if pad == 200054 else 2
    reserved = (start, pad) if pad == 200054 else (start, pad, end)
    header = _image_header(tokenizer)
    if header:
        reserved += (header[-1],)
    cursor = patches = 0
    media = []
    for grid in grids:
        count = math.prod(grid)
        if len(grid) != 3 or min(grid) <= 0 or any(x % merge for x in grid[1:]):
            raise ValueError("invalid image grid")
        patches += count
        while cursor < len(tokens) and tokens[cursor][0] not in reserved:
            cursor += 1
        span = [start, *header] + [pad] * (count // (merge * merge)) + [end]
        if [tuple(t[:2]) for t in tokens[cursor : cursor + len(span)]] != [(x, -100) for x in span]:
            raise DocumentRejected("image_span")
        if chunk_width is not None:
            media.append((cursor, cursor + len(span), count))
        cursor += len(span)
    if any(t[0] in reserved for t in tokens[cursor:]):
        raise DocumentRejected("image_span")
    if patches != (0 if pixels is None else pixels.shape[0]):
        raise ValueError("image patch count mismatch")
    if chunk_width is not None:
        return _interleaved_chunks(tokens, media, tokenizer, chunk_width)
    return ()


def _kimi_weights(messages, tokenizer):
    for msg in messages:
        blocks = msg.get("blocks", [])
        for item in [msg, *blocks]:
            value = item.get("weight", 1)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise DocumentRejected("invalid_weight")
        text = msg.get("content", "") + "".join(b.get("text", "") for b in blocks if isinstance(b.get("text"), str))
        if any(tag in text for tag in ("◁think▷", "◁/think▷", "<think>", "</think>")):
            raise DocumentRejected("invalid_thinking")
        if any(token in text for token in tokenizer.special_tokens):
            raise DocumentRejected("reserved_token")


def _reply_blocks(reply, thinking, overrides):
    if "content" in reply:
        if set(reply) - {"role", "content", "weight"}:
            raise DocumentRejected("invalid_messages")
        blocks = [dict(type="text", text=reply["content"])]
    else:
        blocks = reply.get("blocks", [])
        if set(reply) - {"role", "blocks", "weight"}:
            raise DocumentRejected("invalid_messages")
    if not blocks or blocks[-1].get("type") != "text":
        raise DocumentRejected("invalid_thinking")
    parts = []
    for i, block in enumerate(blocks):
        text = block.get("text")
        if not isinstance(text, str) or not text or set(block) - {"type", "text", "weight"}:
            raise DocumentRejected("invalid_messages")
        reason = block["type"] == "thinking"
        if reason and thinking and i == 0 and text.strip():
            text = f"◁think▷{text}◁/think▷"
        elif block["type"] != "text":
            raise DocumentRejected("invalid_thinking")
        weight = reply.get("weight", 1.0) * block_multiplier(block["type"], block.get("weight"), overrides)
        if parts and parts[-1][1] == weight:
            parts[-1] = (parts[-1][0] + text, weight)
        else:
            parts.append((text, weight))
    if not blocks[-1]["text"].strip():
        raise DocumentRejected("empty_assistant")
    return parts


def kimi_chat_images(messages, *, thinking=False):
    from titaninfra.data.multimodal.image_processor import sft_images_of

    if not isinstance(messages, list) or len(messages) != 2 or any(not isinstance(m, dict) for m in messages):
        raise DocumentRejected("invalid_messages")
    for msg, role in zip(messages, ("user", "assistant"), strict=True):
        if (
            msg.get("role") != role
            or set(msg) - {"role", "blocks", "weight"}
            or not isinstance(msg.get("blocks"), list)
            or not msg["blocks"]
        ):
            raise DocumentRejected("invalid_messages")
        for part in msg["blocks"]:
            if not isinstance(part, dict):
                raise DocumentRejected("invalid_messages")
            block = {k: v for k, v in part.items() if v is not None and k != "weight"}
            if (
                block.get("type") == "text" or (thinking and role == "assistant" and block.get("type") == "thinking")
            ) and set(block) == {"type", "text"}:
                if not isinstance(block["text"], str):
                    raise DocumentRejected("invalid_messages")
            elif (
                role != "user"
                or block.get("type") != "image"
                or set(block) != {"type", "source"}
                or not isinstance(block["source"], dict)
                or not (
                    (block["source"].get("type") == "base64" and isinstance(block["source"].get("data"), str))
                    or (block["source"].get("type") == "bytes" and isinstance(block["source"].get("data"), bytes))
                )
            ):
                raise DocumentRejected("invalid_media")
    images = sft_images_of({"messages": messages}, strict=True)
    if not images or not all(raw.startswith(b"\x89PNG\r\n\x1a\n") for raw in images):
        raise DocumentRejected("invalid_media")
    return images


def _kimi_chat(sample, config, tokenizer, seq_len, *, image_audit=None):
    import torch

    from titaninfra.data.sft.dispatch import tokenize_sample

    if (
        config.history_policy is not None
        or config.max_turns is not None
        or (config.thinking_scale is not None and config.family != THINKING_2506)
        or config.thinking_mode is not None
        or config.sft_mask_mode != "manual"
    ):
        raise ValueError("Kimi messages require manual masking and a complete trajectory")
    if any(sample.get(k) for k in ("system", "tools", "thinking_intent")) or (
        config.message_mask is None and sample.get("loss_config")
    ):
        raise DocumentRejected("invalid_messages")
    messages = sample[config.messages_key]
    thinking = config.family == THINKING_2506
    if len(messages) != 2 or [m["role"] for m in messages] != ["user", "assistant"]:
        raise DocumentRejected("invalid_messages")
    scale = 1.0 if config.thinking_scale is None else config.thinking_scale
    if not 0 <= scale <= 1:
        raise ValueError("thinking_scale must be in [0,1]")
    overrides = {}
    if config.message_mask is not None:
        from titaninfra.data.sft.loss_policy import masked_messages

        messages, overrides = masked_messages(messages, config.message_mask, sample.get("loss_config"))
        if "tool_use" in overrides or (not thinking and "thinking" in overrides):
            raise ValueError(f"unsupported message_mask type_overrides for {config.family}")
    reply = messages[1]
    segments = _reply_blocks(reply, thinking, {"thinking": scale, **overrides})
    answer = "".join(text for text, _ in segments)
    if config.resolution_policy is None:
        user = messages[0]
        if set(user) - {"weight"} == {"role", "content"}:
            user = dict(role="user", blocks=[dict(type="text", text=user["content"])])
        if (
            set(user) - {"weight"} != {"role", "blocks"}
            or not user["blocks"]
            or any(set(b) - {"weight"} != {"type", "text"} or b["type"] != "text" for b in user["blocks"])
        ):
            raise DocumentRejected("invalid_messages")
        blocks = user["blocks"]
        images = []
    else:
        images = kimi_chat_images(messages, thinking=thinking)
        blocks = messages[0]["blocks"]
    wire = tokenizer.apply_chat_template(
        [dict(role="user", content=blocks), dict(role="assistant", content=answer)],
        tokenize=False,
        add_generation_prompt=False,
    )
    chunks = wire.split("<|media_pad|>")
    if len(chunks) != len(images) + 1:
        raise DocumentRejected("image_span")
    plan = None
    if images and config.image_budget is not None:
        from titaninfra.data.multimodal.image_budget import ImageBudgetExceeded, budget_image_bytes

        # The template above already contains one cell for each view plus
        # the entire response. Reserve all non-image tokens before resizing.
        measured = len(tokenizer.encode(wire, add_special_tokens=False))
        policy = config.resolution_policy
        try:
            images, plan = budget_image_bytes(
                images, config.image_budget, family="kimi_vl", token_limit=seq_len + 1,
                measure_tokens=lambda _: measured, min_pixels=policy.min_pixels, max_pixels=policy.max_pixels,
            )
        except ImageBudgetExceeded as exc:
            raise DocumentRejected("image_budget") from exc
        if plan is None or len(images) != len(chunks) - 1:
            raise ValueError("Kimi image budget did not preserve every view")
    decoded = [_decode(raw, config) for raw in images]
    grids = [tuple(grid.tolist()) for _, grid in decoded]
    parts = []
    pads = []
    for block in blocks:
        if block["type"] == "text":
            parts.append(block["text"])
        else:
            grid = grids[len(pads)]
            pads.append("<|media_pad|>" * (math.prod(grid) // 4))
            parts.append("<|media_start|>image<|media_content|>" + pads[-1] + "<|media_end|>")
    expanded = chunks[0] + "".join(p + c for p, c in zip(pads, chunks[1:], strict=True))
    encoded = tokenize_sample(
        {"messages": [dict(role="user", content="".join(parts)), dict(role="assistant", content=answer)]},
        tokenizer,
        family="kimi_vl",
        sft_mask_mode="manual",
    )
    if list(encoded.input_ids) != tokenizer.encode(expanded, add_special_tokens=False):
        raise DocumentRejected("image_span")
    if plan is not None:
        if grids != [decision.grid_thw for decision in plan.decisions]:
            raise ValueError("Kimi image grid disagrees with the image budget plan")
        expected_length = measured - len(images) + plan.visual_tokens
        if len(encoded.input_ids) != expected_length or expected_length > seq_len + 1:
            raise ValueError("Kimi rendered length disagrees with the image budget plan")
        if image_audit is not None:
            image_audit.update(plan.audit(), image_sha256=[hashlib.sha256(raw).hexdigest() for raw in images])
    if len(encoded.input_ids) > seq_len + 1:
        raise DocumentRejected("overlength")
    target = []
    weights = []
    for text, weight in [*segments, ("<|im_end|>", reply.get("weight", 1.0))]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        target.extend(ids)
        weights.extend([weight] * len(ids))
    start = len(encoded.input_ids) - len(target)
    if start < 0 or list(encoded.labels) != [-100] * start + target or list(encoded.input_ids[start:]) != target:
        raise DocumentRejected("unstable_weight_boundary")
    if not any(weights):
        raise DocumentRejected("empty_assistant")
    tokens = [
        (token, token if weight else -100, weight)
        for token, weight in zip(encoded.input_ids, [0.0] * start + weights, strict=True)
    ]
    if not decoded:
        return tokens
    return MMDoc(tokens=tokens, images=(torch.cat([pixels for pixels, _ in decoded]), grids))


def _document(data, config, tokenizer, seq_len, ordinal, *, image_audit=None):
    if config.data_type == "messages":
        sample = _messages(data, config.messages_key, family=config.family or config.tokenizer_name)
        if image_family(config) == "kimi_vl":
            messages = sample[config.messages_key]
            _kimi_weights(messages, tokenizer)
            if (
                (config.message_mask is not None and len(messages) == 2)
                or config.family == THINKING_2506
                or config.resolution_policy is not None
            ):
                return _kimi_chat(sample, config, tokenizer, seq_len, image_audit=image_audit)
            if (
                config.message_mask is None
                and config.sft_mask_mode == "manual"
                and any("weight" in b for m in messages for b in m.get("blocks", []))
            ):
                return _kimi_chat(sample, config, tokenizer, seq_len)
        document = next(
            _make_messages_doc_iter(
                [sample],
                tokenizer,
                config,
                seq_len,
                strict=True,
                ordinal=ordinal,
                decode=lambda raw: _decode(raw, config),
                image_audit=image_audit,
            )
        )
        if (config.family or config.tokenizer_name) == "qwen3" and "rl_replay" in sample:
            from titaninfra.data.sft.qwen_tool_replay import replay_document

            try:
                if isinstance(sample["rl_replay"], str):
                    sample["rl_replay"] = json.loads(sample["rl_replay"])
                document = replay_document(sample, config, tokenizer, document)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                raise DocumentRejected("invalid_qwen_tool_replay") from exc
            if len(document) > seq_len + 1:
                raise DocumentRejected("overlength")
        return document
    if config.resolution_policy is not None:
        return _interleaved(data, tokenizer, config, seq_len)
    text = data.get(config.text_key)
    if not isinstance(text, str):
        raise DocumentRejected("invalid_text")
    tokens = _encode_text_to_pairs(text, tokenizer, config.add_bos_eos)
    if not tokens:
        raise DocumentRejected("empty")
    return tokens


def _validate_window_args(config: StreamConfig, seq_len: int, epoch: int, start_ordinal: int) -> None:
    if any(type(v) is not int or v < 0 for v in (epoch, start_ordinal, seq_len)) or not seq_len:
        raise ValueError("invalid epoch, ordinal or sequence length")
    if (
        config.data_type == "messages"
        and config.resolution_policy is not None
        and config.pack_strategy.value != "full_sample"
        and not is_finite_record_stream(config)
    ):
        raise ValueError("image messages require full_sample or finite no_pack with choose or repeat")


def _business_id(data: dict) -> str | int | None:
    business_id = data.get("id")
    if business_id in (None, ""):
        business_id = data.get("sample_id")
    if business_id == "":
        business_id = None
    return business_id


@dataclass(frozen=True)
class SplitTextResult:
    """Text-stage tokenization result for one sample row."""

    occurrence: Occurrence
    business_id: str | int | None
    pre_error: tuple | None = None
    post_error: tuple | None = None
    prepared: Any | None = None
    alignment_messages: list | None = None


@dataclass(frozen=True)
class SplitImageResult:
    """Image-stage decode result for one sample row."""

    occurrence: Occurrence
    error: tuple | None = None
    decoded: list | None = None


def _reject_jsonl_media(row: RawRow, config: StreamConfig) -> None:
    if row.source_format == "jsonl" and config.resolution_policy is not None and row_has_media(row.data, config):
        raise ValueError(JSONL_MEDIA_ERROR)


def split_text_row(
    row: RawRow, occurrence: Occurrence, config: StreamConfig, tokenizer: Any, seq_len: int
) -> SplitTextResult:
    """Validate and tokenize the text side of one multimodal message row."""
    if getattr(config, "image_budget", None) is not None:
        raise ValueError("image_budget requires whole-row message encoding")
    _reject_jsonl_media(row, config)
    business_id = _business_id(row.data)
    family = config.family or config.tokenizer_name
    try:
        sample = _messages(row.data, config.messages_key, family=family)
        settings = _messages_settings(config, seq_len, strict=True)
        prepared_sample = _prepare_messages_row(sample, settings)
        if prepared_sample is None:
            raise DocumentRejected("invalid_messages")
    except Exception as exc:
        return SplitTextResult(occurrence, business_id, pre_error=pack_error(exc))
    try:
        messages = prepared_sample[settings.messages_key]
        sample_json, messages_post, loss_config = _prepare_messages_json(prepared_sample, messages, settings)
        prepared = prepare_tokenize_sample(
            sample_json,
            tokenizer,
            family=settings.family,
            max_length=None,
            loss_config=loss_config,
            sft_mask_mode=getattr(config, "sft_mask_mode", "auto"),
            history_policy=settings.history_policy,
            spatial_merge_size=settings.spatial_merge_size,
        )
    except Exception as exc:
        return SplitTextResult(occurrence, business_id, post_error=pack_error(exc))
    alignment = (
        messages_post
        if settings.validate_alignment and (occurrence.ordinal < 5 or occurrence.ordinal % 1000 == 0)
        else None
    )
    return SplitTextResult(occurrence, business_id, prepared=prepared, alignment_messages=alignment)


def message_image_sources(data: dict, config: StreamConfig, *, seq_len: int | None) -> list[bytes]:
    """Project the same ordered images for admission and split decode, before rendering tokens."""
    sample = _messages(data, config.messages_key, family=config.family or config.tokenizer_name)
    settings = _messages_settings(config, seq_len, strict=True)
    prepared_sample = _prepare_messages_row(sample, settings)
    if prepared_sample is None:
        raise DocumentRejected("invalid_messages")
    return _message_images_of(prepared_sample, settings)


@dataclass(frozen=True)
class SplitInterleavedText:
    """Text-side result of one structured interleaved row."""

    occurrence: Occurrence
    business_id: str | int | None
    segments: list[str] | None = None
    positions: list[int] | None = None
    error: tuple | None = None


@dataclass(frozen=True)
class SplitInterleavedImage:
    """Image-side result of one structured interleaved row."""

    occurrence: Occurrence
    decoded: list | None = None
    error: tuple | None = None


class ImageTask(NamedTuple):
    """A single medium. Resolve its stream settings on the executor."""

    occurrence: Occurrence
    index: int
    raw: bytes
    size: list | dict | None = None


@dataclass(frozen=True)
class ImageParts:
    """The owner retains the row layout and any projection failure."""

    occurrence: Occurrence
    images: tuple[tuple[bytes, list | dict | None], ...]
    error: tuple | None
    interleaved: bool

    def tasks(self) -> Iterator[ImageTask]:
        for i, (raw, size) in enumerate(self.images):
            yield ImageTask(self.occurrence, i, raw, size)

    def _result(self, *, decoded=None, error=None):
        result_type = SplitInterleavedImage if self.interleaved else SplitImageResult
        return result_type(self.occurrence, decoded=decoded, error=error)


def split_image_parts(row: RawRow, occurrence: Occurrence, config: StreamConfig, seq_len: int | None) -> ImageParts:
    """Project the same media as native row decode, without opening pixel buffers."""
    if getattr(config, "image_budget", None) is not None:
        raise ValueError("image_budget requires whole-row message encoding")
    _reject_jsonl_media(row, config)
    if (row.digest, row.index, config.resolve_stream_id()) != (
        occurrence.snapshot,
        occurrence.index,
        occurrence.stream_id,
    ):
        raise ValueError("native occurrence drift")
    interleaved = config.data_type == "text"
    try:
        if interleaved:
            images = tuple(_interleaved_sources(_interleaved_layout(row.data, config)))
        else:
            images = tuple((raw, None) for raw in message_image_sources(row.data, config, seq_len=seq_len))
    except Exception as exc:
        return ImageParts(occurrence, (), pack_error(exc), interleaved)
    return ImageParts(occurrence, images, None, interleaved)


def decode_image_part(raw: bytes, config: StreamConfig, size=None):
    """Preserve the native decoder's deterministic transforms and error types."""
    try:
        return _decode(raw, config, size), None
    except Exception as exc:
        return None, pack_error(exc)


def decode_image_task(task: ImageTask, config: StreamConfig):
    """Keep the occurrence and media index independent of executor and completion order."""
    if task.occurrence.stream_id != config.resolve_stream_id():
        raise ValueError("image task stream mismatch")
    return task.occurrence, task.index, decode_image_part(task.raw, config, task.size)


def join_image_parts(
    parts: ImageParts, results: Iterable[tuple[Occurrence, int, tuple]]
) -> SplitImageResult | SplitInterleavedImage:
    """Check the delivery before selecting the first error in original media order."""
    ordered = {}
    for occurrence, index, (image, error) in results:
        if occurrence != parts.occurrence:
            raise ValueError("native occurrence drift")
        if type(index) is not int or not 0 <= index < len(parts.images) or index in ordered:
            raise ValueError("invalid or duplicate image index")
        if (image is None) == (error is None):
            raise ValueError("invalid image task result")
        ordered[index] = (image, error)
    if parts.error is not None:
        return parts._result(error=parts.error)
    if len(ordered) != len(parts.images):
        raise ValueError("missing image task result")
    decoded = []
    for i in range(len(ordered)):
        image, error = ordered[i]
        if error is not None:
            return parts._result(error=error)
        decoded.append(image)
    return parts._result(decoded=decoded)


def _decode_row_parts(parts: ImageParts, config: StreamConfig):
    """On one worker, stop opening images after the first failure as before."""
    results = []
    for task in parts.tasks():
        image, error = decode_image_part(task.raw, config, task.size)
        if error is not None:
            return parts._result(error=error)
        results.append((task.occurrence, task.index, (image, error)))
    return join_image_parts(parts, results)


def split_image_row(row: RawRow, occurrence: Occurrence, config: StreamConfig, seq_len: int) -> SplitImageResult:
    """Extract and decode every image of one multimodal message row."""
    return _decode_row_parts(split_image_parts(row, occurrence, config, seq_len), config)


def split_interleaved_text_row(row: RawRow, occurrence: Occurrence, config: StreamConfig) -> SplitInterleavedText:
    """Parse an interleaved row and keep only its text side.

    The segments and the insertion points are stored apart from the media, so
    the text side never waits for the images.
    """
    _reject_jsonl_media(row, config)
    try:
        layout = _interleaved_layout(row.data, config)
    except Exception as exc:
        return SplitInterleavedText(occurrence, _business_id(row.data), error=pack_error(exc))
    return SplitInterleavedText(
        occurrence,
        _business_id(row.data),
        segments=list(layout.segments),
        positions=list(layout.positions),
    )


def split_interleaved_image_row(row: RawRow, occurrence: Occurrence, config: StreamConfig) -> SplitInterleavedImage:
    """Decode every medium of a structured interleaved row."""
    return _decode_row_parts(split_image_parts(row, occurrence, config, None), config)


def split_interleaved_finish(
    config: StreamConfig,
    tokenizer: Any,
    occurrence: Occurrence,
    business_id: str | int | None,
    text: SplitInterleavedText,
    image: SplitInterleavedImage,
    *,
    seq_len: int | None = None,
    continuous_interleaved: bool = False,
) -> Outcome:
    """Merge the text and image sides of one structured interleaved row."""
    if text.occurrence != occurrence or image.occurrence != occurrence or text.business_id != business_id:
        raise ValueError("native occurrence drift")
    if continuous_interleaved:
        check_interleaved_stream(config)
        if type(seq_len) is not int or seq_len < 1:
            raise ValueError("continuous interleaved chunks require a positive sequence length")
    reason = doc = None
    chunks = ()
    try:
        if text.error is not None:
            raise unpack_error(text.error)
        if image.error is not None:
            raise unpack_error(image.error)
        if text.segments is None or text.positions is None or image.decoded is None:
            raise ValueError("split row state missing")
        doc = _assemble_interleaved(
            text.segments,
            text.positions,
            image.decoded,
            tokenizer,
            config,
            _interleaved_vocabulary(tokenizer, config),
            None if continuous_interleaved else seq_len,
        )
        chunks = _validate_vision(doc, tokenizer, chunk_width=seq_len if continuous_interleaved else None)
    except DocumentRejected as exc:
        doc = None
        reason = str(exc)
    except TruncatedToEmptyError:
        reason = "truncated_to_empty"
    except EmptyAssistantError:
        reason = "empty_assistant"
    except InvalidSampleError:
        reason = "invalid_sample"
    except Exception as exc:
        exc.add_note(f"{occurrence!r} business_id={business_id!r}")
        raise
    return Outcome(occurrence, business_id, reason, _digest(occurrence, business_id, reason, doc), doc, chunks)


def split_finish_window(
    config: StreamConfig,
    tokenizer: Any,
    groups: Sequence[Sequence[Occurrence]],
    text_groups: Sequence[Sequence[SplitTextResult]],
    image_groups: Sequence[Sequence[SplitImageResult]],
    seq_len: int,
) -> list[list[Outcome]]:
    """Join per-row text and image results on the text domain and admit docs."""
    out_groups: list[list[Outcome]] = []
    for occs, text_group, image_group in zip(groups, text_groups, image_groups, strict=True):
        if len(text_group) != len(occs) or len(image_group) != len(occs):
            raise ValueError("native occurrence drift")
        if occs:
            _validate_window_args(config, seq_len, occs[0].epoch, occs[0].ordinal)
        outcomes: list[Outcome] = []
        for occurrence, text_result, image_result in zip(occs, text_group, image_group, strict=True):
            business_id = text_result.business_id
            if text_result.occurrence != occurrence or image_result.occurrence != occurrence:
                raise ValueError("native occurrence drift")
            reason = doc = None
            try:
                if text_result.pre_error is not None:
                    raise unpack_error(text_result.pre_error)
                if image_result.error is not None:
                    raise unpack_error(image_result.error)
                if text_result.post_error is not None:
                    raise unpack_error(text_result.post_error)
                if text_result.prepared is None or image_result.decoded is None:
                    raise ValueError("split row state missing")
                settings = _messages_settings(config, seq_len, strict=True)
                encoded = finish_tokenize_sample(text_result.prepared, tokenizer, image_result.decoded)
                input_ids = encoded.input_ids
                labels = encoded.labels
                loss_weights = encoded.loss_weights
                rejection = settings.rejection_reason(encoded)
                if rejection:
                    raise DocumentRejected(rejection)
                if settings.validate_alignment and text_result.alignment_messages is not None:
                    from titaninfra.data.sft.alignment_check import validate_hf_alignment

                    validate_hf_alignment(text_result.alignment_messages, input_ids, tokenizer)
                if encoded.pixel_values is not None:
                    if loss_weights is not None and not settings.mini:
                        raise NotImplementedError(
                            f"[{settings.sid}] VLM SFT + per-token loss_weights 尚未支持"
                            "（图流用 sft_mask_mode=auto，无 type_overrides/thinking_scale）"
                        )
                    doc = MMDoc(
                        tokens=list(zip(input_ids, labels, loss_weights, strict=settings.strict))
                        if loss_weights is not None
                        else list(zip(input_ids, labels, strict=settings.strict)),
                        images=(encoded.pixel_values, encoded.grid_thw),
                    )
                elif loss_weights is not None:
                    doc = [
                        (tid, lbl, w) for tid, lbl, w in zip(input_ids, labels, loss_weights, strict=settings.strict)
                    ]
                else:
                    doc = list(zip(input_ids, labels, strict=settings.strict))
                if settings.resolution_policy is not None:
                    _validate_vision(doc, tokenizer)
            except DocumentRejected as exc:
                doc = None
                reason = str(exc)
            except TruncatedToEmptyError:
                reason = "truncated_to_empty"
            except EmptyAssistantError:
                reason = "empty_assistant"
            except InvalidSampleError:
                reason = "invalid_sample"
            except Exception as exc:
                exc.add_note(f"{occurrence!r} business_id={business_id!r}")
                raise
            outcomes.append(
                Outcome(occurrence, business_id, reason, _digest(occurrence, business_id, reason, doc), doc)
            )
        out_groups.append(outcomes)
    return out_groups


def unsupported_media_reason(data, config) -> str | None:
    """Return why this row's medium cannot be read, or None when it can.

    The message shape decides it: a structured image block carries its bytes
    under ``source`` (``type: bytes`` or ``type: base64``), while a flat
    ``image``/``image_url``/``media_bytes`` field inlines the bytes in the
    message, which no family decodes. Both the admission gate and the
    document layer call this, so a row is never rejected by one and accepted
    by the other.
    """
    reject_video(data)
    if config.data_type != "messages":
        return None
    reason = None
    for part in message_parts(data.get(config.messages_key)):
        if video_media(part) or video_media(part.get("source")):
            raise ValueError("unsupported video in message blocks")
        if config.resolution_policy is None or part.get("source") is not None:
            continue
        if part.get("type") in ("image", "image_url", "input_image", "media") or any(
            part.get(k) is not None for k in ("image", "image_url", "media_bytes", "image_base64")
        ):
            reason = "unsupported encoded message media"
    return reason


def process_window(
    rows: Sequence[RawRow],
    config: StreamConfig,
    tokenizer: Any,
    *,
    seq_len: int,
    epoch: int,
    start_ordinal: int,
    image_budget_audit: Callable[[dict], None] | None = None,
    continuous_interleaved: bool = False,
) -> list[Outcome]:
    """Process a contiguous logical draw range; ordinal counts rejected draws too.

    Pass the effective text tokenizer or HF message tokenizer for this stream.
    A null reason means admission. Release documents after packing the window.
    """
    _validate_window_args(config, seq_len, epoch, start_ordinal)
    if continuous_interleaved:
        check_interleaved_stream(config)
    if image_budget_audit is not None and config.image_budget is None:
        raise ValueError("image budget audit requires an explicit image budget")
    sid = config.resolve_stream_id()
    for row in rows:
        _validate_projection(row, config)
    results = []
    for ordinal, row in enumerate(rows, start_ordinal):
        occurrence = Occurrence(row.digest, sid, epoch, ordinal, row.index)
        business_id = _business_id(row.data)
        reason = doc = None
        chunks = ()
        audit = {} if image_budget_audit is not None else None
        try:
            _reject_jsonl_media(row, config)
            # Reject an unreadable medium before decoding, with the same
            # reason the admission gate uses, so both paths agree.
            unsupported = unsupported_media_reason(row.data, config)
            if unsupported is not None:
                raise DocumentRejected(unsupported)
            if continuous_interleaved:
                doc = _interleaved(row.data, tokenizer, config, None)
            elif audit is None:
                doc = _document(row.data, config, tokenizer, seq_len, ordinal)
            else:
                doc = _document(row.data, config, tokenizer, seq_len, ordinal, image_audit=audit)
            if config.resolution_policy is not None:
                chunks = _validate_vision(doc, tokenizer, chunk_width=seq_len if continuous_interleaved else None)
        except DocumentRejected as exc:
            doc = None
            reason = str(exc)
        except TruncatedToEmptyError:
            reason = "truncated_to_empty"
        except EmptyAssistantError:
            reason = "empty_assistant"
        except InvalidSampleError:
            reason = "invalid_sample"
        except Exception as exc:
            exc.add_note(f"{occurrence!r} business_id={business_id!r}")
            raise
        result = Outcome(occurrence, business_id, reason, _digest(occurrence, business_id, reason, doc), doc, chunks)
        if image_budget_audit is not None and reason is None and audit:
            image_budget_audit(
                {
                    "schema_version": 1,
                    "occurrence": occurrence._asdict(),
                    "business_id": business_id,
                    "document_sha256": result.digest,
                    "encoded_tokens": len(doc.tokens),
                    "image_budget": audit,
                }
            )
        results.append(result)
    return results
