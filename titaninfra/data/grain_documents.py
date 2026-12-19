"""Ordered, pre-shift document admission for one indexed source window."""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import msgspec
from PIL import Image, UnidentifiedImageError

from titaninfra.config.data import StreamConfig
from titaninfra.config.message_mask import block_multiplier
from titaninfra.data.grain_sources import RawRow
from titaninfra.data.message_family import THINKING_2506
from titaninfra.data.multimodal.image_processor import preprocess_image
from titaninfra.data.multimodal.mm_doc_iter import _build_interleaved_doc, _resolve_vision_token_ids
from titaninfra.data.multimodal.mml import _IMG_MARKER_RE, parse_mml_text
from titaninfra.data.native_documents import DocumentRejected, _encode_text_to_pairs, _make_messages_doc_iter
from titaninfra.data.packer import MMDoc
from titaninfra.data.schema import InvalidSampleError, Message, ThinkingIntent
from titaninfra.data.sft.assembler import TruncatedToEmptyError
from titaninfra.data.sft.dispatch import EmptyAssistantError

Document = list[tuple[int, int]] | list[tuple[int, int, float]] | MMDoc


class Occurrence(NamedTuple):
    snapshot: str
    stream_id: str
    epoch: int
    ordinal: int
    index: int


@dataclass(frozen=True)
class Outcome:
    occurrence: Occurrence
    business_id: str | int | None
    reason: str | None
    digest: str
    document: Document | None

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
            allowed = ("text", "thinking") if assistant else ("text",)
            if not content or any(
                part["type"] not in allowed or not isinstance(part.get("text"), str) for part in content
            ):
                raise DocumentRejected("invalid_messages")
            if assistant and any(part["type"] == "thinking" or part.get("weight") is not None for part in content):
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
        return preprocess_image(raw, family=family, min_pixels=policy.min_pixels, max_pixels=policy.max_pixels)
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


def _image_header(tokenizer):
    vocab = tokenizer.get_vocab()
    if "<|media_pad|>" not in vocab:
        return ()
    image = (
        tokenizer.encode("image", add_special_tokens=False)
        if hasattr(tokenizer, "convert_tokens_to_ids")
        else tokenizer.encode("image", add_bos=False, add_eos=False)
    )
    return (*image, vocab["<|media_content|>"])


def _interleaved(data, tokenizer, config, seq_len):
    ids = _resolve_vision_token_ids(tokenizer)
    header = _image_header(tokenizer)
    if bool(header) != (image_family(config) == "kimi_vl"):
        raise ValueError("image family and tokenizer mismatch")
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
    decoded = [_decode(raw, config, None if sizes is None else sizes[i]) for i, raw in enumerate(images)]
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
    if len(doc.tokens) > seq_len + 1:
        raise DocumentRejected("overlength")
    return doc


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


def _validate_vision(doc, tokenizer):
    start, pad, end = _resolve_vision_token_ids(tokenizer)
    tokens = doc.tokens if isinstance(doc, MMDoc) else doc
    pixels, grids = doc.images if isinstance(doc, MMDoc) else (None, [])
    merge = 1 if pad == 200054 else 2
    reserved = (start, pad) if pad == 200054 else (start, pad, end)
    header = _image_header(tokenizer)
    if header:
        reserved += (header[-1],)
    cursor = patches = 0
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
        cursor += len(span)
    if any(t[0] in reserved for t in tokens[cursor:]):
        raise DocumentRejected("image_span")
    if patches != (0 if pixels is None else pixels.shape[0]):
        raise ValueError("image patch count mismatch")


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
                or block["source"].get("type") != "base64"
                or not isinstance(block["source"].get("data"), str)
            ):
                raise DocumentRejected("invalid_media")
    images = sft_images_of({"messages": messages}, strict=True)
    if not images or not all(raw.startswith(b"\x89PNG\r\n\x1a\n") for raw in images):
        raise DocumentRejected("invalid_media")
    return images


def _kimi_chat(sample, config, tokenizer, seq_len):
    import torch

    from titaninfra.data.sft.dispatch import tokenize_sample

    if (
        config.history_policy is not None
        or config.max_turns is not None
        or config.truncate_at_last_segment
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
        decoded = []
    else:
        images = kimi_chat_images(messages, thinking=thinking)
        decoded = [_decode(raw, config) for raw in images]
        blocks = messages[0]["blocks"]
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
    wire = tokenizer.apply_chat_template(
        [dict(role="user", content=blocks), dict(role="assistant", content=answer)],
        tokenize=False,
        add_generation_prompt=False,
    )
    chunks = wire.split("<|media_pad|>")
    if len(chunks) != len(grids) + 1:
        raise DocumentRejected("image_span")
    expanded = chunks[0] + "".join(p + c for p, c in zip(pads, chunks[1:], strict=True))
    encoded = tokenize_sample(
        {"messages": [dict(role="user", content="".join(parts)), dict(role="assistant", content=answer)]},
        tokenizer,
        family="kimi_vl",
        sft_mask_mode="manual",
    )
    if list(encoded.input_ids) != tokenizer.encode(expanded, add_special_tokens=False):
        raise DocumentRejected("image_span")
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


def _document(data, config, tokenizer, seq_len, ordinal):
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
                return _kimi_chat(sample, config, tokenizer, seq_len)
            if config.message_mask is None and config.sft_mask_mode == "manual" and any(
                "weight" in b for m in messages for b in m.get("blocks", [])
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
            )
        )
        if config.family == "qwen3" and "rl_replay" in sample:
            from titaninfra.data.sft.qwen_tool_replay import replay_document

            try:
                if isinstance(sample["rl_replay"], str):
                    sample["rl_replay"] = json.loads(sample["rl_replay"])
                document = replay_document(sample, config, tokenizer, document)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                raise DocumentRejected("invalid_qwen_tool_replay") from exc
            if config.pack_strategy.value == "full_sample" and len(document) > seq_len + 1:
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


def process_window(
    rows: Sequence[RawRow], config: StreamConfig, tokenizer: Any, *, seq_len: int, epoch: int, start_ordinal: int
) -> list[Outcome]:
    """Process a contiguous logical draw range; ordinal counts rejected draws too.

    Pass the effective text tokenizer or HF message tokenizer for this stream.
    A null reason means admission. Release documents after packing the window.
    """
    if any(type(v) is not int or v < 0 for v in (epoch, start_ordinal, seq_len)) or not seq_len:
        raise ValueError("invalid epoch, ordinal or sequence length")
    sid = config.resolve_stream_id()
    if (
        config.data_type == "messages"
        and config.resolution_policy is not None
        and config.pack_strategy.value != "full_sample"
    ):
        raise ValueError("image messages require full_sample")
    for row in rows:
        _validate_projection(row, config)
    results = []
    for ordinal, row in enumerate(rows, start_ordinal):
        occurrence = Occurrence(row.digest, sid, epoch, ordinal, row.index)
        business_id = row.data.get("id")
        if business_id in (None, ""):
            business_id = row.data.get("sample_id")
        if business_id == "":
            business_id = None
        reason = doc = None
        try:
            doc = _document(row.data, config, tokenizer, seq_len, ordinal)
            if config.resolution_policy is not None:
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
        results.append(Outcome(occurrence, business_id, reason, _digest(occurrence, business_id, reason, doc), doc))
    return results
