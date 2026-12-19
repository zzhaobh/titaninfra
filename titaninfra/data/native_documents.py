"""Native document encoding shared by storage adapters."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from titaninfra.data.packer import MMDoc, PackMode, strategy_to_pack_mode
from titaninfra.data.schema import InvalidSampleError, sample_identity

if TYPE_CHECKING:
    from torchtitan.components.tokenizer import BaseTokenizer

    from titaninfra.config.data import StreamConfig
logger = logging.getLogger(__name__)


class DocumentRejected(InvalidSampleError):
    """A stable record disposition for callers requiring one result per input."""


def _encode_text_to_pairs(
    text: str,
    tokenizer: BaseTokenizer,
    add_bos_eos: bool = False,
) -> list[tuple[int, int]]:
    """Encode text to pairs."""
    tokens = tokenizer.encode(text, add_bos=add_bos_eos, add_eos=add_bos_eos)
    if 200054 in tokens and tokenizer.token_to_id("<|unused_200054|>") == 200054:
        raise InvalidSampleError("reserved image ID 200054 in pretrain text")
    return [(t, t) for t in tokens]


def _make_messages_doc_iter(
    streaming_ds,
    hf_tokenizer,
    stream_cfg: StreamConfig,
    seq_len: int,
    image_decode_workers: int | None = None,
    *,
    strict: bool = False,
    ordinal: int = 0,
    decode: Callable | None = None,
) -> Iterator[list[tuple[int, int]] | list[tuple[int, int, float]] | MMDoc]:
    """Create the configured objects."""
    from titaninfra.data.sft.assembler import TruncatedToEmptyError
    from titaninfra.data.sft.dispatch import tokenize_sample

    mask = getattr(stream_cfg, "message_mask", None)
    messages_key = stream_cfg.messages_key
    max_turns = getattr(stream_cfg, "max_turns", None)
    thinking_scale = getattr(stream_cfg, "thinking_scale", None)
    thinking_mode = getattr(stream_cfg, "thinking_mode", None)
    validate_alignment = getattr(stream_cfg, "validate_template_alignment", False)
    _alignment_checked = ordinal

    sid = stream_cfg.resolve_stream_id()
    _family = getattr(stream_cfg, "family", None) or getattr(stream_cfg, "tokenizer_name", None)
    if not _family:
        raise ValueError(
            f"[{sid}] StreamConfig.family 与 tokenizer_name 均未设置，"
            "无法路由到 SFT encoder。请显式设置 family（如 'qwen3' / 'llama3' / 'gemma4'）。"
        )
    _resolution_policy = getattr(stream_cfg, "resolution_policy", None)
    _spatial_merge_size = 2 if _resolution_policy is not None else None
    _truncate_at_last_segment = getattr(stream_cfg, "truncate_at_last_segment", False)
    mini = _family == "inkling2_loop"
    # An untruncated Grain Kimi trajectory can keep the final next-token target.
    kimi_full = strict and _family == "kimi_vl" and not _truncate_at_last_segment
    full_sample_limit = seq_len + 1 if mini or kimi_full else seq_len
    _is_full_sample = strategy_to_pack_mode(stream_cfg.pack_strategy.value) == PackMode.SFT
    if _is_full_sample:
        _max_len = seq_len + 1 if _truncate_at_last_segment else None
    else:
        _max_len = seq_len

    history_policy = getattr(stream_cfg, "history_policy", None)

    if mask is not None and _family not in {"qwen3", "inkling2_loop", "kimi_vl"}:
        raise ValueError(f"message_mask unsupported for native {_family}")

    def prepared_rows():
        for sample in streaming_ds:
            raw = sample.get(messages_key)
            try:
                messages = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(messages, list) or not messages:
                    raise InvalidSampleError("messages must be a nonempty list")
                if mini:
                    from titaninfra.data.sft.message_converter import resolve_tool_names, to_ir_messages

                    messages = to_ir_messages(messages, family=_family)
                    sample = dict(sample)
                    for key, expected in (("tools", list), ("thinking_intent", dict), ("loss_config", dict)):
                        value = sample.get(key)
                        if value is None or value == "":
                            continue
                        value = json.loads(value) if isinstance(value, str) else value
                        if not isinstance(value, expected):
                            raise InvalidSampleError(f"invalid {key}: expected {expected.__name__}")
                        sample[key] = value
                    if max_turns is not None:
                        messages = resolve_tool_names(_truncate_turns(messages, max_turns), messages)
                elif max_turns is not None:
                    messages = _truncate_turns(messages, max_turns)
                if _resolution_policy is None and any(
                    isinstance(m, dict)
                    and any(
                        isinstance(b, dict) and b.get("type") in ("image", "image_url", "input_image")
                        for key in ("blocks", "content")
                        for b in (m.get(key) if isinstance(m.get(key), list) else ())
                    )
                    for m in messages
                ):
                    raise InvalidSampleError("image block requires resolution_policy")
            except (json.JSONDecodeError, InvalidSampleError) as exc:
                if strict:
                    raise DocumentRejected("invalid_messages") from exc
                if mini:
                    raise InvalidSampleError(f"[{sid}] id={sample_identity(sample)}: {exc}") from exc
                logger.warning("[%s] id=%s skipping malformed messages: %s", sid, sample_identity(sample), exc)
                continue
            yield {**sample, messages_key: messages}

    if _resolution_policy is not None:
        from titaninfra.data.multimodal.decode_pool import ImageDecodePool
        from titaninfra.data.multimodal.image_processor import sft_images_of

        def images_of(sample):
            messages = sample[messages_key]
            if history_policy is not None:
                from titaninfra.data.schema import ImageBlock
                from titaninfra.data.sft.normalize import from_sft_sample

                view = from_sft_sample({"messages": messages, "history_policy": history_policy})
                messages = [
                    {
                        "blocks": [
                            {"type": "image", "source": b.source}
                            for m in view.messages
                            for b in m.blocks
                            if isinstance(b, ImageBlock)
                        ]
                    }
                ]
            return sft_images_of({"messages": messages}, strict=mini or strict)

        def _sample_source_gen():
            if decode is not None:
                for row in prepared_rows():
                    yield row, [decode(raw) for raw in images_of(row)]
                return
            with ImageDecodePool(
                workers=image_decode_workers,
                preprocess_kwargs={
                    "family": _family,
                    "min_pixels": _resolution_policy.min_pixels,
                    "max_pixels": _resolution_policy.max_pixels,
                    "spatial_merge_size": _spatial_merge_size,
                },
            ) as pool:
                yield from pool.map_docs(prepared_rows(), images_of)

        _sample_source = _sample_source_gen()
    else:
        _sample_source = ((s, None) for s in prepared_rows())

    excluded = 0
    for sample, _decoded in _sample_source:
        messages = sample[messages_key]
        lc_raw = sample.get("loss_config", "")
        loss_config = None
        if lc_raw:
            try:
                loss_config = json.loads(lc_raw) if isinstance(lc_raw, str) else lc_raw
            except json.JSONDecodeError:
                if mask is not None:
                    raise DocumentRejected("invalid_loss_config") from None
                logger.warning(
                    "[%s] malformed loss_config JSON, ignoring (thinking_scale/type_overrides will not apply). raw=%r",
                    sid,
                    str(lc_raw)[:200],
                )
                loss_config = None

        if mask is not None:
            from titaninfra.data.sft.loss_policy import masked_messages

            messages, overrides = masked_messages(messages, mask, loss_config)
            if _family == "kimi_vl":
                from titaninfra.config.message_mask import block_multiplier

                if {"tool_use", "thinking"} & overrides.keys() or sample.get("tools") not in (None, "", [], "[]"):
                    raise ValueError("kimi_vl native message_mask does not support tools or thinking")
                if block_multiplier("text", None, overrides) != 1.0:
                    raise ValueError("kimi_vl native message_mask requires text multiplier 1")
                for msg in messages:
                    if msg.get("tool_calls") or msg.get("reasoning_content") or msg["role"] == "tool":
                        raise ValueError("kimi_vl native message_mask requires plain text")
                    for block in msg.get("blocks", []):
                        if block.get("type") != "text" or block_multiplier("text", block.get("weight")) != 1.0:
                            raise ValueError("kimi_vl native message_mask requires unit-weight text blocks")
            loss_config = {**(loss_config or {}), "type_overrides": overrides}
        if thinking_scale is not None:
            if loss_config is None:
                loss_config = {}
            loss_config.setdefault("type_overrides", {})["thinking"] = thinking_scale

        system_raw = sample.get("system", "")
        system = system_raw if system_raw else None

        tools_raw = sample.get("tools", "")
        tools = None
        if tools_raw:
            try:
                tools = json.loads(tools_raw) if isinstance(tools_raw, str) else tools_raw
            except (json.JSONDecodeError, TypeError):
                logger.warning(
                    "[%s] malformed tools JSON, ignoring (tool declarations will not be rendered). raw=%r",
                    sid,
                    str(tools_raw)[:200],
                )
                tools = None

        sample_json = {"messages": messages, "system": system, "tools": tools}

        if thinking_mode is not None or sample.get("thinking_intent"):
            ti_raw = sample.get("thinking_intent", None)
            if isinstance(ti_raw, str) and ti_raw:
                try:
                    ti = json.loads(ti_raw)
                except json.JSONDecodeError:
                    logger.warning(
                        "[%s] malformed thinking_intent JSON, overriding mode from StreamConfig only. raw=%r",
                        sid,
                        str(ti_raw)[:200],
                    )
                    ti = {}
            elif isinstance(ti_raw, dict):
                ti = dict(ti_raw)
            else:
                ti = {}
            if thinking_mode is not None:
                ti["mode"] = thinking_mode
            sample_json["thinking_intent"] = ti

        try:
            encoded = tokenize_sample(
                sample_json,
                hf_tokenizer,
                family=_family,
                max_length=_max_len,
                loss_config=loss_config,
                truncate_at_last_segment=_truncate_at_last_segment,
                sft_mask_mode=getattr(stream_cfg, "sft_mask_mode", "auto"),
                history_policy=history_policy,
                spatial_merge_size=_spatial_merge_size,
                decoded_images=_decoded,
            )
        except (TruncatedToEmptyError, InvalidSampleError) as exc:
            if strict:
                raise
            excluded += 1
            logger.warning("[%s] id=%s excluded=%d: %s", sid, sample_identity(sample), excluded, exc)
            continue
        input_ids = encoded.input_ids
        labels = encoded.labels
        loss_weights = encoded.loss_weights

        # Verified replay removes template-only tokens before enforcing the document limit.
        replay = strict and _family == "qwen3" and "rl_replay" in sample and not _truncate_at_last_segment
        if not input_ids or (_is_full_sample and not replay and len(input_ids) > full_sample_limit):
            if strict:
                raise DocumentRejected("overlength" if input_ids else "empty")
            excluded += 1
            logger.warning(
                "[%s] id=%s excluded=%d: full_sample length=%d, limit=%d before shift",
                sid,
                sample_identity(sample),
                excluded,
                len(input_ids),
                full_sample_limit,
            )
            continue

        if validate_alignment and (_alignment_checked < 5 or _alignment_checked % 1000 == 0):
            from titaninfra.data.sft.alignment_check import validate_hf_alignment

            validate_hf_alignment(messages, input_ids, hf_tokenizer)
        _alignment_checked += 1

        if encoded.pixel_values is not None:
            if loss_weights is not None and not mini:
                raise NotImplementedError(
                    f"[{sid}] VLM SFT + per-token loss_weights 尚未支持"
                    "（图流用 sft_mask_mode=auto，无 type_overrides/thinking_scale）"
                )
            yield MMDoc(
                tokens=list(zip(input_ids, labels, loss_weights, strict=strict))
                if loss_weights is not None
                else list(zip(input_ids, labels, strict=strict)),
                images=(encoded.pixel_values, encoded.grid_thw),
            )
        elif loss_weights is not None:
            yield [(tid, lbl, w) for tid, lbl, w in zip(input_ids, labels, loss_weights, strict=strict)]
        else:
            yield list(zip(input_ids, labels, strict=strict))


def _truncate_turns(messages: list[dict], max_turns: int) -> list[dict]:
    """Truncate turns."""
    system_msgs = [m for m in messages if m.get("role") == "system"]
    non_system = [m for m in messages if m.get("role") != "system"]

    if len(non_system) <= max_turns:
        return messages

    truncated_non_system = non_system[-max_turns:]
    return system_msgs + truncated_non_system
