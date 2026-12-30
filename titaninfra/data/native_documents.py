"""Native document encoding shared by storage adapters."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import msgspec

from titaninfra.data.packer import MMDoc
from titaninfra.data.schema import InvalidSampleError, is_user_query, sample_identity

if TYPE_CHECKING:
    from torchtitan.components.tokenizer import BaseTokenizer

    from titaninfra.config import ImageBudgetConfig, StreamConfig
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
    if 200054 in tokens:
        # TorchTitan exposes point lookup directly. Grain text processors
        # keep it on the encoder, where this ID can also be ordinary text.
        lookup = getattr(tokenizer, "token_to_id", None) or tokenizer.encoder.token_to_id
        if lookup("<|unused_200054|>") == 200054:
            raise InvalidSampleError("reserved image ID 200054 in pretrain text")
    return [(t, t) for t in tokens]


@dataclass(frozen=True)
class MessagesSettings:
    """Resolved per-stream options for native message encoding."""

    mask: object | None
    messages_key: str
    max_turns: int | None
    thinking_scale: float | None
    thinking_mode: str | None
    validate_alignment: bool
    sid: str
    family: str
    resolution_policy: object | None
    image_budget: ImageBudgetConfig | None
    spatial_merge_size: int | None
    mini: bool
    seq_len: int | None
    history_policy: object | None
    strict: bool

    @property
    def full_sample_limit(self) -> int:
        if self.seq_len is None:
            raise ValueError("Image admission has no sequence length for message encoding")
        # The final rendered token is a prediction target only, for every SFT family.
        return self.seq_len + 1

    def rejection_reason(self, encoded, *, replay: bool = False) -> str | None:
        """Check complete SFT samples before either worker path packs them."""
        n = len(encoded.input_ids)
        if len(encoded.labels) != n:
            raise ValueError("SFT input and label lengths differ")
        if not n:
            return "empty"
        if not replay and n > self.full_sample_limit:
            return "overlength"
        # Index 0 has no preceding input. Most responses end with a supervised stop token.
        if not any(encoded.labels[i] != -100 for i in range(n - 1, 0, -1)):
            return "no_supervision"
        return None


def _messages_settings(stream_cfg: StreamConfig, seq_len: int | None, *, strict: bool) -> MessagesSettings:
    mask = getattr(stream_cfg, "message_mask", None)
    messages_key = stream_cfg.messages_key
    max_turns = getattr(stream_cfg, "max_turns", None)
    thinking_scale = getattr(stream_cfg, "thinking_scale", None)
    thinking_mode = getattr(stream_cfg, "thinking_mode", None)
    validate_alignment = getattr(stream_cfg, "validate_template_alignment", False)
    image_budget = getattr(stream_cfg, "image_budget", None)
    if image_budget is not None and validate_alignment:
        raise ValueError("image_budget is incompatible with tokenizer-only validate_template_alignment")
    sid = stream_cfg.resolve_stream_id()
    family = getattr(stream_cfg, "family", None) or getattr(stream_cfg, "tokenizer_name", None)
    if not family:
        raise ValueError(
            f"[{sid}] StreamConfig.family 与 tokenizer_name 均未设置，"
            "无法路由到 SFT encoder。请显式设置 family（如 'qwen3' / 'llama3' / 'gemma4'）。"
        )
    resolution_policy = getattr(stream_cfg, "resolution_policy", None)
    spatial_merge_size = 2 if resolution_policy is not None else None
    history_policy = getattr(stream_cfg, "history_policy", None)
    if mask is not None and family not in {"qwen3", "inkling2_loop", "kimi_vl"}:
        raise ValueError(f"message_mask unsupported for native {family}")
    return MessagesSettings(
        mask=mask,
        messages_key=messages_key,
        max_turns=max_turns,
        thinking_scale=thinking_scale,
        thinking_mode=thinking_mode,
        validate_alignment=validate_alignment,
        sid=sid,
        family=family,
        resolution_policy=resolution_policy,
        image_budget=image_budget,
        spatial_merge_size=spatial_merge_size,
        mini=family == "inkling2_loop",
        seq_len=seq_len,
        history_policy=history_policy,
        strict=strict,
    )


def _prepare_messages_row(sample: dict, settings: MessagesSettings) -> dict | None:
    raw = sample.get(settings.messages_key)
    try:
        messages = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(messages, list) or not messages:
            raise InvalidSampleError("messages must be a nonempty list")
        if settings.mini:
            from titaninfra.data.sft.message_converter import resolve_tool_names, to_ir_messages

            messages = to_ir_messages(messages, family=settings.family)
            sample = dict(sample)
            for key, expected in (("tools", list), ("thinking_intent", dict), ("loss_config", dict)):
                value = sample.get(key)
                if value is None or value == "":
                    continue
                value = json.loads(value) if isinstance(value, str) else value
                if not isinstance(value, expected):
                    raise InvalidSampleError(f"invalid {key}: expected {expected.__name__}")
                sample[key] = value
            if settings.max_turns is not None:
                messages = resolve_tool_names(_truncate_turns(messages, settings.max_turns), messages)
        elif settings.max_turns is not None:
            messages = _truncate_turns(messages, settings.max_turns)
        if settings.resolution_policy is None and any(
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
        if settings.strict:
            raise DocumentRejected("invalid_messages") from exc
        if settings.mini:
            raise InvalidSampleError(f"[{settings.sid}] id={sample_identity(sample)}: {exc}") from exc
        logger.warning("[%s] id=%s skipping malformed messages: %s", settings.sid, sample_identity(sample), exc)
        return None
    return {**sample, settings.messages_key: messages}


def _message_images_of(sample: dict, settings: MessagesSettings) -> list[bytes]:
    from titaninfra.data.multimodal.image_processor import sft_images_of

    messages = sample[settings.messages_key]
    if settings.history_policy is not None:
        from titaninfra.data.schema import ImageBlock
        from titaninfra.data.sft.normalize import from_sft_sample

        view = from_sft_sample({"messages": messages, "history_policy": settings.history_policy})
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
    return sft_images_of({"messages": messages}, strict=settings.mini or settings.strict)


def _prepare_messages_json(sample: dict, messages: list, settings: MessagesSettings) -> tuple[dict, list, dict | None]:
    sid = settings.sid
    loss_config = None
    lc_raw = sample.get("loss_config", "")
    if lc_raw:
        try:
            loss_config = json.loads(lc_raw) if isinstance(lc_raw, str) else lc_raw
        except json.JSONDecodeError:
            if settings.mask is not None:
                raise DocumentRejected("invalid_loss_config") from None
            logger.warning(
                "[%s] malformed loss_config JSON, ignoring (thinking_scale/type_overrides will not apply). raw=%r",
                sid,
                str(lc_raw)[:200],
            )
            loss_config = None

    if settings.mask is not None:
        from titaninfra.data.sft.loss_policy import masked_messages

        messages, overrides = masked_messages(messages, settings.mask, loss_config)
        if settings.family == "kimi_vl":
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
        if settings.mask.supervise_only is not None:
            loss_config["supervise_only"] = settings.mask.supervise_only
    if settings.thinking_scale is not None:
        if loss_config is None:
            loss_config = {}
        loss_config.setdefault("type_overrides", {})["thinking"] = settings.thinking_scale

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

    if settings.thinking_mode is not None or sample.get("thinking_intent"):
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
        if settings.thinking_mode is not None:
            ti["mode"] = settings.thinking_mode
        sample_json["thinking_intent"] = ti

    return sample_json, messages, loss_config


def _budgeted_message(sample, sample_json, tokenizer, settings, options, decode, *, image_audit=None):
    from titaninfra.data.multimodal.image_processor import preprocess_image
    from titaninfra.data.multimodal.inkling2_image_budget import ImageBudgetExceeded, budget_image_bytes
    from titaninfra.data.sft.dispatch import finish_tokenize_sample, prepare_tokenize_sample

    images = _message_images_of(sample, settings)
    prepared = prepare_tokenize_sample(sample_json, tokenizer, **options)
    if not images:
        return finish_tokenize_sample(prepared, tokenizer, [])

    measured_length = None

    def measure_tokens(decoded_images):
        nonlocal measured_length
        measured_length = len(finish_tokenize_sample(prepared, tokenizer, decoded_images).input_ids)
        return measured_length

    try:
        resized, plan = budget_image_bytes(
            images, settings.image_budget, token_limit=settings.full_sample_limit, measure_tokens=measure_tokens
        )
    except ImageBudgetExceeded as exc:
        raise DocumentRejected("image_budget") from exc
    if len(resized) != len(images) or plan is None or measured_length is None:
        raise ValueError("image budget plan does not account for every input image")
    decoded = [decode(raw) if decode is not None else preprocess_image(raw, family=settings.family) for raw in resized]
    encoded = finish_tokenize_sample(prepared, tokenizer, decoded)
    if encoded.grid_thw != [decision.grid_thw for decision in plan.decisions]:
        raise ValueError("native image grid disagrees with the image budget plan")
    expected_length = measured_length - len(images) + plan.visual_tokens
    if len(encoded.input_ids) != expected_length or expected_length > settings.full_sample_limit:
        raise ValueError("native rendered length disagrees with the image budget plan")
    if image_audit is not None:
        image_audit.update(plan.audit(), image_sha256=[hashlib.sha256(raw).hexdigest() for raw in resized])
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("[%s] id=%s image_budget=%s", settings.sid, sample_identity(sample), plan.audit())
    return encoded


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
    image_decode_prefetch: int | None = None,
    decode_cpus: Sequence[int] | None = None,
    image_audit: dict | None = None,
) -> Iterator[list[tuple[int, int]] | list[tuple[int, int, float]] | MMDoc]:
    """Create the configured objects."""
    from titaninfra.data.sft.assembler import TruncatedToEmptyError
    from titaninfra.data.sft.dispatch import tokenize_sample

    settings = _messages_settings(stream_cfg, seq_len, strict=strict)
    _alignment_checked = ordinal

    def prepared_rows():
        for sample in streaming_ds:
            prepared = _prepare_messages_row(sample, settings)
            if prepared is not None:
                yield prepared

    if settings.image_budget is not None:
        _sample_source = ((row, None) for row in prepared_rows())
    elif settings.resolution_policy is not None:
        from titaninfra.data.multimodal.decode_pool import ImageDecodePool

        def _sample_source_gen():
            if decode is not None:
                for row in prepared_rows():
                    yield row, [decode(raw) for raw in _message_images_of(row, settings)]
                return
            with ImageDecodePool(
                workers=image_decode_workers,
                prefetch=image_decode_prefetch,
                cpus=decode_cpus,
                preprocess_kwargs={
                    "family": settings.family,
                    "min_pixels": settings.resolution_policy.min_pixels,
                    "max_pixels": settings.resolution_policy.max_pixels,
                    "spatial_merge_size": settings.spatial_merge_size,
                },
            ) as pool:
                yield from pool.map_docs(prepared_rows(), lambda row: _message_images_of(row, settings))

        _sample_source = _sample_source_gen()
    else:
        _sample_source = ((s, None) for s in prepared_rows())

    excluded = 0
    for sample, _decoded in _sample_source:
        sample_json, messages, loss_config = _prepare_messages_json(sample, sample[settings.messages_key], settings)
        options = dict(
            family=settings.family,
            max_length=None,
            loss_config=loss_config,
            sft_mask_mode=getattr(stream_cfg, "sft_mask_mode", "auto"),
            history_policy=settings.history_policy,
            spatial_merge_size=settings.spatial_merge_size,
        )
        try:
            if settings.image_budget is not None:
                encoded = _budgeted_message(
                    sample, sample_json, hf_tokenizer, settings, options, decode, image_audit=image_audit
                )
            else:
                encoded = tokenize_sample(sample_json, hf_tokenizer, decoded_images=_decoded, **options)
        except (TruncatedToEmptyError, InvalidSampleError) as exc:
            if settings.strict:
                raise
            excluded += 1
            logger.warning("[%s] id=%s excluded=%d: %s", settings.sid, sample_identity(sample), excluded, exc)
            continue
        input_ids = encoded.input_ids
        labels = encoded.labels
        loss_weights = encoded.loss_weights

        # Verified replay removes template-only tokens before enforcing the document limit.
        replay = settings.strict and settings.family == "qwen3" and "rl_replay" in sample
        reason = settings.rejection_reason(encoded, replay=replay)
        if reason:
            if settings.strict:
                raise DocumentRejected(reason)
            excluded += 1
            logger.warning(
                "[%s] id=%s excluded=%d reason=%s SFT length=%d limit=%d before shift",
                settings.sid,
                sample_identity(sample),
                excluded,
                reason,
                len(input_ids),
                settings.full_sample_limit,
            )
            continue

        if settings.validate_alignment and (_alignment_checked < 5 or _alignment_checked % 1000 == 0):
            from titaninfra.data.sft.alignment_check import validate_hf_alignment

            validate_hf_alignment(messages, input_ids, hf_tokenizer)
        _alignment_checked += 1

        if encoded.pixel_values is not None:
            if loss_weights is not None and not settings.mini:
                raise NotImplementedError(
                    f"[{settings.sid}] VLM SFT + per-token loss_weights 尚未支持"
                    "（图流用 sft_mask_mode=auto，无 type_overrides/thinking_scale）"
                )
            yield MMDoc(
                tokens=list(zip(input_ids, labels, loss_weights, strict=settings.strict))
                if loss_weights is not None
                else list(zip(input_ids, labels, strict=settings.strict)),
                images=(encoded.pixel_values, encoded.grid_thw),
            )
        elif loss_weights is not None:
            yield [(tid, lbl, w) for tid, lbl, w in zip(input_ids, labels, loss_weights, strict=settings.strict)]
        else:
            yield list(zip(input_ids, labels, strict=settings.strict))


def _truncate_turns(messages: list[dict], max_turns: int) -> list[dict]:
    """Keep a suffix of complete user exchanges, including observations and tool replies."""
    starts = [
        i
        for i, message in enumerate(messages)
        if is_user_query(message.get("role"), message.get("user_query", msgspec.UNSET))
    ]
    if len(starts) <= max_turns:
        return messages
    start = starts[-max_turns]
    return [m for m in messages[:start] if m.get("role") == "system"] + messages[start:]
