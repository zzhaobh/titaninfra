"""Single-image Mini Base policy with a sampled assistant header and a final-only answer view."""

from collections.abc import Mapping, Sequence
from typing import Any

from titaninfra.data.schema import Message, TextBlock, ThinkingBlock
from titaninfra.data.sft.segment import SegKind, TokenClass
from titaninfra.data.sft.types import (
    ParsedCompletion,
    RenderedPrompt,
    RenderReceipt,
    StopPolicy,
    TokenSpan,
    completion_span,
)
from titaninfra.rl.vision import SPECS, placeholder_ranges, prepare_images

_FAMILY = "inkling2_loop"
# The verified shared-v3 export retains the Base tokenizer's earlier profile marker.
_PROFILE = "inkling2-base/geometry3k-v1"
_FORMAT = "inkling2-base/geometry3k-shared-v3"
_PAD, _EOS = 199998, 199999
_USER, _MODEL, _TEXT, _IMAGE, _THINKING, _END = 200000, 200001, 200004, 200005, 200008, 200010
_CELL = 200054
_MARKERS = {
    _PAD: "unused",
    _EOS: "endoftext",
    _USER: "message_user",
    _MODEL: "message_model",
    _TEXT: "content_text",
    _IMAGE: "content_image",
    200006: "content_model_end_sampling",
    _THINKING: "content_thinking",
    _END: "end_message",
    _CELL: "unused_200054",
}


def base_stop_policy(tokenizer: Any) -> StopPolicy | None:
    """Distinguish the verified Base tokenizer from Chat. The launcher binds the B weights separately."""
    profile = getattr(tokenizer, "init_kwargs", {}).get("message_recipe")
    if profile != _PROFILE:
        if getattr(tokenizer, "eos_token_id", None) == _EOS or str(profile).startswith("inkling2-base/"):
            raise ValueError("Mini Base requires the verified image tokenizer profile")
        return None
    if (
        (tokenizer.bos_token_id, tokenizer.pad_token_id, tokenizer.eos_token_id) != (None, _PAD, _EOS)
        or tokenizer.chat_template
        or len(tokenizer) != 200058
        or (SPECS[_FAMILY].marker, SPECS[_FAMILY].token) != (_IMAGE, _CELL)
    ):
        raise ValueError("Mini Base requires an unmodified tokenizer without a chat template")
    decoder = tokenizer.added_tokens_decoder
    for token, name in _MARKERS.items():
        literal = f"<|{name}|>"
        entry = decoder.get(token)
        if (
            entry is None
            or not entry.special
            or entry.content != literal
            or tokenizer.convert_tokens_to_ids(literal) != token
            or tokenizer.encode(literal, add_special_tokens=False) != [token]
        ):
            raise ValueError(f"Mini Base control token mismatch at {token}")
    if tokenizer.encode("<|endoftext|><|unused|>", add_special_tokens=False) != [_EOS, _PAD]:
        raise ValueError("Mini Base EOS and padding must be distinct")
    return StopPolicy(_FAMILY, (_EOS,), _EOS)


def render_question(tokenizer: Any, messages: Sequence[Mapping[str, Any]], policy: StopPolicy) -> RenderedPrompt:
    """Preserve each original user block, including whitespace on either side of the image."""
    if len(messages) != 1 or set(messages[0]) != {"role", "blocks"} or messages[0]["role"] != "user":
        raise ValueError("Mini Base expects one user message with image and text blocks")
    blocks = messages[0]["blocks"]
    if not isinstance(blocks, (tuple, list)) or not all(isinstance(b, Mapping) for b in blocks):
        raise ValueError("Mini Base expects structured user blocks")
    kinds = [b.get("type") for b in blocks]
    if kinds not in (["text", "image"], ["image", "text"], ["text", "image", "text"]):
        raise ValueError("Mini Base expects one image and question text")
    image = blocks[kinds.index("image")]
    if set(image) != {"type", "source"}:
        raise ValueError("unexpected Mini Base image fields")
    images = prepare_images([{"role": "user", "blocks": [dict(image)]}], _FAMILY)
    (diagram,) = images
    ids: list[int] = []
    spans = []
    for block in blocks:
        start = len(ids)
        if block["type"] == "image":
            ids.extend((_USER, _IMAGE))
            ids.extend([_CELL] * diagram.length)
            kind = SegKind.IMAGE
        else:
            text = block.get("text")
            if set(block) != {"type", "text"} or not isinstance(text, str) or "<|" in text or "<image>" in text:
                raise ValueError("unexpected Mini Base user text or embedded marker")
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if not tokens or any(type(t) is not int or not 0 <= t < _PAD for t in tokens):
                raise ValueError("invalid Mini Base user tokens")
            ids.extend((_USER, _TEXT, *tokens))
            kind = SegKind.CONTENT
        ids.append(_END)
        spans.append(TokenSpan(start, len(ids), kind, "user", 0, False, TokenClass.PROTOCOL, 0.0))
    placeholder_ranges(ids, images)
    receipt = RenderReceipt(
        family=_FAMILY,
        encoder=_FORMAT,
        renderer="inkling_base",
        tokenizer_name=getattr(tokenizer, "name_or_path", None),
        generation_trailer="",
        options={"message_recipe": _PROFILE},
    )
    return RenderedPrompt(tuple(ids), policy, tuple(spans), receipt, images)


def parse_answer(tokenizer: Any, token_ids: Sequence[int], finish_reason: str) -> ParsedCompletion:
    """Decode only complete native frames. Never rescue a malformed ending by searching earlier boxes."""
    ids = tuple(token_ids)
    stop = _EOS if finish_reason == "stop" and ids and ids[-1] == _EOS else None

    def unavailable(reason: str) -> ParsedCompletion:
        return ParsedCompletion(Message("assistant", []), "", stop, finish_reason, (reason,))

    if finish_reason != "stop":
        return unavailable(f"unfinished Mini Base action ({finish_reason})")
    if stop is None or any(type(t) is not int for t in ids):
        return unavailable("missing Mini Base EOS or invalid token")
    blocks = []
    spans = []
    start = 0
    for header, kind, block in ((_THINKING, SegKind.THINKING, ThinkingBlock), (_TEXT, SegKind.CONTENT, TextBlock)):
        if ids[start : start + 2] != (_MODEL, header):
            if header == _THINKING:
                continue
            return unavailable("missing Mini Base final answer")
        try:
            end = ids.index(_END, start + 2)
        except ValueError:
            return unavailable("unterminated Mini Base frame")
        payload = ids[start + 2 : end]
        if not payload or any(t < 0 or t >= _PAD for t in payload):
            return unavailable("empty or nested Mini Base frame")
        text = tokenizer.decode(list(payload), skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if not text.strip() or any(
            tag in text for tag in ("<|", "<image>", "<think>", "</think>", "◁think▷", "◁/think▷", "\ufffd")
        ):
            return unavailable("invalid Mini Base assistant text")
        blocks.append(block(text))
        spans.append(completion_span(start, end + 1, kind))
        start = end + 1
    if start != len(ids) - 1:
        return unavailable("unexpected trailing Mini Base payload")
    spans.append(completion_span(start, len(ids), SegKind.STOP_MARKER))
    return ParsedCompletion(
        Message("assistant", blocks), blocks[-1].text, stop, finish_reason, token_spans=tuple(spans)
    )
