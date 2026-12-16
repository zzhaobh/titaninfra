"""Kimi-VL family SFT encoder (segment path, blocks-only).

P0 scope: **system + plain-text multi-turn only**. Tools, images, thinking,
and tool-role turns are NOT implemented and fail loud (see
``TestUnsupportedInputsFailLoud``) — nothing is borrowed from the
K2 / K2.5 renderers.

Wire format — mirrors the byte sequence the official Kimi-VL
``chat_template`` (``tests/fixtures/tokenizers/kimi_vl/tokenizer_config.json``)
produces:

* default system injected when the conversation carries no system at all:
  ``<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|>``
* system turn: ``<|im_system|>system<|im_middle|>{content}<|im_end|>``
* optional history summary: a second zero-loss system turn before the first user
* user turn:    ``<|im_user|>user<|im_middle|>{content}<|im_end|>``
* assistant turn: ``<|im_assistant|>assistant<|im_middle|>{body}<|im_end|>``
* generation trailer (RL rollout):
  ``<|im_assistant|>assistant<|im_middle|>``
* **No newlines anywhere, no automatic BOS/EOS** — segment boundaries land
  on special tokens, so piecewise tokenization is BPE-identical to one-shot.

Loss / provenance conventions mirror qwen3 / deepseek_v3: system + user +
assistant MARKER segments are PROTOCOL with loss 0; the assistant body is
DECODED at ``msg.weight``; the assistant's own ``<|im_end|>`` is a
STOP_MARKER (PROTOCOL class, trained — the model's autonomous turn
terminator, the documented Segment exception).
"""

from __future__ import annotations

from titaninfra.data.schema import Block, HistorySummaryBlock, Message, TextBlock
from titaninfra.data.sft.capabilities import (
    FEATURE_HISTORY_POLICY_DROP,
    FEATURE_HISTORY_SUMMARY_BLOCK,
    FEATURE_HISTORY_SUMMARY_SYSTEM_PREFIX,
    FEATURE_LOSS_WEIGHT_PER_MESSAGE,
    FEATURE_MULTI_TURN,
    FEATURE_SYSTEM,
)
from titaninfra.data.sft.encoders import _blocks, register
from titaninfra.data.sft.segment import SegKind, Segment, TokenClass
from titaninfra.data.sft.types import (
    EncodedSample,
    NormalizedMessage,
    NormalizedSample,
    ParseContext,
    ParsedCompletion,
    StopPolicy,
    completion_span,
)

# Capability declaration — see titaninfra/data/sft/capabilities.py.
SUPPORTED_BLOCKS = frozenset({TextBlock, HistorySummaryBlock})
SUPPORTED_FEATURES = frozenset({
    FEATURE_SYSTEM,
    FEATURE_MULTI_TURN,
    FEATURE_LOSS_WEIGHT_PER_MESSAGE,
    FEATURE_HISTORY_POLICY_DROP,
    FEATURE_HISTORY_SUMMARY_BLOCK,
    FEATURE_HISTORY_SUMMARY_SYSTEM_PREFIX,
})

_IM_SYSTEM = "<|im_system|>"
_IM_USER = "<|im_user|>"
_IM_ASSISTANT = "<|im_assistant|>"
_IM_MIDDLE = "<|im_middle|>"
_IM_END = "<|im_end|>"

# The SINGLE literal definition of the Kimi-VL family end-of-turn id in the
# codebase (design §6.1 — stop policy has one semantic source; recipes,
# renderers and clients project from here, never re-declare the number).
# Validated against the tokenizer at policy construction time.
KIMI_VL_IM_END_TOKEN_ID: int = 163586

# Injected by the official jinja when the conversation has no system message.
_DEFAULT_SYSTEM = "You are a helpful assistant"


def kimi_stop_policy(tokenizer) -> StopPolicy:
    """Build the authoritative Kimi-VL stop policy (family single source).

    Validates at construction time that the tokenizer's ``<|im_end|>``
    resolves to :data:`KIMI_VL_IM_END_TOKEN_ID`; a mismatch is a loud
    wiring error (wrong tokenizer/family pairing), not a silent drift.
    Duck-typed tokenizer doubles without ``convert_tokens_to_ids`` skip
    validation — they cannot provide identity evidence either way.

    Records the server EOS (``tokenizer.eos_token_id``, may be ``None``)
    alongside — and never conflated with — the family end-of-turn id.
    The pinned Kimi-VL-A3B / vLLM 0.33 probe retained ``<|im_end|>``
    as the last completion token with a matching behavior logprob. This
    evidence is scoped to that validated serving path, not other engines.
    """
    lookup = getattr(tokenizer, "convert_tokens_to_ids", None)
    if lookup is not None:
        actual = lookup(_IM_END)
        if actual != KIMI_VL_IM_END_TOKEN_ID:
            raise ValueError(
                f"kimi_vl stop policy: tokenizer maps {_IM_END!r} to {actual!r}, "
                f"expected {KIMI_VL_IM_END_TOKEN_ID}. Refusing to build a stop "
                "policy from a mismatched tokenizer/family pair."
            )
    eos = getattr(tokenizer, "eos_token_id", None)
    return StopPolicy(
        family="kimi_vl",
        stop_token_ids=(KIMI_VL_IM_END_TOKEN_ID,),
        server_eos_token_id=eos,
        retains_stop_token=True,
    )


@register("kimi_vl")
class KimiVLEncoder:
    """Token-first encoder for the Kimi-VL family (P0 pure-text renderer)."""

    name = "kimi_vl"

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def stop_policy(self) -> StopPolicy:
        """Project the family stop policy (single source: ``kimi_stop_policy``)."""
        return kimi_stop_policy(self.tokenizer)

    def parse_completion(self, token_ids, *, finish_reason: str,
                         context: ParseContext | None = None) -> ParsedCompletion:
        policy = self.stop_policy()
        if finish_reason not in ("stop", "length"):
            raise ValueError(
                f"kimi_vl.parse_completion: unsupported finish_reason "
                f"{finish_reason!r} (Phase 1 supports 'stop' and 'length')."
            )

        ids = list(token_ids)  # copy — caller-owned Completion ids never mutate
        protocol_ids = set(policy.stop_token_ids)
        if policy.server_eos_token_id is not None:
            protocol_ids.add(policy.server_eos_token_id)

        diagnostics: list[str] = []
        stop_token_id: int | None = None
        if finish_reason == "length":
            # Truncation is not a normal stop (design §6.2): retain every
            # sampled id verbatim — including any coincidental protocol id
            # at the tail, which is a genuine partial sample under a real
            # engine — and fabricate nothing.
            diagnostics.append(
                "finish_reason='length': partial completion retained verbatim; "
                "no thinking/tool/EOS closure fabricated."
            )
        else:  # "stop"
            stripped: list[int] = []
            while ids and ids[-1] in protocol_ids:
                stripped.append(ids.pop())
            stop_token_id = stripped[-1] if stripped else None  # innermost = terminator
            if stop_token_id is None:
                diagnostics.append(
                    "finish_reason='stop' but no protocol stop/EOS id at the "
                    "completion tail — engine contract suspicion; stop_token_id "
                    "left None rather than fabricated."
                )

        content = self.tokenizer.decode(ids)
        spans = [completion_span(0, len(ids), SegKind.CONTENT)] if ids else []
        if stop_token_id is not None:
            spans.append(completion_span(len(ids), len(ids) + len(stripped), SegKind.STOP_MARKER))
        return ParsedCompletion(Message("assistant", [TextBlock(content)]), content, stop_token_id,
                                finish_reason, tuple(diagnostics), tuple(spans))

    def encode(
        self,
        sample: NormalizedSample,
        *,
        max_length: int | None = None,
        loss_config: dict | None = None,
        truncate_at_last_segment: bool = False,
        spatial_merge_size: int | None = None,
        decoded_images: list | None = None,
    ) -> EncodedSample:
        from titaninfra.data.sft.assembler import assemble

        del loss_config  # P0 has no per-type loss dial (no THINKING/TOOL_CALL)
        if spatial_merge_size is not None or decoded_images is not None:
            raise NotImplementedError(
                "KimiVLEncoder P0 is a pure-text renderer; got "
                f"spatial_merge_size={spatial_merge_size!r} "
                f"decoded_images={'<provided>' if decoded_images is not None else None!r}. "
                "Multimodal (image) streaming is not implemented for kimi_vl."
            )
        segments = self.encode_segments(sample)
        return assemble(
            segments, self.tokenizer, mode="sft", max_length=max_length,
            truncate_at_last_segment=truncate_at_last_segment,
        )

    def encode_segments(
        self,
        sample: NormalizedSample,
        *,
        type_overrides: dict[str, float] | None = None,
    ) -> list[Segment]:
        del type_overrides

        if sample.tools:
            raise NotImplementedError(
                "KimiVLEncoder P0 does not implement tools_declaration; "
                f"got {len(sample.tools)} tool schema(s). Remove tools or "
                "wait for the P1 tool renderer."
            )
        if sample.thinking_intent is not None:
            raise NotImplementedError(
                "KimiVLEncoder P0 does not implement thinking_intent "
                f"(got mode={sample.thinking_intent.mode!r} "
                f"effort={sample.thinking_intent.effort!r})."
            )

        # Effective message list, with the synthesized system message at
        # index None when the conversation does not open with one. Mirrors
        # the jinja ``loop.first and messages[0]['role'] != 'system'``
        # default-system injection.
        messages: list[tuple[int | None, NormalizedMessage]] = []
        indexed = list(enumerate(sample.messages))
        summaries = [(i, m) for i, m in indexed if m.turn_role == "summary"]
        if summaries:
            if len(summaries) != 1:
                raise ValueError("at most one HistorySummaryBlock is supported per sample")
            indexed = [(i, m) for i, m in indexed if m.turn_role != "summary"]
        first = indexed[0][1] if indexed else None
        if first is None or first.role != "system":
            system_text = sample.system if sample.system else _DEFAULT_SYSTEM
            messages.append((None, NormalizedMessage(
                role="system",
                blocks=(TextBlock(text=system_text),),
                weight=0.0,
                turn_role="current",
            )))
        messages.extend(indexed)
        if summaries:
            index, summary = summaries[0]
            block, = summary.blocks
            if (summary.role != "system" or not isinstance(block, HistorySummaryBlock)
                    or block.style != "system_prefix" or not block.text.strip()):
                raise ValueError("Kimi-VL requires a nonempty system_prefix summary")
            messages.insert(1, (index, NormalizedMessage(
                role="system", blocks=(TextBlock(block.text),), weight=0.0, turn_role="summary",
            )))

        last_query_index = -1
        for i, (_, m) in enumerate(messages):
            if m.role == "user":
                last_query_index = i

        segs: list[Segment] = []
        for idx, (msg_index, msg) in enumerate(messages):
            _require_text_only_blocks(msg, msg_index)
            if msg.role == "system":
                segs.append(Segment(
                    text=(
                        f"{_IM_SYSTEM}system{_IM_MIDDLE}"
                        f"{_block_text(msg.blocks)}{_IM_END}"
                    ),
                    token_ids=None,
                    kind=SegKind.SYSTEM,
                    role="system",
                    is_generation=False,
                    token_class=TokenClass.PROTOCOL,
                    msg_index=msg_index,
                ))
                continue
            if msg.role == "user":
                segs.append(Segment(
                    text=(
                        f"{_IM_USER}user{_IM_MIDDLE}"
                        f"{_block_text(msg.blocks)}{_IM_END}"
                    ),
                    token_ids=None,
                    kind=SegKind.CONTENT,
                    role="user",
                    is_generation=False,
                    token_class=TokenClass.PROTOCOL,
                    msg_index=msg_index,
                ))
                continue
            if msg.role == "assistant":
                segs.extend(_assistant_segments(
                    msg, msg_index, after_query=idx > last_query_index,
                ))
                continue
            raise NotImplementedError(
                f"KimiVLEncoder.encode_segments: unsupported role "
                f"{msg.role!r} at msg_index={msg_index} (P0 supports "
                "system / user / assistant plain text only)."
            )
        return segs


def _block_text(blocks: tuple[Block, ...]) -> str:
    """Concatenate every TextBlock's text; ignore others."""
    return _blocks.block_text(blocks)


def _require_text_only_blocks(msg: NormalizedMessage, msg_index: int | None) -> None:
    """Fail loud on any block species P0 does not render.

    RL prompt construction (``rl_prompt.py``) calls ``encode_segments``
    directly without dispatch's capability prune, so the encoder is the
    last line of defense — silently dropping a ThinkingBlock here would
    train on a wire the data author never intended.
    """
    for blk in msg.blocks:
        if not isinstance(blk, TextBlock):
            raise ValueError(
                f"KimiVLEncoder P0 supports only plain TextBlock content; "
                f"got {type(blk).__name__} at msg_index={msg_index} "
                f"(role={msg.role!r}). Tools / images / thinking are not "
                f"implemented for kimi_vl."
            )


def _assistant_segments(
    msg: NormalizedMessage,
    msg_index: int | None,
    *,
    after_query: bool,
) -> list[Segment]:
    """Emit MARKER + CONTENT? + STOP_MARKER for one assistant turn.

    Segment boundaries land on ``<|im_middle|>`` / ``<|im_end|>`` special
    tokens, so piecewise tokenization is BPE-stable by construction.
    """
    msg_weight = float(msg.weight)
    text_body = _block_text(msg.blocks)

    out: list[Segment] = [
        Segment(
            text=f"{_IM_ASSISTANT}assistant{_IM_MIDDLE}",
            token_ids=None,
            kind=SegKind.MARKER,
            role="assistant",
            is_generation=after_query,
            token_class=TokenClass.PROTOCOL,
            msg_index=msg_index,
        ),
    ]
    if text_body:
        out.append(Segment(
            text=text_body,
            token_ids=None,
            kind=SegKind.CONTENT,
            role="assistant",
            scale_factor=msg_weight,
            is_generation=after_query,
            token_class=TokenClass.DECODED,
            msg_index=msg_index,
        ))
    # Assistant STOP_MARKER exception: PROTOCOL class + trained loss —
    # <|im_end|> is the model's own autonomous turn terminator.
    out.append(Segment(
        text=_IM_END,
        token_ids=None,
        kind=SegKind.STOP_MARKER,
        role="assistant",
        scale_factor=msg_weight,
        is_generation=after_query,
        token_class=TokenClass.PROTOCOL,
        msg_index=msg_index,
    ))
    return out


__all__ = ["KimiVLEncoder", "kimi_stop_policy", "KIMI_VL_IM_END_TOKEN_ID"]
