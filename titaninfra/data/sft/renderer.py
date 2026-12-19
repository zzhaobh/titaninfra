"""``render_prompt`` — the full RL prompt view (design §4.1 / §5.2).

``build_rl_prompt_ids`` remains the thin ids-only compatibility entry
point; this module adds the complete ``RenderedPrompt`` contract on top
of the SAME segment pipeline (``rl_prompt._rl_prompt_segments`` +
``assembler.assemble``) — actual token ids, family stop policy, and
token spans derived from the assembler's real per-segment tokenization
(never a second string-scan annotation channel), plus a receipt recording
family, routed encoder, renderer version and tokenizer identity.

Stop policy is resolved from the family encoder itself (encoders expose a
``stop_policy`` method; ``kimi_vl`` is the Phase-0/1 reference
implementation). Families without a declared policy fail loud here —
an empty or guessed stop contract is worse than an explicit
``NotImplementedError``.
"""

from __future__ import annotations

from titaninfra.data.sft.assembler import assemble
from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.history import HistoryWindow
from titaninfra.data.sft.rl_prompt import _rl_prompt_segments
from titaninfra.data.sft.types import (
    ParseContext,
    ParsedCompletion,
    RenderedPrompt,
    RenderReceipt,
    StopPolicy,
    TokenSpan,
)

# Renderer identity recorded on every receipt. Bump when the render
# contract changes shape (spans, receipt fields, trailer policy).
RENDERER_VERSION = "titaninfra.data.sft.renderer/phase1"


def _resolve_stop_policy(encoder, family: str) -> StopPolicy:
    """Project the family stop policy from the encoder (single source)."""
    policy_fn = getattr(encoder, "stop_policy", None)
    if policy_fn is None:
        raise NotImplementedError(
            f"render_prompt: family={family!r} encoder does not declare a "
            "stop policy yet. Refusing to "
            "render a full prompt with a guessed stop contract."
        )
    policy = policy_fn()
    if not isinstance(policy, StopPolicy):
        raise TypeError(
            f"render_prompt: {family!r}.stop_policy() returned "
            f"{type(policy).__name__}, expected StopPolicy"
        )
    return policy


def render_prompt(
    sample_json: dict,
    tokenizer,
    family: str,
    *,
    max_length: int | None = None,
    history: HistoryWindow | None = None,
    decoded_images=None, reserved_image_id=None,
) -> RenderedPrompt:
    """Render one RL rollout prompt as a ``RenderedPrompt``.

    Accepts the same SFTSample-shaped mapping as ``build_rl_prompt_ids``
    (``messages`` plus optional ``system`` / ``tools``); the shared segment
    builder accepts a user prompt or a single paired Qwen3 tool exchange
    ending in a tool result. The returned ``token_ids`` are byte-identical to
    ``build_rl_prompt_ids(...)`` for the same inputs.
    """
    options = {"max_length": max_length}
    segments, encoder_name, encoder = _rl_prompt_segments(
        sample_json, tokenizer, family, history=history, options=options
    )
    stop_policy = _resolve_stop_policy(encoder, family)

    trailer = segments[-1].text if segments[-1].is_generation else None
    encoded = assemble(
        segments, tokenizer,
        mode="rl_prompt",
        add_generation_prompt=True,
        max_length=max_length,
        include_token_spans=True,
        decoded_images=decoded_images, reserved_image_id=reserved_image_id,
    )
    spans = encoded.debug.get("token_spans", ())
    receipt = RenderReceipt(
        family=family,
        encoder=encoder_name,
        renderer=RENDERER_VERSION,
        tokenizer_name=getattr(tokenizer, "name_or_path", None),
        tokenizer_revision=getattr(tokenizer, "revision", None),
        generation_trailer=trailer,
        options={**options, "generation_start": len(encoded.input_ids)},
    )
    return RenderedPrompt(
        token_ids=encoded.input_ids,
        stop_policy=stop_policy,
        token_spans=tuple(spans),
        receipt=receipt,
    )


def stop_policy_for(tokenizer, family: str) -> StopPolicy:
    return _resolve_stop_policy(get_encoder(family, tokenizer), family)


def parse_completion(token_ids, *, finish_reason: str, tokenizer, family: str,
                     context: ParseContext | None = None) -> ParsedCompletion:
    parser = getattr(get_encoder(family, tokenizer), "parse_completion", None)
    if parser is None:
        raise NotImplementedError(f"No completion parser for family={family!r}")
    return parser(token_ids, finish_reason=finish_reason, context=context)


__all__ = ["RENDERER_VERSION", "ParseContext", "ParsedCompletion", "parse_completion",
           "render_prompt", "stop_policy_for", "TokenSpan"]
