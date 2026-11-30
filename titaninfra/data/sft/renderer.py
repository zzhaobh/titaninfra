"""``render_prompt`` — the full RL prompt view (design §4.1 / §5.2).

This module adds the complete ``RenderedPrompt`` contract on top of the
SAME segment pipeline used by the family encoders (normalize -> route ->
``encode_segments`` -> generation-trailer synthesis -> ``assembler.assemble``)
— actual token ids, family stop policy, and token spans derived from the
assembler's real per-segment tokenization (never a second string-scan
annotation channel), plus a receipt recording family, routed encoder,
renderer version and tokenizer identity.

Stop policy is resolved from the family encoder itself (encoders expose a
``stop_policy`` method; ``kimi_vl`` is the Phase-0/1 reference
implementation). Families without a declared policy fail loud here —
an empty or guessed stop contract is worse than an explicit
``NotImplementedError``.
"""

from __future__ import annotations

import dataclasses

from titaninfra.data.sft import normalize, router
from titaninfra.data.sft.assembler import assemble
from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.gen_prompt import generation_prompt_for
from titaninfra.data.sft.segment import SegKind, Segment, TokenClass
from titaninfra.data.sft.types import (
    RenderedPrompt,
    RenderReceipt,
    StopPolicy,
    TokenSpan,
)

# Renderer identity recorded on every receipt. Bump when the render
# contract changes shape (spans, receipt fields, trailer policy).
RENDERER_VERSION = "titaninfra.data.sft.renderer/phase1"

# Families that have no Phase-0/1 implementation. The set is small and
# explicit (rather than "everything not in a whitelist") so the error
# message can point at the specific blocker.
_PHASE_B_FAMILIES: frozenset[str] = frozenset({"deepseek_v4"})


def _validate_sample(sample_json: dict) -> None:
    messages = sample_json.get("messages")
    if not messages:
        raise ValueError(
            "render_prompt: sample_json['messages'] must be a non-empty list"
        )
    last_role = messages[-1].get("role")
    if last_role != "user":
        raise ValueError(
            f"render_prompt: last message role must be 'user' (the RL "
            f"rollout case), got {last_role!r}. Samples ending with assistant "
            "go through assemble(mode='rl_prompt') with case-1 encoder marks."
        )


def _prompt_segments(
    sample_json: dict,
    tokenizer,
    family: str,
) -> tuple[list[Segment], str, object]:
    """Normalize -> route -> encode_segments -> attach generation trailer.

    Returns ``(segments, encoder_name, encoder)`` — the encoder instance
    lets the full view project the family stop policy without reconstructing
    it.
    """
    _validate_sample(sample_json)

    if family in _PHASE_B_FAMILIES:
        raise NotImplementedError(
            f"render_prompt: family={family!r} is deferred to Phase 2. "
            "DSv4's assistant marker is consumed by task-transition logic "
            "inside the user segment, so the synthetic-trailer approach "
            "does not apply cleanly — it needs a dedicated "
            "_generation_prompt_segments contract."
        )

    normalized = normalize.from_sft_sample(sample_json)
    encoder_name = router.route(normalized, family)
    enc = get_encoder(encoder_name, tokenizer)
    segments = enc.encode_segments(normalized)

    trailer = generation_prompt_for(family)
    if trailer:
        # qwen3 / qwen2_5 / deepseek_v3 / kimi_vl / gemma4: the encoder does
        # not emit a trailing assistant marker for last-user samples;
        # synthesize it. token_class=PROTOCOL — the inference framework
        # injects this generation prompt deterministically (class A).
        #
        # Clear encoder-side is_generation flags first: in the rollout case
        # the synthesized trailer is definitionally the generation boundary,
        # and encoders that mark historical assistant turns (gemma4's
        # last-model-turn rule) would otherwise make the assembler cut the
        # prompt at a middle turn. No-op for encoders that only mark
        # post-query assistant turns (qwen3 / kimi_vl).
        segments = [
            dataclasses.replace(seg, is_generation=False) for seg in segments
        ]
        segments = segments + [Segment(
            text=trailer,
            token_ids=None,
            kind=SegKind.MARKER,
            role="assistant",
            is_generation=True,
            token_class=TokenClass.PROTOCOL,
            msg_index=None,
        )]
    else:
        # llama3: encoder already emits the assistant header trailer.
        # Replace the last segment in-place with an is_generation=True copy
        # (Segment is frozen, so we rebuild it).
        if not segments:
            raise ValueError(
                f"render_prompt: encoder for family={family!r} returned "
                "no segments — cannot mark a generation prompt boundary."
            )
        last = segments[-1]
        if last.role != "assistant" or last.kind != SegKind.MARKER:
            raise ValueError(
                f"render_prompt: family={family!r} expected a trailing "
                f"assistant MARKER segment from the encoder, got "
                f"role={last.role!r} kind={last.kind.value!r}. The "
                "gen_prompt.py table claims this family's encoder includes "
                "the generation prompt; that contract is broken."
            )
        segments = list(segments[:-1]) + [Segment(
            text=last.text,
            token_ids=last.token_ids,
            kind=last.kind,
            role=last.role,
            is_generation=True,
            token_class=last.token_class,
            msg_index=last.msg_index,
        )]
    return segments, encoder_name, enc


def _resolve_stop_policy(encoder, family: str) -> StopPolicy:
    """Project the family stop policy from the encoder (single source)."""
    policy_fn = getattr(encoder, "stop_policy", None)
    if policy_fn is None:
        raise NotImplementedError(
            f"render_prompt: family={family!r} encoder does not declare a "
            "stop policy yet (Phase 0/1 implements kimi_vl). Refusing to "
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
) -> RenderedPrompt:
    """Render one RL rollout prompt as a ``RenderedPrompt``.

    Accepts the same SFTSample-shaped mapping as the ids-only RL prompt
    entry point (``messages`` plus optional ``system`` / ``tools``); the
    rollout case (last message ``user``) is enforced loudly by the shared
    segment builder. The returned ``token_ids`` are byte-identical to the
    ids-only projection for the same inputs.
    """
    segments, encoder_name, encoder = _prompt_segments(sample_json, tokenizer, family)
    stop_policy = _resolve_stop_policy(encoder, family)

    trailer = generation_prompt_for(family) or None
    encoded = assemble(
        segments, tokenizer,
        mode="rl_prompt",
        add_generation_prompt=True,
        max_length=max_length,
        include_token_spans=True,
    )
    spans = encoded.debug.get("token_spans", ())
    receipt = RenderReceipt(
        family=family,
        encoder=encoder_name,
        renderer=RENDERER_VERSION,
        tokenizer_name=getattr(tokenizer, "name_or_path", None),
        tokenizer_revision=getattr(tokenizer, "revision", None),
        generation_trailer=trailer,
        options={"max_length": max_length},
    )
    return RenderedPrompt(
        token_ids=encoded.input_ids,
        stop_policy=stop_policy,
        token_spans=tuple(spans),
        receipt=receipt,
    )


__all__ = ["RENDERER_VERSION", "render_prompt", "TokenSpan"]
