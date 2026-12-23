"""``build_rl_prompt_ids`` / ``render_prompt`` — vLLM-aligned RL prompt construction.

Scope (the message-system design's Phase 0/1 RL prompt contract and the
RL mask-semantics rules for the rollout case):

These entry points return token ids byte-identical to what
``tokenizer.apply_chat_template(messages, add_generation_prompt=True,
tokenize=True)`` would produce, for the **RL rollout case** — samples whose
last message is a user message or a paired Qwen3 tool result. The model generates the
next assistant turn.

The implementation reuses the SFT encoder's ``encode_segments`` to build the
conversational prefix, then attaches a family-specific "generation prompt"
trailer (the literal bytes a vLLM/SGLang prompt construction call would
append, per the audit table in ``gen_prompt.py``).
``assemble(mode='rl_prompt', add_generation_prompt=True)`` cuts at the
trailer's ``is_generation=True`` flag and emits the final prompt token
sequence.

Per-family trailer policy (matches ``gen_prompt.py``):

* qwen3 / qwen2_5 / deepseek_v3 / kimi_vl / gemma4: the encoder does NOT emit
  the trailing assistant marker for these prompts, so a static trailer is
  synthesized and appended (``is_generation=True``). Encoder segments are
  cleared of ``is_generation`` first: in the rollout case the synthesized
  trailer is definitionally the generation boundary, and encoders that mark
  historical assistant turns (gemma4) must not make the assembler cut early.
* llama3: trailer = ``""``. The Llama3 encoder ALREADY emits
  ``<|start_header_id|>assistant<|end_header_id|>\\n\\n`` unconditionally
  (the documented "trailing-header quirk"). Don't append — instead the
  encoder's last segment is re-flagged as the generation boundary.
* gemma4 used to bypass this module through a production jinja fallback; that
  fallback is REMOVED (Phase 1). Gemma4 RL now walks the same segment
  pipeline; the only remaining jinja consumer in this file is the
  ``assert_rl_prompt_parity`` test oracle below.
* deepseek_v4: the encoder chooses the next turn transition from thinking intent.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from titaninfra.data.sft import normalize, router
from titaninfra.data.sft.assembler import assemble
from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.gen_prompt import generation_prompt_for
from titaninfra.data.sft.history import HistoryWindow, require_normalized_history
from titaninfra.data.sft.segment import SegKind, Segment, TokenClass

_GEMMA4_CHANNEL_THOUGHT = "<|channel>thought\n<channel|>"

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_rl_prompt_ids(
    sample_json: dict,
    tokenizer,
    family: str,
    *,
    max_length: int | None = None,
) -> list[int]:
    """Construct a vLLM-aligned RL prompt as a list of token ids.

    The input ``sample_json`` follows the titaninfra SFTSample shape
    (``{system?, tools?, messages: [...]}``). The prompt must end in a user
    message or consist of a Qwen3 user message, one assistant tool call,
    and its matching tool result.

    Raises ``ValueError`` for empty messages, unsupported endings, or
    unknown families.
    """
    segments, _encoder_name, _encoder = _rl_prompt_segments(sample_json, tokenizer, family)
    encoded = assemble(
        segments, tokenizer,
        mode="rl_prompt",
        add_generation_prompt=True,
        max_length=max_length,
    )
    return list(encoded.input_ids)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _validate_sample(sample_json: dict, family: str | None = None) -> None:
    messages = sample_json.get("messages")
    if not messages:
        raise ValueError("build_rl_prompt_ids: sample_json['messages'] must be a non-empty list")
    last_role = messages[-1].get("role")
    if family == "qwen3" and last_role == "tool" and len(messages) == 3:
        from titaninfra.data.schema import ToolResultBlock, ToolUseBlock

        user, action, receipt = messages
        if user.get("role") != "user" or action.get("role") != "assistant":
            raise ValueError("expected user and tool action before tool receipt")
        calls = action.get("blocks")
        results = receipt.get("blocks")
        if not all(isinstance(items, (list, tuple)) and len(items) == 1 for items in (calls, results)):
            raise ValueError("expected one tool call and one receipt")
        import msgspec

        call, result = calls[0], results[0]
        if isinstance(call, ToolUseBlock):
            call = msgspec.to_builtins(call)
        if isinstance(result, ToolResultBlock):
            result = msgspec.to_builtins(result)
        if not isinstance(call, dict) or not isinstance(result, dict):
            raise ValueError("invalid tool exchange")
        ref = call.get("id")
        if (
            call.get("type") != "tool_use"
            or not isinstance(ref, str)
            or not ref.strip()
            or not isinstance(call.get("name"), str)
            or not call["name"].strip()
            or not isinstance(call.get("input"), dict)
            or result.get("type") != "tool_result"
            or result.get("tool_use_id") != ref
            or receipt.get("tool_call_id") != ref
            or not isinstance(result.get("text"), str)
            or not result["text"].strip()
            or action.get("content")
            or receipt.get("content")
            or action.get("tool_calls")
        ):
            raise ValueError("invalid or unmatched Qwen3 tool receipt")
        return
    if last_role != "user":
        raise ValueError(
            f"build_rl_prompt_ids: last message role must be 'user' (the RL "
            f"rollout case), got {last_role!r}. Samples ending with assistant "
            "go through assemble(mode='rl_prompt') with case-1 encoder marks."
        )


# ---------------------------------------------------------------------------
# Segment pipeline
# ---------------------------------------------------------------------------
def _rl_prompt_segments(
    sample_json: dict,
    tokenizer,
    family: str,
    *, history: HistoryWindow | None = None, options: dict | None = None,
) -> tuple[list[Segment], str, object]:
    """Normalize → route → encode_segments → attach generation trailer.

    Shared by ``build_rl_prompt_ids`` (ids-only projection) and
    ``renderer.render_prompt`` (full ``RenderedPrompt`` view) so both
    see exactly the same segments. Returns ``(segments, encoder_name,
    encoder)`` — the encoder instance lets the full view project the
    family stop policy without reconstructing it.
    """
    _validate_sample(sample_json, family)

    normalized = normalize.from_sft_sample(sample_json, history=history)
    encoder_name = router.route(normalized, family)
    require_normalized_history(encoder_name, normalized)
    enc = get_encoder(encoder_name, tokenizer)
    from titaninfra.data.schema import ActionBlock
    from titaninfra.recipes.action.protocol import check_action_tokens

    if any(isinstance(b, ActionBlock) for m in normalized.messages for b in m.blocks):
        check_action_tokens(tokenizer, family)
    segments = enc.encode_segments(normalized)
    if options is not None:
        options["prompt_end_role"] = normalized.messages[-1].role
        options["has_system"] = bool(normalized.system)
        intent = normalized.thinking_intent
        if intent is not None:
            request = {}
            if intent.mode in ("on", "off"):
                request["mode"] = intent.mode
            if intent.effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max") or (
                type(intent.effort) in (int, float) and 0 <= intent.effort <= 1
            ):
                request["effort"] = intent.effort
            if request:
                options["requested_thinking_intent"] = request
        if history is not None:
            options["history_window"] = {"start": history.start, "end": history.end}
        policy = normalized.history_policy
        if policy is not None:
            options["history_policy"] = {
                "keep_last_n": policy.keep_last_n,
                "insert_summary": policy.insert_summary,
                "per_type": {k: {"action": v.action} for k, v in policy.per_type.items()},
            }

    transition = getattr(enc, "generation_transition", None)
    trailer = transition(normalized) if transition else generation_prompt_for(family)
    if trailer or (transition is not None and trailer == ""):
        # qwen3 / qwen2_5 / deepseek_v3 / kimi_vl / gemma4: the encoder does
        # not emit a trailing assistant marker for these rollout prompts;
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
                f"build_rl_prompt_ids: encoder for family={family!r} returned "
                "no segments — cannot mark a generation prompt boundary."
            )
        last = segments[-1]
        if last.role != "assistant" or last.kind != SegKind.MARKER:
            raise ValueError(
                f"build_rl_prompt_ids: family={family!r} expected a trailing "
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


# ---------------------------------------------------------------------------
# Jinja oracle helpers (test-only consumers — never the production path)
# ---------------------------------------------------------------------------


def _messages_for_jinja(sample_json: dict) -> list[dict]:
    """Build the messages list jinja expects, including a prepended
    system message if the SFTSample carries ``sample.system``.

    Mirrors ``normalize.from_sft_sample`` and the per-family encoders'
    ``_build_hf_messages`` synthetic-system policy: only prepend when
    no user-supplied system message is already in position 0.
    """
    messages = [dict(m) for m in sample_json["messages"]]
    system = sample_json.get("system")
    if system and (not messages or messages[0].get("role") != "system"):
        messages = [{"role": "system", "content": system}] + messages
    return messages


@dataclass(frozen=True)
class ParityReport:
    """Outcome of one ``assert_rl_prompt_parity`` run.

    ``divergences`` records every intentional deviation from a mechanical
    jinja equality that the helper applied to make the comparison fair
    (today: gemma4's class-C ``<|channel>thought\\n<channel|>`` generation
    preface, which the segment pipeline deliberately does not emit). An
    empty tuple means the native ids matched jinja byte-for-byte with no
    adjustments — genuine equivalence, never a faked one.
    """

    family: str
    n_prompt_tokens: int
    divergences: tuple[str, ...] = ()


# Intentional class-C deviations between the pure-Python segment pipeline
# and ``apply_chat_template``, applied EXPLICITLY by the oracle and
# reported in ``ParityReport.divergences`` (design §10.1: protocol
# divergence is recorded, not silently equalized). New entries require a
# design-doc reference and a matching test.
_CLASS_C_ADJUSTMENTS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "gemma4": (
        (
            _GEMMA4_CHANNEL_THOUGHT,
            "",
            "class-C template formatting: gemma4 jinja injects "
            "'<|channel>thought\\n<channel|>' after '<|turn>model\\n' under "
            "add_generation_prompt=True; the model never autonomously emits "
            "it, so the native pipeline omits it (gen_prompt.py documents "
            "the strip policy).",
        ),
    ),
}


def _deepseek_oracle(sample_json: dict) -> str:
    """Test-only adapter for the vendored Python template."""
    from pathlib import Path
    from runpy import run_path

    path = Path(__file__).resolve().parents[3] / "tests/fixtures/tokenizers/deepseek_v4/encoding/encoding_dsv4.py"
    encode = run_path(str(path))["encode_messages"]
    sample = normalize.from_sft_sample(sample_json)
    messages = _messages_for_jinja(sample_json)
    for m in messages:
        if "blocks" in m:
            blocks = m.pop("blocks")
            m["content"] = "".join(b["text"] for b in blocks if b["type"] == "text")
            m["reasoning_content"] = "".join(b["text"] for b in blocks if b["type"] == "thinking")
    if sample.tools:
        if messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        messages[0]["tools"] = [{"type": "function", "function": {
            "name": t["name"], "description": t.get("description", ""),
            "parameters": t.get("parameters", t.get("input_schema", {})),
        }} for t in sample.tools]
    off = sample.thinking_intent and sample.thinking_intent.mode == "off"
    return encode(messages, thinking_mode="chat" if off else "thinking", drop_thinking=True)


def assert_rl_prompt_parity(
    sample_json: dict,
    tokenizer,
    *,
    family: str,
    add_generation_prompt: bool = True,
    tools: list[dict] | None = None,
) -> ParityReport:
    """Assert exact token-id parity between ``build_rl_prompt_ids`` and the family oracle.

    A real, executable oracle (design Phase 1): renders the sample through
    the native segment pipeline AND through
    ``tokenizer.apply_chat_template(..., add_generation_prompt=True)`` and
    requires the token ids to be exactly equal — after applying, and
    reporting, each family's explicit class-C adjustments from
    ``_CLASS_C_ADJUSTMENTS``. Intended as a regression gate wired into
    per-family unit tests.

    Args:
        sample_json: Raw SFT sample dict (messages, system, tools …).
        tokenizer:   HF AutoTokenizer for the target family.
        family:      Encoder family name (e.g. ``"qwen3"``, ``"kimi_vl"``).
        add_generation_prompt: Must be ``True`` (the RL rollout case);
            anything else raises — silently comparing a non-rollout render
            would test nothing.
        tools:       Not supported: ``build_rl_prompt_ids`` has no tool
            channel, so passing tool declarations raises instead of being
            ignored.

    Returns:
        ParityReport with the matched token count and the explicit
        divergences applied (empty for byte-exact families).

    Raises:
        AssertionError: If token sequences diverge, with a diff summary
            showing the first divergent position, expected and actual
            token ids, and decoded context.
        NotImplementedError: For explicit tools outside DeepSeek V4.
        ValueError: For ``add_generation_prompt`` other than ``True``.
    """
    if family == "deepseek_v4" and tools is not None:
        sample_json = {**sample_json, "tools": tools}
        tools = None
    if tools is not None:
        raise NotImplementedError(
            "assert_rl_prompt_parity: tools=... is not supported — "
            "build_rl_prompt_ids has no tool-declaration channel, and "
            "silently dropping the argument would compare against a jinja "
            "render that used it. Extend the pipeline first."
        )
    if add_generation_prompt is not True:
        raise ValueError(
            f"assert_rl_prompt_parity: add_generation_prompt must be True "
            f"(the RL rollout case), got {add_generation_prompt!r}."
        )

    actual = build_rl_prompt_ids(sample_json, tokenizer, family)

    if family == "deepseek_v4":
        text = _deepseek_oracle(sample_json)
    else:
        text = tokenizer.apply_chat_template(
            _messages_for_jinja(sample_json), add_generation_prompt=True, tokenize=False,
        )
    divergences: list[str] = []
    for needle, replacement, description in _CLASS_C_ADJUSTMENTS.get(family, ()):
        if needle in text:
            text = text.replace(needle, replacement)
            divergences.append(description)
    expected = tokenizer.encode(text, add_special_tokens=False)

    if list(actual) != list(expected):
        first = next(
            (i for i, (a, e) in enumerate(zip(actual, expected, strict=False)) if a != e),
            min(len(actual), len(expected)),
        )
        window = slice(max(0, first - 3), first + 4)
        raise AssertionError(
            f"RL prompt parity failed for family={family!r} at token {first} "
            f"(actual_len={len(actual)}, expected_len={len(expected)}).\n"
            f"  actual[{window}]  = {list(actual)[window]}\n"
            f"  expected[{window}] = {list(expected)[window]}\n"
            f"  actual decoded   = {tokenizer.decode(list(actual)[window])!r}\n"
            f"  expected decoded = {tokenizer.decode(list(expected)[window])!r}"
        )
    return ParityReport(
        family=family,
        n_prompt_tokens=len(actual),
        divergences=tuple(divergences),
    )


__all__ = [
    "ParityReport",
    "assert_rl_prompt_parity",
    "build_rl_prompt_ids",
]
