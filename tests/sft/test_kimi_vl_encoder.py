"""Kimi-VL family encoder — P0 pure-text native segment renderer.

Scope pinned here (P0):

* system (default ``You are a helpful assistant``, top-level ``sample.system``,
  or an explicit ``system`` message) + plain-text multi-turn user/assistant
* wire format verified against
  ``tests/fixtures/tokenizers/kimi_vl/tokenizer_config.json`` chat_template:
  no newlines, no automatic BOS/EOS, generation trailer
  ``<|im_assistant|>assistant<|im_middle|>``
* tool / image / thinking inputs are NOT supported and must fail loud
  (encoder-level raise; dispatch-level capability prune + EmptyAssistantError)
* prompt parity against ``apply_chat_template`` is per-token

The TikTokenTokenizer fixture loads with ``trust_remote_code=True``;
the oracle must never implicitly inject BOS (encode is always called
with ``add_special_tokens=False``).
"""

from __future__ import annotations

import pytest

from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.normalize import from_sft_sample
from titaninfra.data.sft.types import IGNORE_INDEX

# ---------------------------------------------------------------------------
# Oracle helpers
# ---------------------------------------------------------------------------


def _oracle_prompt_ids(tokenizer, messages) -> list[int]:
    """apply_chat_template(add_generation_prompt=True) → token ids.

    ``tokenize=False`` + explicit ``encode(add_special_tokens=False)``
    keeps the oracle deterministic and BOS-free.
    """
    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def _oracle_sft_ids(tokenizer, messages) -> list[int]:
    """Same oracle without the generation trailer."""
    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=False, tokenize=False,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def _wire(segments) -> str:
    return "".join(seg.text or "" for seg in segments)


def _prompt_ids(segments, tokenizer) -> list[int]:
    """Per-segment piecewise tokenization (what assemble does)."""
    ids: list[int] = []
    for seg in segments:
        assert seg.token_ids is None
        ids.extend(tokenizer.encode(seg.text, add_special_tokens=False))
    return ids


_TRAILER = "<|im_assistant|>assistant<|im_middle|>"


def _prompt_ids_with_trailer(segments, tokenizer) -> list[int]:
    """encode_segments output + the synthesized RL generation trailer."""
    return _prompt_ids(segments, tokenizer) + tokenizer.encode(
        _TRAILER, add_special_tokens=False,
    )


# ---------------------------------------------------------------------------
# Wire shape
# ---------------------------------------------------------------------------


class TestWireShape:
    def test_user_only_default_system(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({"messages": [{"role": "user", "content": "hi"}]})
        wire = _wire(enc.encode_segments(sample))
        assert wire == (
            "<|im_system|>system<|im_middle|>"
            "You are a helpful assistant<|im_end|>"
            "<|im_user|>user<|im_middle|>hi<|im_end|>"
        )

    def test_explicit_system_top_level(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "system": "你是 Kimi。",
            "messages": [{"role": "user", "content": "hi"}],
        })
        wire = _wire(enc.encode_segments(sample))
        assert wire == (
            "<|im_system|>system<|im_middle|>"
            "你是 Kimi。<|im_end|>"
            "<|im_user|>user<|im_middle|>hi<|im_end|>"
        )

    def test_explicit_system_message_not_doubled(self, kimi_vl_tokenizer):
        """A system MESSAGE in position 0 wins; top-level system is ignored."""
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "system": "top-level",
            "messages": [
                {"role": "system", "content": "from-message"},
                {"role": "user", "content": "hi"},
            ],
        })
        wire = _wire(enc.encode_segments(sample))
        assert wire == (
            "<|im_system|>system<|im_middle|>"
            "from-message<|im_end|>"
            "<|im_user|>user<|im_middle|>hi<|im_end|>"
        )

    def test_two_turns_with_assistant(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "messages": [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "Q2"},
            ],
        })
        wire = _wire(enc.encode_segments(sample))
        assert wire == (
            "<|im_system|>system<|im_middle|>"
            "You are a helpful assistant<|im_end|>"
            "<|im_user|>user<|im_middle|>Q1<|im_end|>"
            "<|im_assistant|>assistant<|im_middle|>A1<|im_end|>"
            "<|im_user|>user<|im_middle|>Q2<|im_end|>"
        )


# ---------------------------------------------------------------------------
# Token parity vs apply_chat_template (per-token)
# ---------------------------------------------------------------------------


class TestTemplateParity:
    def test_single_turn_parity(self, kimi_vl_tokenizer):
        sample_json = {"messages": [{"role": "user", "content": "What is 2+2?"}]}
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        segments = enc.encode_segments(from_sft_sample(sample_json))
        assert _prompt_ids_with_trailer(segments, kimi_vl_tokenizer) == _oracle_prompt_ids(
            kimi_vl_tokenizer, sample_json["messages"],
        )

    def test_explicit_system_parity(self, kimi_vl_tokenizer):
        sample_json = {
            "system": "You are Kimi, a helpful coding assistant.",
            "messages": [{"role": "user", "content": "hello"}],
        }
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        segments = enc.encode_segments(from_sft_sample(sample_json))
        oracle_msgs = (
            [{"role": "system", "content": sample_json["system"]}]
            + sample_json["messages"]
        )
        assert _prompt_ids_with_trailer(segments, kimi_vl_tokenizer) == _oracle_prompt_ids(
            kimi_vl_tokenizer, oracle_msgs,
        )

    def test_explicit_empty_system_falls_back_to_default(self, kimi_vl_tokenizer):
        """``system: ""`` is dropped by normalize → jinja default applies."""
        sample_json = {"system": "", "messages": [{"role": "user", "content": "hi"}]}
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        segments = enc.encode_segments(from_sft_sample(sample_json))
        assert _prompt_ids_with_trailer(segments, kimi_vl_tokenizer) == _oracle_prompt_ids(
            kimi_vl_tokenizer, sample_json["messages"],
        )

    def test_multi_turn_sft_parity(self, kimi_vl_tokenizer):
        sample_json = {
            "messages": [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "Q2"},
                {"role": "assistant", "content": "A2"},
            ],
        }
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        segments = enc.encode_segments(from_sft_sample(sample_json))
        assert _prompt_ids(segments, kimi_vl_tokenizer) == _oracle_sft_ids(
            kimi_vl_tokenizer, sample_json["messages"],
        )

    @pytest.mark.parametrize(
        "content",
        [
            "line1\nline2\n\nline3",
            "  leading and trailing  ",
            "你好，世界！这是 Kimi。",
            "日本語のテキストです。",
            "mix 中文 english\n\n空白  and  spaces\t tabs",
            "emoji 😀 and math 2+2=4 <b>html</b>",
        ],
        ids=["newlines", "spaces", "chinese", "japanese", "mixed_ws_cjk", "symbols"],
    )
    def test_body_seam_parity(self, kimi_vl_tokenizer, content):
        """Newlines / spaces / CJK BPE seams: piecewise == one-shot == jinja."""
        sample_json = {
            "messages": [
                {"role": "user", "content": "prefix"},
                {"role": "assistant", "content": content},
                {"role": "user", "content": "next"},
            ],
        }
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        segments = enc.encode_segments(from_sft_sample(sample_json))

        piecewise = _prompt_ids(segments, kimi_vl_tokenizer)
        joint = kimi_vl_tokenizer.encode(_wire(segments), add_special_tokens=False)
        assert piecewise == joint, "piecewise tokenization drifted from joint wire"

        oracle = _oracle_prompt_ids(kimi_vl_tokenizer, sample_json["messages"])
        assert piecewise + kimi_vl_tokenizer.encode(_TRAILER, add_special_tokens=False) == oracle, (
            "piecewise tokenization drifted from apply_chat_template oracle"
        )


# ---------------------------------------------------------------------------
# Loss / provenance conventions
# ---------------------------------------------------------------------------


class TestLossAndProvenance:
    def test_labels_only_on_assistant_body_and_stop(self, kimi_vl_tokenizer):
        from titaninfra.data.sft.segment import SegKind, TokenClass

        sample = from_sft_sample({
            "messages": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": "A"},
            ],
        })
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        segments = enc.encode_segments(sample)

        by_kind = {(s.kind, s.role): s for s in segments}
        sys_seg = next(s for s in segments if s.kind is SegKind.SYSTEM)
        assert sys_seg.token_class is TokenClass.PROTOCOL
        assert sys_seg.loss_scale == 0.0

        user_seg = next(s for s in segments if s.role == "user")
        assert user_seg.token_class is TokenClass.PROTOCOL
        assert user_seg.loss_scale == 0.0

        marker = by_kind[(SegKind.MARKER, "assistant")]
        assert marker.token_class is TokenClass.PROTOCOL
        assert marker.loss_scale == 0.0

        body = by_kind[(SegKind.CONTENT, "assistant")]
        assert body.token_class is TokenClass.DECODED
        assert body.loss_scale == 1.0

        stop = by_kind[(SegKind.STOP_MARKER, "assistant")]
        assert stop.text == "<|im_end|>"
        # Assistant STOP_MARKER exception: PROTOCOL class but trained —
        # <|im_end|> is the model's own autonomous turn terminator.
        assert stop.token_class is TokenClass.PROTOCOL
        assert stop.loss_scale == 1.0

    def test_assembled_labels_and_no_bos(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "messages": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": "A"},
            ],
        })
        encoded = enc.encode(sample)
        assert encoded.input_ids[0] != kimi_vl_tokenizer.bos_token_id, (
            "TikTokenTokenizer oracle/encoder must not inject BOS implicitly"
        )
        trained = [
            tid for tid, lab in zip(encoded.input_ids, encoded.labels, strict=True)
            if lab != IGNORE_INDEX
        ]
        im_end_id = kimi_vl_tokenizer.convert_tokens_to_ids("<|im_end|>")
        assert trained[-1] == im_end_id, "assistant <|im_end|> must carry loss"
        # The trained span is exactly body + stop marker — the assistant
        # role marker stays masked (framework-injected protocol).
        expected_trained = kimi_vl_tokenizer.encode(
            "A", add_special_tokens=False,
        ) + [im_end_id]
        assert trained == expected_trained


# ---------------------------------------------------------------------------
# Fail-loud on unsupported P0 inputs
# ---------------------------------------------------------------------------


class TestUnsupportedInputsFailLoud:
    def test_thinking_block_rejected(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "blocks": [
                        {"type": "thinking", "text": "hmm"},
                        {"type": "text", "text": "answer"},
                    ],
                },
            ],
        })
        with pytest.raises((ValueError, NotImplementedError), match="[Tt]hinking"):
            enc.encode_segments(sample)

    def test_tool_use_block_rejected(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "blocks": [
                        {"type": "text", "text": "checking"},
                        {"type": "tool_use", "id": "c0", "name": "wx",
                         "input": {"city": "SF"}},
                    ],
                },
            ],
        })
        with pytest.raises((ValueError, NotImplementedError), match="[Tt]ool"):
            enc.encode_segments(sample)

    def test_tool_role_message_rejected(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "sunny"},
                {"role": "tool", "content": "sunny in SF"},
            ],
        })
        with pytest.raises((ValueError, NotImplementedError), match="tool"):
            enc.encode_segments(sample)

    def test_image_block_rejected(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "messages": [
                {
                    "role": "user",
                    "blocks": [
                        {"type": "image", "source": {"url": "http://x/y.png"}},
                        {"type": "text", "text": "describe"},
                    ],
                },
            ],
        })
        with pytest.raises((ValueError, NotImplementedError), match="[Ii]mage"):
            enc.encode_segments(sample)

    def test_tools_declaration_rejected(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "tools": [{"name": "wx", "parameters": {"type": "object"}}],
            "messages": [{"role": "user", "content": "hi"}],
        })
        with pytest.raises(NotImplementedError, match="[Tt]ool"):
            enc.encode_segments(sample)

    def test_thinking_intent_rejected(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "thinking_intent": {"mode": "off"},
            "messages": [{"role": "user", "content": "hi"}],
        })
        with pytest.raises(NotImplementedError, match="[Tt]hinking"):
            enc.encode_segments(sample)

    def test_unsupported_role_rejected(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "developer", "content": "dev"},
            ],
        })
        with pytest.raises(NotImplementedError, match="role"):
            enc.encode_segments(sample)

    def test_multimodal_encode_args_fail_loud(self, kimi_vl_tokenizer):
        """encode() mirrors qwen3's signature; image-stream args must raise a
        semantic NotImplementedError, not an unexpected TypeError, when a
        multimodal flow routes into the P0 text-only renderer."""
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        sample = from_sft_sample({"messages": [{"role": "user", "content": "hi"}]})

        with pytest.raises(NotImplementedError, match="[Mm]ultimodal"):
            enc.encode(sample, spatial_merge_size=2)
        with pytest.raises(NotImplementedError, match="[Mm]ultimodal"):
            enc.encode(sample, decoded_images=[(object(), object())])
        # Defaults stay pure-text and encode fine.
        encoded = enc.encode(sample)
        assert len(encoded.input_ids) > 0


# ---------------------------------------------------------------------------
# TikTokenTokenizer oracle BOS hygiene
# ---------------------------------------------------------------------------


class TestOracleBosHygiene:
    def test_encode_add_special_tokens_false_has_no_bos(self, kimi_vl_tokenizer):
        ids = kimi_vl_tokenizer.encode("hello", add_special_tokens=False)
        assert kimi_vl_tokenizer.bos_token_id not in ids
        assert ids[0] != kimi_vl_tokenizer.bos_token_id

    def test_chat_template_render_has_no_bos_token(self, kimi_vl_tokenizer):
        text = kimi_vl_tokenizer.apply_chat_template(
            [{"role": "user", "content": "hi"}], tokenize=False,
        )
        assert not text.startswith(kimi_vl_tokenizer.bos_token)
        ids = kimi_vl_tokenizer.encode(text, add_special_tokens=False)
        assert ids[0] != kimi_vl_tokenizer.bos_token_id

    def test_rl_prompt_trailer_parity(self, kimi_vl_tokenizer):
        """Full RL prompt: segments + synthesized trailer == jinja oracle."""
        from titaninfra.data.sft.rl_prompt import build_rl_prompt_ids

        sample_json = {
            "system": "be nice",
            "messages": [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "Q2"},
            ],
        }
        oracle_msgs = (
            [{"role": "system", "content": "be nice"}] + sample_json["messages"]
        )
        oracle = _oracle_prompt_ids(kimi_vl_tokenizer, oracle_msgs)
        got = build_rl_prompt_ids(sample_json, kimi_vl_tokenizer, "kimi_vl")
        assert got == oracle
