"""``build_rl_prompt_ids`` byte parity against HF ``apply_chat_template``.

Phase A scope (the SFT/RL dual-pipeline design's rollout-step contract):
RL rollout case — last message is ``user``, the encoder must
synthesize the family-specific generation prompt trailer so the returned
token ids are byte-identical to::

    tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                  tokenize=True)["input_ids"]

Gemma4 is the documented exception: jinja injects
``<|channel>thought\\n<channel|>`` after ``<|turn>model\\n`` even when no
thinking is requested. titaninfra strips this template-formatting injection
to keep training and inference aligned with vLLM/SGLang's expected
decode (the LLM does not autonomously emit those channel tokens). The
oracle is therefore ``jinja_text.replace("<|channel>thought\\n<channel|>", "")``.

DSv4 is out of scope for Phase 0/1 — its assistant marker is consumed by
task-transition logic inside the user segment, so the synthetic-trailer
approach does not apply cleanly. ``build_rl_prompt_ids(family='deepseek_v4')``
raises ``NotImplementedError`` until Phase 2 introduces a
``_generation_prompt_segments`` contract specifically for DSv4.
"""

from __future__ import annotations

import pytest

# ---------------------------------------------------------------------------
# Oracle helpers
# ---------------------------------------------------------------------------
_GEMMA4_CHANNEL_THOUGHT = "<|channel>thought\n<channel|>"


def _oracle_prompt_ids(tokenizer, messages, *, gemma4_strip: bool = False) -> list[int]:
    """Render with ``apply_chat_template(add_generation_prompt=True)`` then encode.

    Using ``tokenize=False`` then re-encoding (instead of ``tokenize=True``
    directly) keeps the oracle deterministic across HF versions whose
    ``apply_chat_template(tokenize=True)`` may wrap output in BatchEncoding
    or apply extra special_tokens injection. The intent is byte parity at
    the rendered text level.
    """
    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False,
    )
    if gemma4_strip and _GEMMA4_CHANNEL_THOUGHT in text:
        text = text.replace(_GEMMA4_CHANNEL_THOUGHT, "")
    return tokenizer.encode(text, add_special_tokens=False)


def _build(sample_json, tokenizer, family, **kwargs):
    """Thin import wrapper so tests fail with a clear error when the
    helper module is missing instead of a generic ImportError."""
    from titaninfra.data.sft.rl_prompt import build_rl_prompt_ids

    return build_rl_prompt_ids(sample_json, tokenizer, family, **kwargs)


# ---------------------------------------------------------------------------
# Per-family byte parity — single turn, user-only (the RL rollout case)
# ---------------------------------------------------------------------------
class TestSingleTurnParity:
    """Last message is ``user``; encoder must emit the generation prompt."""

    def test_qwen3(self, qwen3_tokenizer):
        sample = {"messages": [{"role": "user", "content": "What is 2+2?"}]}
        oracle = _oracle_prompt_ids(
            qwen3_tokenizer, sample["messages"],
        )
        got = _build(sample, qwen3_tokenizer, "qwen3")
        assert got == oracle

    def test_qwen2_5(self, qwen2_5_tokenizer):
        sample = {"messages": [{"role": "user", "content": "What is 2+2?"}]}
        oracle = _oracle_prompt_ids(
            qwen2_5_tokenizer, sample["messages"],
        )
        got = _build(sample, qwen2_5_tokenizer, "qwen2_5")
        assert got == oracle

    def test_deepseek_v3(self, deepseek_v3_tokenizer):
        sample = {"messages": [{"role": "user", "content": "What is 2+2?"}]}
        oracle = _oracle_prompt_ids(
            deepseek_v3_tokenizer, sample["messages"],
        )
        got = _build(sample, deepseek_v3_tokenizer, "deepseek_v3")
        assert got == oracle

    def test_llama3(self, llama3_tokenizer):
        sample = {"messages": [{"role": "user", "content": "What is 2+2?"}]}
        oracle = _oracle_prompt_ids(
            llama3_tokenizer, sample["messages"],
        )
        got = _build(sample, llama3_tokenizer, "llama3")
        assert got == oracle

    def test_kimi_vl(self, kimi_vl_tokenizer):
        """Kimi-VL P0: trailer ``<|im_assistant|>assistant<|im_middle|>`` synthesized."""
        sample = {"messages": [{"role": "user", "content": "What is 2+2?"}]}
        oracle = _oracle_prompt_ids(kimi_vl_tokenizer, sample["messages"])
        got = _build(sample, kimi_vl_tokenizer, "kimi_vl")
        assert got == oracle

    def test_gemma4_strips_channel_thought(self, gemma4_tokenizer):
        """Gemma4's jinja injects ``<|channel>thought\\n<channel|>`` — we strip it.

        The expected behaviour is documented in titaninfra/data/sft/gen_prompt.py:
        the channel-thought block is template formatting that vLLM does
        not autonomously emit, so training prompts must match the
        post-strip text to avoid train/inference drift.

        Phase 1: gemma4 RL no longer bypasses the segment pipeline — this
        same expectation is now met by the native encoder plus the
        synthesized ``<|turn>model\\n`` trailer (no production jinja).
        """
        sample = {"messages": [{"role": "user", "content": "hi"}]}
        oracle_raw = _oracle_prompt_ids(
            gemma4_tokenizer, sample["messages"], gemma4_strip=False,
        )
        oracle_stripped = _oracle_prompt_ids(
            gemma4_tokenizer, sample["messages"], gemma4_strip=True,
        )
        assert oracle_raw != oracle_stripped, (
            "gemma4 jinja did NOT inject <|channel>thought<channel|>; "
            "test assumption is wrong, channel-strip path is unreachable."
        )
        got = _build(sample, gemma4_tokenizer, "gemma4")
        assert got == oracle_stripped

    def test_gemma4_multi_turn_history_matches_stripped_oracle(self, gemma4_tokenizer):
        """Gemma4 RL walks the shared segment pipeline for real conversations.

        Multi-turn exercises the encoder-side is_generation clearing: the
        middle assistant turn must NOT make the rl_prompt assembler cut the
        prompt early — the synthesized trailer is the generation boundary.
        """
        sample = {
            "system": "you are helpful",
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "second"},
            ],
        }
        oracle_messages = (
            [{"role": "system", "content": sample["system"]}] + sample["messages"]
        )
        oracle_stripped = _oracle_prompt_ids(
            gemma4_tokenizer, oracle_messages, gemma4_strip=True,
        )
        got = _build(sample, gemma4_tokenizer, "gemma4")
        assert got == oracle_stripped
        trailer_ids = gemma4_tokenizer.encode("<|turn>model\n", add_special_tokens=False)
        assert got[-len(trailer_ids):] == trailer_ids

    def test_gemma4_production_path_never_calls_jinja(self, gemma4_tokenizer, monkeypatch):
        """Fail-loud guard that the gemma4 RL path is pure-Python segments.

        The production path must render byte-identical prompts even when
        ``apply_chat_template`` is unavailable; jinja is only the test
        oracle (``assert_rl_prompt_parity``), never a production fallback.
        """
        sample = {
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "second"},
            ],
        }
        # The oracle legitimately uses jinja — capture it BEFORE disabling.
        oracle_stripped = _oracle_prompt_ids(
            gemma4_tokenizer, sample["messages"], gemma4_strip=True,
        )

        def _boom(*args, **kwargs):
            raise AssertionError("production gemma4 RL path called apply_chat_template")

        monkeypatch.setattr(gemma4_tokenizer, "apply_chat_template", _boom)
        got = _build(sample, gemma4_tokenizer, "gemma4")
        assert got  # rendered fine with jinja disabled
        # The jinja-free result still matches the stripped oracle.
        assert got == oracle_stripped


# ---------------------------------------------------------------------------
# Multi-turn with system: ensures encoders thread sample.system + history
# through to the synthesized trailer in the right place.
# ---------------------------------------------------------------------------
class TestMultiTurnParity:
    def test_qwen3_system_plus_two_user_turns(self, qwen3_tokenizer):
        sample = {
            "system": "you are helpful",
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "second"},
            ],
        }
        oracle_messages = (
            [{"role": "system", "content": sample["system"]}] + sample["messages"]
        )
        oracle = _oracle_prompt_ids(qwen3_tokenizer, oracle_messages)
        got = _build(sample, qwen3_tokenizer, "qwen3")
        assert got == oracle

    def test_kimi_vl_default_system_two_turns(self, kimi_vl_tokenizer):
        """Kimi-VL history + default system threads through to the trailer."""
        sample = {
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "second"},
            ],
        }
        oracle = _oracle_prompt_ids(kimi_vl_tokenizer, sample["messages"])
        got = _build(sample, kimi_vl_tokenizer, "kimi_vl")
        assert got == oracle

    def test_kimi_vl_explicit_system(self, kimi_vl_tokenizer):
        sample = {
            "system": "You are Kimi.",
            "messages": [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
            ],
        }
        oracle_messages = (
            [{"role": "system", "content": sample["system"]}] + sample["messages"]
        )
        oracle = _oracle_prompt_ids(kimi_vl_tokenizer, oracle_messages)
        got = _build(sample, kimi_vl_tokenizer, "kimi_vl")
        assert got == oracle

    def test_llama3_two_turns_no_system(self, llama3_tokenizer):
        sample = {
            "messages": [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
            ],
        }
        oracle = _oracle_prompt_ids(llama3_tokenizer, sample["messages"])
        got = _build(sample, llama3_tokenizer, "llama3")
        assert got == oracle


# ---------------------------------------------------------------------------
# Deferred families + input validation
# ---------------------------------------------------------------------------
class TestScopeGuards:
    def test_deepseek_v4_raises_not_implemented(self, qwen3_tokenizer):
        """DSv4 has no Phase-0/1 implementation; must fail loudly with a
        message pointing at Phase 2."""
        sample = {"messages": [{"role": "user", "content": "hi"}]}
        with pytest.raises(NotImplementedError, match="Phase 2"):
            _build(sample, qwen3_tokenizer, "deepseek_v4")

    def test_rejects_unknown_family(self, qwen3_tokenizer):
        sample = {"messages": [{"role": "user", "content": "hi"}]}
        with pytest.raises((KeyError, ValueError)):
            _build(sample, qwen3_tokenizer, "frobnozz")

    def test_rejects_empty_messages(self, qwen3_tokenizer):
        with pytest.raises(ValueError):
            _build({"messages": []}, qwen3_tokenizer, "qwen3")

    def test_rejects_last_message_not_user(self, qwen3_tokenizer):
        """Phase A targets the rollout case (last=user). Samples whose
        last message is already assistant must use the existing
        ``assemble(mode='rl_prompt')`` path with case-1 encoder marks;
        Phase A's synthetic-trailer route would double-emit if applied
        here."""
        sample = {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        }
        with pytest.raises(ValueError, match="last message"):
            _build(sample, qwen3_tokenizer, "qwen3")
