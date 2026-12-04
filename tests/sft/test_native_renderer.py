"""Phase 0/1 family-side contracts: RenderedPrompt, stop policy single source,
token spans, completion parsing, and the executable prompt-parity oracle.

Scope honesty (design §9): most tests here are CPU/protocol evidence against
the real fixture tokenizers. The pinned Kimi/vLLM 0.33 stop-retention case
is linked to its real probe; no numerical parity or other-engine generality is
claimed.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from titaninfra.data.sft import normalize
from titaninfra.data.sft import renderer as data_renderer
from titaninfra.data.sft.assembler import assemble
from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.encoders import kimi_vl as kimi_vl_encoder
from titaninfra.data.sft.rl_prompt import (
    ParityReport,
    assert_rl_prompt_parity,
    build_rl_prompt_ids,
)
from titaninfra.data.sft.segment import SegKind, Segment, TokenClass
from titaninfra.data.sft.types import (
    RenderedPrompt,
    RenderReceipt,
    StopPolicy,
    TokenSpan,
)
from titaninfra.rl.environments.renderer import KimiVLRenderer, ParsedCompletion

_REPO_ROOT = Path(__file__).resolve().parents[2]

_SAMPLE = {
    "system": "be precise",
    "messages": [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
    ],
}


def _oracle_ids(tokenizer, sample: dict) -> list[int]:
    messages = [dict(m) for m in sample["messages"]]
    if sample.get("system") and messages[0].get("role") != "system":
        messages = [{"role": "system", "content": sample["system"]}] + messages
    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def _receipt() -> RenderReceipt:
    return RenderReceipt(family="kimi_vl", encoder="kimi_vl", renderer="test")


def _stop_policy() -> StopPolicy:
    return StopPolicy(
        family="kimi_vl", stop_token_ids=(), server_eos_token_id=None
    )


# ---------------------------------------------------------------------------
# RenderedPrompt contract
# ---------------------------------------------------------------------------
class TestRenderedPromptContract:
    def test_render_matches_ids_only_path_and_jinja(self, kimi_vl_tokenizer):
        rendered = data_renderer.render_prompt(_SAMPLE, kimi_vl_tokenizer, "kimi_vl")
        assert isinstance(rendered, RenderedPrompt)
        ids_only = build_rl_prompt_ids(_SAMPLE, kimi_vl_tokenizer, "kimi_vl")
        assert list(rendered.token_ids) == ids_only
        assert list(rendered.token_ids) == _oracle_ids(kimi_vl_tokenizer, _SAMPLE)

    def test_spans_tile_exactly_and_mark_generation_boundary(self, kimi_vl_tokenizer):
        rendered = data_renderer.render_prompt(_SAMPLE, kimi_vl_tokenizer, "kimi_vl")
        spans = rendered.token_spans
        assert spans, "spans must be derived from the actual tokenization"
        assert spans[0].start == 0
        assert spans[-1].end == len(rendered.token_ids)
        for prev, nxt in zip(spans, spans[1:], strict=False):
            assert prev.end == nxt.start, "spans must tile without gaps/overlaps"
        generation = [s for s in spans if s.is_generation]
        assert len(generation) == 1
        assert generation[0] is spans[-1], "trailer must be the final span"
        assert all(s.loss_scale == 0.0 for s in spans), (
            "rl_prompt mode masks the whole prompt side"
        )

    def test_exact_truncation_cannot_drop_generation_trailer(self, kimi_vl_tokenizer):
        rendered = data_renderer.render_prompt(_SAMPLE, kimi_vl_tokenizer, "kimi_vl")
        trailer_start = rendered.token_spans[-1].start
        with pytest.raises(ValueError, match="generation-prompt trailer"):
            data_renderer.render_prompt(
                _SAMPLE, kimi_vl_tokenizer, "kimi_vl", max_length=trailer_start
            )

    def test_spans_carry_role_message_and_class(self, kimi_vl_tokenizer):
        rendered = data_renderer.render_prompt(_SAMPLE, kimi_vl_tokenizer, "kimi_vl")
        # Last span per role: the trailer is the final assistant span.
        last_by_role = {}
        for span in rendered.token_spans:
            last_by_role[span.role] = span
        assert last_by_role["system"].kind is SegKind.SYSTEM
        assert last_by_role["assistant"].is_generation
        assert last_by_role["assistant"].token_class is TokenClass.PROTOCOL
        # The historical assistant body is inert prompt content (cleared flag).
        bodies = [
            s for s in rendered.token_spans
            if s.role == "assistant" and s.kind is SegKind.CONTENT
        ]
        assert bodies and all(not s.is_generation for s in bodies)

    def test_receipt_records_family_encoder_trailer_tokenizer(self, kimi_vl_tokenizer):
        rendered = data_renderer.render_prompt(_SAMPLE, kimi_vl_tokenizer, "kimi_vl")
        receipt = rendered.receipt
        assert receipt.family == "kimi_vl"
        assert receipt.encoder == "kimi_vl"
        assert receipt.generation_trailer == "<|im_assistant|>assistant<|im_middle|>"
        assert receipt.renderer
        assert "kimi_vl" in (receipt.tokenizer_name or "")

    def test_render_prompt_requires_family_stop_policy(self, qwen3_tokenizer):
        """Families without a declared stop policy fail loud (no guessing)."""
        with pytest.raises(NotImplementedError, match="stop policy"):
            data_renderer.render_prompt(_SAMPLE, qwen3_tokenizer, "qwen3")

    def test_non_tiling_spans_rejected(self):
        gap = TokenSpan(
            start=3, end=4, kind=SegKind.CONTENT, role="user", msg_index=1,
            is_generation=False, token_class=TokenClass.PROTOCOL, loss_scale=0.0,
        )
        with pytest.raises(AssertionError, match="tile"):
            RenderedPrompt(
                token_ids=(11, 22, 33, 44), stop_policy=_stop_policy(),
                token_spans=(
                    TokenSpan(
                        start=0, end=2, kind=SegKind.CONTENT, role="user",
                        msg_index=0, is_generation=False,
                        token_class=TokenClass.PROTOCOL, loss_scale=0.0,
                    ),
                    gap,
                ),
                receipt=_receipt(),
            )

    def test_short_coverage_rejected(self):
        span = TokenSpan(
            start=0, end=2, kind=SegKind.CONTENT, role="user", msg_index=0,
            is_generation=False, token_class=TokenClass.PROTOCOL, loss_scale=0.0,
        )
        with pytest.raises(AssertionError, match="cover"):
            RenderedPrompt(
                token_ids=(11, 22, 33), stop_policy=_stop_policy(),
                token_spans=(span,), receipt=_receipt(),
            )

    def test_degenerate_span_rejected(self):
        with pytest.raises(ValueError, match="start"):
            TokenSpan(
                start=1, end=1, kind=SegKind.CONTENT, role="user", msg_index=0,
                is_generation=False, token_class=TokenClass.PROTOCOL, loss_scale=0.0,
            )


# ---------------------------------------------------------------------------
# Assembler span channel (default behavior unchanged)
# ---------------------------------------------------------------------------
class TestAssemblerTokenSpans:
    def test_spans_derived_from_actual_segment_tokenization(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        segments = enc.encode_segments(normalize.from_sft_sample(_SAMPLE))
        encoded = assemble(
            segments, kimi_vl_tokenizer, mode="sft", include_token_spans=True,
        )
        spans = encoded.debug["token_spans"]
        assert len(spans) == len(segments)
        for seg, span in zip(segments, spans, strict=True):
            ids = kimi_vl_tokenizer.encode(seg.text, add_special_tokens=False)
            assert span.end - span.start == len(ids)
            assert encoded.input_ids[span.start:span.end] == tuple(ids)

    def test_default_assemble_unchanged(self, kimi_vl_tokenizer):
        enc = get_encoder("kimi_vl", kimi_vl_tokenizer)
        segments = enc.encode_segments(normalize.from_sft_sample(_SAMPLE))
        encoded = assemble(segments, kimi_vl_tokenizer, mode="sft")
        assert "token_spans" not in encoded.debug
        encoded_default = assemble(segments, kimi_vl_tokenizer, mode="sft")
        assert encoded_default == encoded

    def test_spans_follow_merged_runs(self, kimi_vl_tokenizer):
        """Adjacent same-metadata segments merge BEFORE span/token emission,
        so one span covers the jointly tokenized run (BPE seam captured)."""
        meta = dict(
            token_ids=None, kind=SegKind.CONTENT, role="user",
            is_generation=False, token_class=TokenClass.PROTOCOL,
        )
        segs = [
            Segment(text="hello", msg_index=0, **meta),
            Segment(text=" world", msg_index=0, **meta),
            Segment(text="!", msg_index=1, **meta),
        ]
        encoded = assemble(
            segs, kimi_vl_tokenizer, mode="sft", include_token_spans=True,
        )
        spans = encoded.debug["token_spans"]
        assert len(spans) == 2
        joint = kimi_vl_tokenizer.encode("hello world", add_special_tokens=False)
        bang = kimi_vl_tokenizer.encode("!", add_special_tokens=False)
        assert spans[0].start == 0 and spans[0].end == len(joint)
        assert spans[1].start == len(joint) and spans[1].end == len(joint) + len(bang)
        assert encoded.input_ids == tuple(joint) + tuple(bang)


# ---------------------------------------------------------------------------
# Stop policy: single source, construction-time validation
# ---------------------------------------------------------------------------
class TestStopPolicySingleSource:
    def test_renderer_property_projects_family_policy(self, kimi_vl_tokenizer):
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        assert renderer.stop_token_ids == (163586,)
        assert renderer.stop_token_ids == (
            kimi_vl_encoder.KIMI_VL_IM_END_TOKEN_ID,
        )
        assert renderer.stop_policy == kimi_vl_encoder.kimi_stop_policy(kimi_vl_tokenizer)
        assert get_encoder(
            "kimi_vl", kimi_vl_tokenizer,
        ).stop_policy() == renderer.stop_policy

    def test_policy_records_server_eos_and_validated_retention(self, kimi_vl_tokenizer):
        policy = kimi_vl_encoder.kimi_stop_policy(kimi_vl_tokenizer)
        assert policy.server_eos_token_id == kimi_vl_tokenizer.eos_token_id == 163585
        assert policy.retains_stop_token is True

    def test_policy_validates_tokenizer_mismatch_fail_loud(self):
        class _WrongTokenizer:
            eos_token_id = None

            def convert_tokens_to_ids(self, token: str) -> int:
                return 999999

        with pytest.raises(ValueError, match="163586"):
            kimi_vl_encoder.kimi_stop_policy(_WrongTokenizer())

    def test_stop_policy_contract_validation(self):
        with pytest.raises(ValueError, match="non-negative"):
            StopPolicy(
                family="x", stop_token_ids=(-1,), server_eos_token_id=None,
            )

    def test_only_one_literal_definition_in_package(self):
        """163586 may appear exactly once as a literal inside titaninfra/ —
        the family constant. Any second definition is a regression of the
        single-source rule (design §6.1). Files that do not parse as UTF-8
        Python (legacy engine modules with latin-1 coding headers) carry no
        family-template code and are skipped, not silently scanned."""
        package_hits: list[Path] = []
        for path in (_REPO_ROOT / "titaninfra").rglob("*.py"):
            try:
                tree = ast.parse(
                    path.read_text(encoding="utf-8"), filename=str(path),
                )
            except (UnicodeDecodeError, SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and node.value == 163586:
                    package_hits.append(path.relative_to(_REPO_ROOT))
        assert package_hits == [
            Path("titaninfra/data/sft/encoders/kimi_vl.py")
        ], f"163586 literal leaked outside the family constant: {package_hits}"


# ---------------------------------------------------------------------------
# KimiVLRenderer: render() full view + render_prompt() tuple compatibility
# ---------------------------------------------------------------------------
# The rollout contract carries messages only (``Sample.messages``) — no
# separate system channel — so renderer-level tests compare against jinja
# on the same message list (default-system injection then matches on both
# sides).
_MESSAGES_ONLY = {"messages": _SAMPLE["messages"]}


class TestKimiVLRendererViews:
    def test_render_prompt_is_projection_of_render(self, kimi_vl_tokenizer):
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        messages = _SAMPLE["messages"]
        full = renderer.render(messages)
        assert isinstance(full, RenderedPrompt)
        prompt_ids = renderer.render_prompt(messages)
        assert isinstance(prompt_ids, tuple)
        assert prompt_ids == full.token_ids
        assert list(prompt_ids) == build_rl_prompt_ids(
            {"messages": [dict(m) for m in messages]}, kimi_vl_tokenizer, "kimi_vl",
        )
        assert list(prompt_ids) == _oracle_ids(kimi_vl_tokenizer, _MESSAGES_ONLY)

    def test_render_prompt_deterministic(self, kimi_vl_tokenizer):
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        messages = _SAMPLE["messages"]
        assert renderer.render_prompt(messages) == renderer.render_prompt(messages)


# ---------------------------------------------------------------------------
# parse_completion: token-ID based, plain-text Phase 1
# ---------------------------------------------------------------------------
class TestParseCompletion:
    def _body(self, tokenizer, text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    def test_stop_strips_family_stop_tail(self, kimi_vl_tokenizer):
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        ids = self._body(kimi_vl_tokenizer, "The answer is 4.") + [163586]
        parsed = renderer.parse_completion(ids, "stop")
        assert isinstance(parsed, ParsedCompletion)
        assert parsed.content == "The answer is 4."
        assert parsed.stop_token_id == 163586
        assert parsed.diagnostics == ()

    def test_server_eos_tail_is_protocol_too(self, kimi_vl_tokenizer):
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        ids = self._body(kimi_vl_tokenizer, "done") + [163585]
        parsed = renderer.parse_completion(ids, "stop")
        assert parsed.content == "done"
        assert parsed.stop_token_id == 163585

    def test_literal_im_end_text_is_not_misjudged(self, kimi_vl_tokenizer):
        """Content quoting the literal marker keeps it; only the trailing
        protocol stop is stripped. (This tokenizer maps the literal string
        to the special id, so interior occurrences ride token 163586 — a
        text-scanning parser would cut the message in half.)"""
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        content = "quote <|im_end|> exactly"
        body = self._body(kimi_vl_tokenizer, content)
        assert 163586 in body
        parsed = renderer.parse_completion(body + [163586], "stop")
        assert parsed.stop_token_id == 163586
        assert parsed.content == content

    def test_caller_ids_never_mutated(self, kimi_vl_tokenizer):
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        ids = self._body(kimi_vl_tokenizer, "x") + [163586]
        snapshot = list(ids)
        renderer.parse_completion(ids, "stop")
        assert ids == snapshot

    def test_length_retains_partial_verbatim(self, kimi_vl_tokenizer):
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        ids = self._body(kimi_vl_tokenizer, "partial answer")
        parsed = renderer.parse_completion(ids, "length")
        assert parsed.content == "partial answer"
        assert parsed.stop_token_id is None
        assert parsed.diagnostics and "length" in parsed.diagnostics[0]

    def test_stop_without_protocol_tail_diagnosed_not_fabricated(self, kimi_vl_tokenizer):
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        ids = self._body(kimi_vl_tokenizer, "no marker here")
        parsed = renderer.parse_completion(ids, "stop")
        assert parsed.stop_token_id is None
        assert any("contract" in d for d in parsed.diagnostics)

    def test_unknown_finish_reason_fails_loud(self, kimi_vl_tokenizer):
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        with pytest.raises(ValueError, match="finish_reason"):
            renderer.parse_completion([1, 2, 3], "content_filter")

    def test_only_stop_marker_yields_empty_content(self, kimi_vl_tokenizer):
        renderer = KimiVLRenderer(kimi_vl_tokenizer)
        parsed = renderer.parse_completion([163586], "stop")
        assert parsed.content == ""
        assert parsed.stop_token_id == 163586


# ---------------------------------------------------------------------------
# assert_rl_prompt_parity: real executable oracle
# ---------------------------------------------------------------------------
_FAMILY_TOKENS = [
    ("qwen3", "qwen3_tokenizer"),
    ("qwen2_5", "qwen2_5_tokenizer"),
    ("deepseek_v3", "deepseek_v3_tokenizer"),
    ("llama3", "llama3_tokenizer"),
    ("kimi_vl", "kimi_vl_tokenizer"),
    ("gemma4", "gemma4_tokenizer"),
]


class TestParityOracle:
    @pytest.mark.parametrize("family,fixture", _FAMILY_TOKENS)
    def test_parity_executes_and_reports(self, family, fixture, request):
        tokenizer = request.getfixturevalue(fixture)
        report = assert_rl_prompt_parity(_SAMPLE, tokenizer, family=family)
        assert isinstance(report, ParityReport)
        assert report.family == family
        assert report.n_prompt_tokens > 0
        if family == "gemma4":
            # The class-C channel-thought divergence must be explicit.
            assert report.divergences and "class-C" in report.divergences[0]
        else:
            assert report.divergences == ()

    def test_deepseek_v4_remains_not_implemented(self, deepseek_v4_tokenizer):
        with pytest.raises(NotImplementedError, match="Phase 2"):
            assert_rl_prompt_parity(_SAMPLE, deepseek_v4_tokenizer, family="deepseek_v4")

    def test_tools_argument_fails_loud(self, kimi_vl_tokenizer):
        with pytest.raises(NotImplementedError, match="tools"):
            assert_rl_prompt_parity(
                _SAMPLE, kimi_vl_tokenizer, family="kimi_vl",
                tools=[{"name": "x", "parameters": {"type": "object"}}],
            )

    def test_non_rollout_flag_fails_loud(self, kimi_vl_tokenizer):
        with pytest.raises(ValueError, match="add_generation_prompt"):
            assert_rl_prompt_parity(
                _SAMPLE, kimi_vl_tokenizer, family="kimi_vl",
                add_generation_prompt=False,
            )

    def test_mismatch_reports_first_divergence(self, kimi_vl_tokenizer, monkeypatch):
        from titaninfra.data.sft import rl_prompt

        monkeypatch.setattr(rl_prompt, "build_rl_prompt_ids", lambda *a, **k: [1, 2, 3])
        with pytest.raises(AssertionError, match="parity failed"):
            assert_rl_prompt_parity(_SAMPLE, kimi_vl_tokenizer, family="kimi_vl")
