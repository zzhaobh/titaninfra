from pathlib import Path

import pytest

from titaninfra.data.schema import HistoryPolicy
from titaninfra.data.sft import normalize
from titaninfra.data.sft.assembler import assemble
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.history import require_normalized_history
from titaninfra.data.sft.renderer import parse_completion, render_prompt
from titaninfra.data.sft.segment import SegKind

ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "tokenizers"
FAMILIES = (
    "qwen3", "qwen3_5", "qwen2_5", "llama3", "deepseek_v3",
    "deepseek_v4", "gpt_oss", "gemma4", "kimi_vl",
)


@pytest.fixture(params=FAMILIES)
def family_tokenizer(request):
    family = request.param
    files = ("tiktoken.model", "tokenization_moonshot.py") if family == "kimi_vl" else ("tokenizer.json",)
    if any(not (ROOT / family / name).is_file() for name in files):
        pytest.skip(f"Missing offline tokenizer fixture: {family}")
    if family == "qwen3_5":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(ROOT / family), local_files_only=True)
    else:
        tokenizer = request.getfixturevalue(f"{family}_tokenizer")
    return family, tokenizer


def test_summary_weight_is_zero_in_sft_and_rl():
    from tests.sft.test_summary_capability import ReminderTokenizer

    tokenizer = ReminderTokenizer()
    summary = {"type": "history_summary", "text": "prior", "style": "latest_reminder", "weight": 1.0}
    row = {"messages": [
        {"role": "system", "blocks": [summary]},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]}
    normalized = normalize.from_sft_sample(row)
    require_normalized_history("deepseek_v4", normalized)
    assert normalized.messages[0].weight == 0.0
    assert normalized.messages[0].blocks[0].weight == 1.0
    encoded = tokenize_sample(row, tokenizer, "deepseek_v4", train_on_inputs=True)
    prompt = render_prompt({"messages": row["messages"][:-1]}, tokenizer, "deepseek_v4")
    marker = tokenizer.convert_tokens_to_ids("<｜latest_reminder｜>")
    index = encoded.input_ids.index(marker)
    assert encoded.labels[index] == -100
    assert prompt.token_spans
    assert all(span.loss_scale == 0 for span in prompt.token_spans)


def test_stop_parser_rejects_empty_and_missing_stop_without_mutation(family_tokenizer):
    family, tokenizer = family_tokenizer
    encoder = get_encoder(family, tokenizer)
    stop_ids = encoder.stop_policy().stop_token_ids
    assert stop_ids
    ids = []
    if family == "kimi_vl":
        empty = parse_completion(ids, finish_reason="stop", tokenizer=tokenizer, family=family)
        assert empty.stop_token_id is None and empty.diagnostics
    else:
        with pytest.raises(ValueError):
            parse_completion(ids, finish_reason="stop", tokenizer=tokenizer, family=family)
    assert ids == []
    nonterminal = tokenizer.encode(
        "<|channel|>final<|message|>x" if family == "gpt_oss" else "x",
        add_special_tokens=False,
    )
    assert nonterminal and nonterminal[-1] not in stop_ids
    if family == "kimi_vl":
        result = parse_completion(nonterminal, finish_reason="stop", tokenizer=tokenizer, family=family)
        assert result.stop_token_id is None and result.diagnostics
    else:
        with pytest.raises(ValueError):
            parse_completion(nonterminal, finish_reason="stop", tokenizer=tokenizer, family=family)
    if family == "deepseek_v4":
        with pytest.raises(ValueError, match="Missing </think>"):
            parse_completion([*nonterminal, stop_ids[0]], finish_reason="stop", tokenizer=tokenizer, family=family)
        nonterminal = tokenizer.encode("</think>x", add_special_tokens=False)
    valid_ids = [*nonterminal, stop_ids[0]]
    original = list(valid_ids)
    parse_completion(valid_ids, finish_reason="stop", tokenizer=tokenizer, family=family)
    assert valid_ids == original


def test_truncation_keeps_generation_trailer_and_spans_tiled():
    from tests.sft.test_family_completion_parser import Stub

    tokenizer = Stub()
    row = {"messages": [{"role": "user", "content": "question"}]}
    complete = render_prompt(row, tokenizer, "deepseek_v4")
    truncated = render_prompt(row, tokenizer, "deepseek_v4", max_length=len(complete.token_ids))
    assert truncated.token_ids == complete.token_ids
    assert truncated.token_spans[-1].is_generation
    assert truncated.token_spans[0].start == 0
    assert truncated.token_spans[-1].end == len(truncated.token_ids)


def test_conflicting_summary_styles_are_rejected():
    from tests.sft.test_family_completion_parser import Stub

    row = {"messages": [
        {"role": "system", "blocks": [
            {"type": "history_summary", "text": "old", "style": "system_prefix"},
        ]},
        {"role": "system", "blocks": [
            {"type": "history_summary", "text": "new", "style": "latest_reminder"},
        ]},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]}
    with pytest.raises(ValueError, match="conflicting"):
        tokenize_sample(row, Stub(), "deepseek_v4")


def test_insert_summary_admission_follows_summary_block_capability():
    from tests.sft.test_family_completion_parser import Stub
    from tests.sft.test_summary_capability import ReminderTokenizer

    summary = {"type": "history_summary", "text": "prior", "style": "latest_reminder"}
    row = {"history_policy": {"insert_summary": True}, "messages": [
        {"role": "system", "blocks": [summary]},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]}
    encoded = tokenize_sample(row, ReminderTokenizer(), "deepseek_v4")
    assert encoded.labels[-1] != -100
    with pytest.raises(ValueError, match="history_summary"):
        tokenize_sample(row, Stub(), "qwen3")


def test_dsv4_latest_reminder_accepts_multiturn_history_window():
    messages = tuple({"role": role, "content": str(index)} for index, role in enumerate(
        ("user", "assistant", "user", "assistant", "user")
    ))
    window = normalize.resolve_history_window(
        messages, (1, 3), HistoryPolicy(keep_last_n=1), family="deepseek_v4",
        summarize=lambda _: "summary",
    )
    assert window.summary is not None
    assert window.summary.weight == 0.0


def test_sft_stop_markers_match_family_stop_policy(family_tokenizer):
    family, tokenizer = family_tokenizer
    sample = {"messages": [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]}
    normalized = normalize.from_sft_sample(sample)
    segments = get_encoder(family, tokenizer).encode_segments(normalized)
    marker_segments = [segment for segment in segments if segment.kind is SegKind.STOP_MARKER]
    if not marker_segments:
        pytest.skip(f"{family} emits no standalone stop marker in this sample")
    encoded = assemble(segments, tokenizer, mode="sft", include_token_spans=True)
    policy = get_encoder(family, tokenizer).stop_policy()
    for span in encoded.debug["token_spans"]:
        if span.kind is SegKind.STOP_MARKER:
            span_ids = encoded.input_ids[span.start:span.end]
            assert span_ids and span_ids[0] in policy.stop_token_ids
            assert encoded.labels[span.start] != -100


@pytest.mark.parametrize('other,reason', [('system_prefix', 'at most one'), ('latest_reminder', 'conflicting')])
def test_kimi_duplicate_summary_rejected(other, reason):
    row = {'messages': [
        {'role': 'system', 'blocks': [{'type': 'history_summary', 'text': 'old', 'style': style}]}
        for style in ('system_prefix', other)
    ]}
    with pytest.raises(ValueError, match=reason):
        require_normalized_history('kimi_vl', normalize.from_sft_sample(row))
