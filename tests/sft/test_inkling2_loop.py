import json
import os
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from titaninfra.config import StreamConfig
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_records import convert, read
from titaninfra.data.grain_sources import RawRow
from titaninfra.data.native_documents import _encode_text_to_pairs, _make_messages_doc_iter
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.templates import apply_template, get_template, infer_template_from_model_name

FAMILY = "inkling2_loop"
ROOT = Path(os.getenv("INKLING2_TOKENIZER", Path(__file__).parents[1] / "fixtures/tokenizers" / FAMILY))
QA = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]
TOOLS = [{"type": "function", "function": {"name": "查", "description": "测试", "parameters": {"type": "object"}}}]
HISTORY = [
    {"role": "system", "content": "系统"},
    {"role": "user", "content": "天气"},
    {
        "role": "assistant",
        "name": "查",
        "reasoning_content": "推理",
        "content": "调用",
        "tool_calls": [
            {"id": "a", "function": {"name": "查", "arguments": {"z": 1, "A": {"z": 2, "a": "中文"}}}},
        ],
    },
    {"role": "tool", "tool_call_id": "a", "content": "晴"},
    {"role": "assistant", "content": "晴天"},
    *QA,
]


@pytest.fixture(scope="module")
def hf():
    if not (ROOT / "chat_template.jinja").exists():
        pytest.skip("set INKLING2_TOKENIZER or download tokenizer fixtures")
    return AutoTokenizer.from_pretrained(str(ROOT), local_files_only=True)


def native():
    from titaninfra.data.inkling2_tokenizer import Inkling2Tokenizer

    return Inkling2Tokenizer.Config().build(tokenizer_path=str(ROOT))


def oracle(hf, messages, **kwargs):
    ref = hf.apply_chat_template(messages, return_dict=True, return_assistant_tokens_mask=True, **kwargs)
    return [(i, i if m else -100) for i, m in zip(ref["input_ids"], ref["assistant_masks"], strict=True)]


def roundtrip(tmp_path, rows):
    source = tmp_path / "raw.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "records.parquet"
    manifest = convert(source, output)
    assert manifest.accepted == manifest.written == manifest.read_back == len(rows)
    records = list(read(output))
    assert records == list(read(source))
    assert [record.payload for record in records] == rows
    return [record.payload for record in records]


def test_invalid_jsonl_aborts_conversion(tmp_path):
    source = tmp_path / "raw.jsonl"
    source.write_text('{"text":"before"}\n{broken\n{"text":"after"}\n')
    output = tmp_path / "records.parquet"
    with pytest.raises(ValueError):
        convert(source, output)
    assert not output.exists()


def test_template(hf):
    out = tokenize_sample({"messages": QA}, hf, FAMILY)
    assert len(out.input_ids) == 24
    assert out.labels == (-100,) * 19 + (200001, 200004, 19, 200010, 200006)
    assert infer_template_from_model_name(FAMILY + "/mini") == get_template(FAMILY)
    assert native().apply_chat_template(QA) == hf.apply_chat_template(QA, tokenize=False)


@pytest.mark.parametrize("effort", [None, "none", "minimal", "low", "medium", "high", "xhigh", "max", 0, 0.345, 0.99])
def test_history_tools(hf, effort):
    sample = {"messages": HISTORY, "tools": TOOLS, "thinking_intent": {"effort": effort}}
    out = tokenize_sample(sample, hf, FAMILY)
    kwargs = dict(tools=TOOLS, reasoning_effort=effort)
    assert list(zip(out.input_ids, out.labels, strict=True)) == oracle(hf, HISTORY, **kwargs)
    turns = apply_template(get_template(FAMILY), HISTORY, **kwargs)
    assert "".join(t for t, _ in turns) == hf.apply_chat_template(HISTORY, tokenize=False, **kwargs)


@pytest.mark.parametrize("effort", [-0.01, 1, "0", "wrong", float("nan"), True])
def test_bad_effort(hf, effort):
    with pytest.raises(ValueError, match="effort"):
        tokenize_sample({"messages": QA, "thinking_intent": {"effort": effort}}, hf, FAMILY)


def test_bad_input(hf):
    for args in ("invalid", [], "[]"):
        bad = {"role": "assistant", "tool_calls": [{"function": {"name": "bad", "arguments": args}}]}
        with pytest.raises(ValueError, match="argument"):
            tokenize_sample({"messages": [QA[0], bad]}, hf, FAMILY)
    with pytest.raises(ValueError, match="target"):
        tokenize_sample({"messages": QA[:1]}, hf, FAMILY)


def test_pretrain(hf, tmp_path):
    tok = native()
    assert tok.bos_id is None and tok.eos_id == 200006
    texts = ["中文\n换行", "a+<|endoftext|>\n", "B"]
    rows = roundtrip(tmp_path, [{"text": t} for t in texts])
    for row in rows:
        expected = hf.encode(row["text"], add_special_tokens=False) + [200006]
        assert _encode_text_to_pairs(row["text"], tok, True) == [(t, t) for t in expected]


@pytest.mark.parametrize("content", ["", None, []])
def test_empty_assistant(hf, content):
    with pytest.raises(ValueError, match="target"):
        tokenize_sample({"messages": [QA[0], {"role": "assistant", "content": content}]}, hf, FAMILY)


def test_parallel_hf_tools(hf, tmp_path):

    calls = [{"id": k, "function": {"name": k, "arguments": {"a": k}}} for k in ["x", "y"]]
    messages = [
        QA[0],
        {"role": "assistant", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "y", "content": "r1"},
        {"role": "tool", "tool_call_id": "x", "name": "explicit", "content": "r2"},
        QA[1],
    ]
    (row,) = roundtrip(tmp_path, [{"messages": messages}])
    out = tokenize_sample(row, hf, FAMILY)
    assert list(zip(out.input_ids, out.labels, strict=True)) == oracle(hf, messages)


def test_inline_image_requires_predecode(hf):

    bad = {
        "role": "tool",
        "tool_call_id": "unknown",
        "content": [{"type": "image", "source": {"type": "base64", "data": "abc"}}],
    }
    with pytest.raises(ValueError, match="decoded_images is None"):
        tokenize_sample({"messages": [QA[0], bad, QA[1]]}, hf, FAMILY)


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "content": "show", "blocks": [{"type": "image", "source": {}}]},
        {"role": "assistant", "blocks": [{"type": "text", "text": "a"}], "tool_calls": [{"function": {"name": "f"}}]},
        {"role": "assistant", "blocks": [{"type": "text", "text": "a"}], "reasoning_content": "hidden"},
        {"role": "assistant", "content": "a", "tool_calls": 1},
        {"role": "assistant", "content": [{"type": "thinking", "text": "a"}], "reasoning_content": "b"},
        {"role": "assistant", "content": "a", "reasoning_content": 1},
    ],
)
def test_conflicting_fields(message):
    from titaninfra.data.sft.message_converter import to_ir_messages

    with pytest.raises(ValueError):
        to_ir_messages([message], family=FAMILY)


def test_effective_target(hf):
    empty = {
        "role": "assistant",
        "blocks": [{"type": "text", "text": "a", "weight": 0}, {"type": "text", "text": "", "weight": 1}],
    }
    with pytest.raises(ValueError, match="target"):
        tokenize_sample({"messages": [QA[0], empty]}, hf, FAMILY)
    with pytest.raises(ValueError, match="target"):
        tokenize_sample({"messages": [QA[0], empty, *QA]}, hf, FAMILY, max_length=27, truncate_at_last_segment=True)


def test_effort_family(hf):
    from titaninfra.data.sft.message_converter import to_ir_messages
    from titaninfra.data.validator import validate

    sample = {"messages": to_ir_messages(QA)}
    for value in ("none", "minimal", "max", "xhigh", 0.7):
        sample["thinking_intent"] = {"effort": value}
        assert not validate(sample, family="gpt_oss").ok
        assert validate(sample, family=FAMILY).ok
    sample["thinking_intent"] = {"mode": "off", "effort": 2}
    assert not validate(sample, family=FAMILY).ok
    with pytest.raises(ValueError, match="effort"):
        tokenize_sample(sample, hf, FAMILY)


@pytest.mark.parametrize("effort", [0.7, "xhigh"])
def test_rl_rejects_mini_effort(effort):
    from titaninfra.data.sft.rl_prompt import _rl_prompt_segments

    sample = {"messages": QA[:1], "thinking_intent": {"effort": effort}}
    with pytest.raises(ValueError, match="invalid effort for gpt_oss"):
        _rl_prompt_segments(sample, None, "gpt_oss")


def test_legacy_tool():
    from titaninfra.data.sft.message_converter import to_ir_messages

    message = {
        "role": "tool",
        "tool_call_id": "a",
        "name": "lookup",
        "content": ["hi", {"type": "image", "source": {}}],
    }
    assert to_ir_messages([message], family="qwen3") == [
        {"role": "tool", "blocks": [{"type": "tool_result", "tool_use_id": "a", "text": ""}]}
    ]


def test_invalid_messages_preserve_neighbors(hf, monkeypatch):
    cfg = StreamConfig(local="s", family=FAMILY, tokenizer_name=FAMILY, data_type="messages", pack_strategy="full_sample")
    invalid = [
        {"messages": "{}"},
        {"messages": "{"},
        {"messages": QA, "tools": 1},
        {
            "messages": [
                {"role": "user", "blocks": [{"type": "image", "source": {"type": "base64", "data": 123}}]},
                QA[1],
            ]
        },
        {"messages": QA, "system": "<|unused_200054|>"},
    ]
    samples = [{"messages": QA}, *invalid, {"messages": QA}]
    rows = [RawRow("snapshot", i, dict(sample, id=str(i))) for i, sample in enumerate(samples)]
    outcomes = process_window(rows, cfg, hf, seq_len=512, epoch=0, start_ordinal=0)
    assert outcomes[0].document == outcomes[-1].document == oracle(hf, QA)
    assert [o.business_id for o in outcomes if o.reason] == ["1", "2", "3", "4", "5"]

    def fail(*args, **kwargs):
        raise ValueError("internal fault")

    monkeypatch.setattr(hf, "encode", fail)
    with pytest.raises(ValueError, match="internal fault"):
        process_window(rows[:1], cfg, hf, seq_len=512, epoch=0, start_ordinal=0)


def test_reserved(hf):
    token = "<|unused_200054|>"
    with pytest.raises(ValueError, match="200054"):
        _encode_text_to_pairs(token, native(), True)
    for sample in (
        {"messages": [QA[0], {"role": "assistant", "content": token}]},
        {"messages": QA, "tools": [{"name": "call", "description": token}]},
    ):
        with pytest.raises(ValueError, match="200054"):
            tokenize_sample(sample, hf, FAMILY)


def test_length_boundary(hf, caplog):

    cfg = StreamConfig(
        local="test", family=FAMILY, tokenizer_name=FAMILY, data_type="messages", pack_strategy="full_sample"
    )
    row = {"messages": QA, "id": "qa"}
    for length in (23, 24):
        assert list(_make_messages_doc_iter([row], hf, cfg, length)) == [oracle(hf, QA)]
    assert list(_make_messages_doc_iter([row, row], hf, cfg, 22)) == []
    assert "id=qa" in caplog.text and "excluded=2" in caplog.text


def test_multi_result_names(hf):

    calls = [{"type": "tool_use", "name": k, "id": k, "input": {}} for k in ["x", "y"]]
    results = [{"type": "tool_result", "tool_use_id": k, "text": k} for k in ["y", "x"]]
    messages = [QA[0], {"role": "assistant", "blocks": calls}, {"role": "tool", "blocks": results}, QA[1]]
    cfg = StreamConfig(
        local="test",
        family=FAMILY,
        tokenizer_name=FAMILY,
        data_type="messages",
        pack_strategy="full_sample",
        max_turns=1,
    )
    (actual,) = _make_messages_doc_iter([{"messages": [*QA, *messages]}], hf, cfg, 512)
    tool_calls = [{"id": k, "function": {"name": k, "arguments": {}}} for k in ["x", "y"]]
    expected = [{"role": "tool", "name": k, "content": k} for k in ["y", "x"]]
    assert actual == oracle(hf, [QA[0], {"role": "assistant", "tool_calls": tool_calls}, *expected, QA[1]])


def test_bad_tool_args_json(hf):
    from titaninfra.data.schema import InvalidSampleError

    bad = {"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": '{"x": NaN}'}}]}
    with pytest.raises(InvalidSampleError):
        tokenize_sample({"messages": [QA[0], bad]}, hf, FAMILY)


def test_empty_text_trace(hf):
    cfg = StreamConfig(local="s", family=FAMILY, tokenizer_name=FAMILY, add_bos_eos=False)
    rows = [RawRow("snapshot", i, {"id": i, "text": text}) for i, text in enumerate(["ok", "", None, "end"])]
    outcomes = process_window(rows, cfg, native(), seq_len=128, epoch=0, start_ordinal=0)
    assert [(o.business_id, o.reason) for o in outcomes] == [(0, None), (1, "empty"), (2, "invalid_text"), (3, None)]
    with pytest.raises(ValueError, match="incomplete projection"):
        process_window([RawRow("snapshot", 4, {"id": 4})], cfg, native(), seq_len=128, epoch=0, start_ordinal=0)


def test_legacy_ir_and_effort(hf):
    from titaninfra.data.sft.normalize import from_sft_sample

    sample = {
        "messages": [
            QA[0],
            {"role": "assistant", "blocks": [{"type": "tool_use", "id": "a", "name": "f", "input": None}]},
        ]
    }
    assert from_sft_sample(sample).messages[1].blocks[0].input == {}
    with pytest.raises(ValueError, match="argument"):
        tokenize_sample(sample, hf, FAMILY)
    with pytest.raises(ValueError, match="effort"):
        tokenize_sample({"messages": QA, "thinking_intent": {"effort": "xhigh"}}, hf, "gpt_oss")


@pytest.mark.parametrize(
    "ids,reply",
    [
        ([""], {"role": "tool", "content": "res"}),
        (
            ["x", "y"],
            {
                "role": "tool",
                "tool_call_id": "x",
                "blocks": [{"type": "tool_result", "tool_use_id": "y", "text": "res"}],
            },
        ),
        (["x", "x"], {"role": "tool", "tool_call_id": "x", "content": "a"}),
    ],
)
def test_tool_id_conflicts(hf, ids, reply):

    calls = [{"id": k, "function": {"name": "lookup", "arguments": {}}} for k in ids]
    row = {"messages": [QA[0], {"role": "assistant", "tool_calls": calls}, reply, QA[1]]}
    with pytest.raises(ValueError, match="id"):
        tokenize_sample(row, hf, FAMILY)


@pytest.mark.parametrize("field,bad", [("tools", "{}"), ("thinking_intent", "{"), ("loss_config", "[]")])
def test_corrupt_metadata(hf, field, bad):

    cfg = StreamConfig(local="s", family=FAMILY, tokenizer_name=FAMILY, data_type="messages")
    with pytest.raises(ValueError, match="bad-meta"):
        list(_make_messages_doc_iter([{"id": "bad-meta", "messages": QA, field: bad}], hf, cfg, 128))


def test_conflicting_hf_ids(hf):
    reply = {"role": "tool", "tool_call_id": "a", "tool_use_id": "b", "content": "r"}
    with pytest.raises(ValueError, match="id"):
        tokenize_sample({"messages": [*HISTORY[:3], reply, QA[1]]}, hf, FAMILY)
