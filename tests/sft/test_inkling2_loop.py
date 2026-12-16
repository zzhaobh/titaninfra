import json
import os
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from titaninfra.data.converter import DataConvertConfig, DataConverter, _prepare_pretrain_item
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.streaming_dataset import _make_pretrain_doc_iter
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


@pytest.mark.parametrize("preload", [False, True])
@pytest.mark.parametrize("messages", [False, True])
def test_bad_jsonl_row_preserves_neighbors(hf, tmp_path, caplog, preload, messages):
    from streaming import LocalDataset

    from titaninfra.data.converter import convert_messages_to_mds, convert_to_mds

    source = tmp_path / "src"
    source.mkdir()
    output = tmp_path / "out"

    def row(i):
        data = {"messages": [QA[0], {"role": "assistant", "content": str(i)}]} if messages else {"text": str(i)}
        return json.dumps(data) + "\n"

    (source / "a.jsonl").write_text('{"id":"missing-column"}\n' + row(1))
    (source / "b.jsonl").write_text(row(2) + "{broken\nnull\n" + row(3))
    kwargs = dict(tokenizer_path=str(ROOT), tokenizer_name=FAMILY, num_workers=2, num_shards=2, preload=preload)
    if messages:
        stats = convert_messages_to_mds(str(source), str(output), family=FAMILY, **kwargs)
    else:
        stats = convert_to_mds(str(source), str(output), add_bos=False, **kwargs)
    docs = list(LocalDataset(local=str(output)))
    assert len(docs) == stats["num_samples" if messages else "samples"] == 3
    assert sorted(json.loads(r["messages"])[-1]["blocks"][0]["text"] if messages else r["text"] for r in docs) == [
        "1",
        "2",
        "3",
    ]
    assert stats["excluded"] == 3
    assert "missing-column" in caplog.text
    assert "b.jsonl:2" in caplog.text and "b.jsonl:3" in caplog.text and "excluded=3" in caplog.text


@pytest.mark.parametrize("preload", [False, True])
def test_reader_failure_never_marks_batch_complete(hf, tmp_path, preload):
    from titaninfra.data.converter import convert_messages_to_mds

    src, out = tmp_path / "src", tmp_path / "mds"
    src.mkdir()
    (src / "a.jsonl").write_text(json.dumps({"messages": QA}))
    (src / "b.parquet").write_bytes(b"incomplete parquet")
    with pytest.raises(RuntimeError, match="reader"):
        convert_messages_to_mds(
            str(src), str(out), str(ROOT), FAMILY, num_workers=1, num_shards=2, checkpoint_interval=2, preload=preload
        )
    assert not (out / "_checkpoint.json").exists() and not (out / "stream_stats.json").exists()


def test_converter_resume_preserves_exclusions(hf, tmp_path):
    from streaming import LocalDataset

    from titaninfra.data.converter import convert_messages_to_mds

    source = tmp_path / "src"
    source.mkdir()
    output = tmp_path / "out"
    (source / "a.jsonl").write_text("{broken\n" + json.dumps({"messages": QA}))
    (source / "b.jsonl").write_text(json.dumps({"messages": QA[:1]}) + "\n" + json.dumps({"messages": QA}))
    kwargs = dict(tokenizer_name=FAMILY, num_workers=1, num_shards=2, checkpoint_interval=1, resume=True)
    counts = convert_messages_to_mds(str(source), str(output), str(ROOT), FAMILY, **kwargs)
    assert counts["num_samples"] == len(LocalDataset(local=str(output))) == 2
    assert counts["excluded"] == 2 and counts["total_tokens"] == 48
    again = convert_messages_to_mds(str(source), str(output), str(ROOT), FAMILY, **kwargs)
    for key in ("num_samples", "excluded", "total_tokens"):
        assert again[key] == counts[key]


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
    from streaming import LocalDataset

    tok = native()
    assert tok.bos_id is None and tok.eos_id == 200006
    texts = ["中文\n换行", "a+<|endoftext|>\n", "B"]
    assert _prepare_pretrain_item({"text": ""}, hf, "text", "t", False, True, True) == ({}, 0)
    source = tmp_path / "text.jsonl"
    source.write_text("".join(json.dumps({"text": t}) + "\n" for t in ["", *texts]))
    output = tmp_path / "mds"
    DataConverter(
        DataConvertConfig(
            source=str(source),
            output=str(output),
            tokenizer_path=str(ROOT),
            tokenizer_name=FAMILY,
            num_shards=1,
            num_workers=1,
            add_bos=False,
            add_eos=True,
            store_token_count=True,
        )
    ).convert()
    rows = list(LocalDataset(local=str(output)))
    assert [r["text"] for r in rows] == texts
    docs = _make_pretrain_doc_iter(rows, tok, "text", "t", True)
    for row, doc in zip(rows, docs, strict=True):
        expected = hf.encode(row["text"], add_special_tokens=False) + [200006]
        assert row["token_count"] == len(doc)
        assert doc == [(t, t) for t in expected]


@pytest.mark.parametrize("content", ["", None, []])
def test_empty_assistant(hf, content):
    with pytest.raises(ValueError, match="target"):
        tokenize_sample({"messages": [QA[0], {"role": "assistant", "content": content}]}, hf, FAMILY)


def test_parallel_hf_tools(hf):
    from titaninfra.data.converter import _prepare_messages_item

    calls = [{"id": k, "function": {"name": k, "arguments": {"a": k}}} for k in ["x", "y"]]
    messages = [
        QA[0],
        {"role": "assistant", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "y", "content": "r1"},
        {"role": "tool", "tool_call_id": "x", "name": "explicit", "content": "r2"},
        QA[1],
    ]
    row, count = _prepare_messages_item({"messages": messages}, hf, "messages", "t", FAMILY)
    out = tokenize_sample({"messages": json.loads(row["messages"])}, hf, FAMILY)
    assert list(zip(out.input_ids, out.labels, strict=True)) == oracle(hf, messages)
    assert count == len(out.input_ids)


def test_unknown_image_reference(hf):
    from titaninfra.data.converter import _prepare_messages_item

    bad = {
        "role": "tool",
        "tool_call_id": "unknown",
        "content": [{"type": "image", "source": {"type": "base64", "data": "abc"}}],
    }
    with pytest.raises(ValueError, match="unknown"):
        _prepare_messages_item({"messages": [QA[0], bad, QA[1]]}, hf, "messages", "t", FAMILY)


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


def test_worker_isolation(hf, monkeypatch, caplog):
    from queue import Queue

    from titaninfra.data import converter as c

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: hf)
    output = Queue()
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
    for rows in (invalid[:2], invalid[2:]):
        src = Queue()
        src.put([{"messages": QA}, *[{**r, "id": "bad"} for r in rows]])
        src.put(c._SENTINEL)
        c._generic_tokenizer_worker(str(ROOT), src, output, "messages", family=FAMILY)
    from unittest.mock import Mock

    writer = Mock()
    result = c._run_heap_packing_loop(output, 2, [writer], None, 1)
    assert result[0] == writer.write.call_count == 2
    assert "excluded=5" in caplog.text
    assert caplog.text.count("id=bad") == 5

    def fail(*args, **kwargs):
        raise ValueError("internal fault")

    monkeypatch.setattr(hf, "encode", fail)
    src.put([{"messages": QA}])
    src.put(c._SENTINEL)
    with pytest.raises(ValueError, match="internal fault"):
        c._generic_tokenizer_worker(str(ROOT), src, output, "messages", family=FAMILY)
    assert output.get()[0] == c._WORKER_ERROR_TAG


def test_reserved(hf):
    token = "<|unused_200054|>"
    with pytest.raises(ValueError, match="200054"):
        _prepare_pretrain_item({"text": token}, hf, "text", "s", False, True, True)
    for sample in (
        {"messages": [QA[0], {"role": "assistant", "content": token}]},
        {"messages": QA, "tools": [{"name": "call", "description": token}]},
    ):
        with pytest.raises(ValueError, match="200054"):
            tokenize_sample(sample, hf, FAMILY)


def test_length_boundary(hf, caplog):
    from titaninfra.config.data import StreamConfig
    from titaninfra.data.streaming_dataset import _make_messages_doc_iter

    cfg = StreamConfig(
        local="test", family=FAMILY, tokenizer_name=FAMILY, data_type="messages", pack_strategy="full_sample"
    )
    row = {"messages": QA, "id": "qa"}
    for truncate in (False, True):
        cfg.truncate_at_last_segment = truncate
        for length in (23, 24):
            assert list(_make_messages_doc_iter([row], hf, cfg, length)) == [oracle(hf, QA)]
        assert list(_make_messages_doc_iter([row, row], hf, cfg, 18)) == []
        assert "id=qa" in caplog.text and "excluded=2" in caplog.text
        caplog.clear()


def test_multi_result_names(hf):
    from titaninfra.config.data import StreamConfig
    from titaninfra.data.streaming_dataset import _make_messages_doc_iter

    calls = [{"type": "tool_use", "name": k, "id": k, "input": {}} for k in ["x", "y"]]
    results = [{"type": "tool_result", "tool_use_id": k, "text": k} for k in ["y", "x"]]
    messages = [QA[0], {"role": "assistant", "blocks": calls}, {"role": "tool", "blocks": results}, QA[1]]
    cfg = StreamConfig(
        local="test",
        family=FAMILY,
        tokenizer_name=FAMILY,
        data_type="messages",
        pack_strategy="full_sample",
        max_turns=2,
    )
    (actual,) = _make_messages_doc_iter([{"messages": messages}], hf, cfg, 512)
    expected = [{"role": "tool", "name": k, "content": k} for k in ["y", "x"]]
    assert actual == oracle(hf, [*expected, QA[1]])


def test_bad_tool_args_json(hf):
    from titaninfra.data.schema import InvalidSampleError

    bad = {"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": '{"x": NaN}'}}]}
    with pytest.raises(InvalidSampleError):
        tokenize_sample({"messages": [QA[0], bad]}, hf, FAMILY)


def test_pretraining_reserved_wire(hf):
    from titaninfra.data.multimodal.lance_to_mds import estimate_est_tokens
    from titaninfra.data.schema import InvalidSampleError

    token = "<|unused_200054|>"
    with pytest.raises(InvalidSampleError, match="200054"):
        estimate_est_tokens([token], [(41, 43)], hf, family=FAMILY)
    with pytest.raises(InvalidSampleError, match="200054"):
        list(_make_pretrain_doc_iter([{"text": token}], native(), "text", "s", True))


def test_empty_text_trace(hf, monkeypatch, caplog):
    from queue import Queue
    from unittest.mock import Mock

    from titaninfra.data import converter as c

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: hf)
    q = Queue()
    out = Queue()
    q.put([{"text": "ok"}, {"id": 2, "text": ""}, {"id": 3, "text": None}, {"id": 4}])
    q.put(None)
    c._generic_tokenizer_worker(str(ROOT), q, out, "pretrain", add_bos=False)
    writer = Mock()
    assert c._run_heap_packing_loop(out, 1, [writer], None, 1)[0] == 1
    assert all(x in caplog.text for x in ("id=2", "id=3", "id=4", "excluded=3"))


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
    from titaninfra.data.converter import _prepare_messages_item

    calls = [{"id": k, "function": {"name": "lookup", "arguments": {}}} for k in ids]
    row = {"messages": [QA[0], {"role": "assistant", "tool_calls": calls}, reply, QA[1]]}
    with pytest.raises(ValueError, match="id"):
        _prepare_messages_item(row, hf, "messages", "s", FAMILY)
    with pytest.raises(ValueError, match="id"):
        tokenize_sample(row, hf, FAMILY)


@pytest.mark.parametrize("field,bad", [("tools", "{}"), ("thinking_intent", "{"), ("loss_config", "[]")])
def test_corrupt_metadata(hf, field, bad):
    from titaninfra.config.data import StreamConfig
    from titaninfra.data.streaming_dataset import _make_messages_doc_iter

    cfg = StreamConfig(local="s", family=FAMILY, tokenizer_name=FAMILY, data_type="messages")
    with pytest.raises(ValueError, match="bad-meta"):
        list(_make_messages_doc_iter([{"id": "bad-meta", "messages": QA, field: bad}], hf, cfg, 128))


def test_conflicting_hf_ids(hf):
    reply = {"role": "tool", "tool_call_id": "a", "tool_use_id": "b", "content": "r"}
    with pytest.raises(ValueError, match="id"):
        tokenize_sample({"messages": [*HISTORY[:3], reply, QA[1]]}, hf, FAMILY)
