"""LIMO-style single-turn supervision across five local HF tokenizers."""

import json
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerFast

from titaninfra.config.data import StreamConfig
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_records import convert, read
from titaninfra.data.grain_sources import RawRow
from titaninfra.engine.grain import Processor

FAMILIES = ("qwen2_5", "qwen3", "llama3", "llama4", "deepseek_v3")
ROOT = Path(__file__).resolve().parents[1] / "fixtures/tokenizers"


def _gold(tok, family, messages):
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]

    def render(turns, generate):
        return tok.apply_chat_template(turns, tokenize=True, add_generation_prompt=generate, return_dict=False)

    ids = render(messages, False)
    prompt = render(messages[:-1], True)
    start, end = len(prompt), len(ids)
    assert ids[:start] == prompt and 0 < start < end < 131072
    if family == "qwen3":
        empty = tok.encode("<think>\n\n</think>", add_special_tokens=False)
        assert ids[start : start + len(empty)] == empty
        start += len(empty)
    if family == "llama3":
        header = tok.encode("<|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)
        assert ids[-len(header) :] == header
        end -= len(header)
    labels = [-100] * len(ids)
    labels[start:end] = ids[start:end]
    return ids, labels, len(prompt)


def check_family(family, rows, tmp_path):
    assert len(rows) == 10
    raw = tmp_path / "source.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
    dst = tmp_path / "limo.parquet"
    convert(raw, dst, stream_id="limo")
    records = list(read(dst))
    assert [(r.ordinal, r.payload) for r in records] == list(enumerate(rows))
    root = ROOT / family
    tok = PreTrainedTokenizerFast.from_pretrained(str(root), local_files_only=True)
    cfg = StreamConfig(
        local=str(dst),
        family=family,
        tokenizer_name=family,
        stream_id="limo",
        data_type="messages",
        pack_strategy="full_sample",
        add_bos_eos=False,
    )
    inputs = [RawRow(r.source_id, r.ordinal, r.payload) for r in records]
    processor = Processor(str(root), True, family)()
    if family == "llama4":
        # No native Llama 4 encoder yet. Keep the original independent template comparison.
        from tests.oracle._jinja_oracle._jinja_renderer import tokenize_with_hf_template

        with pytest.raises(ValueError, match="Unknown encoder: 'llama4'"):
            process_window(inputs[:1], cfg, processor, seq_len=131072, epoch=0, start_ordinal=0)
        docs = []
        for row in rows:
            x, y = tokenize_with_hf_template(messages=row["messages"], tokenizer=processor, max_length=131072)
            docs.append(list(zip(x, y, strict=True)))
    else:
        outcomes = process_window(inputs, cfg, processor, seq_len=131072, epoch=0, start_ordinal=0)
        assert all(o.reason is None for o in outcomes)
        docs = [o.document for o in outcomes]
    for i, (row, doc) in enumerate(zip(rows, docs, strict=True)):
        ids, labels, n = _gold(tok, family, row["messages"])
        actual = [t[1] for t in doc]
        assert [t[0] for t in doc] == ids, (family, i)
        assert actual == labels, (family, i)
        assert actual[:n] == [-100] * n
        assert sum(y != -100 for y in actual) == sum(y != -100 for y in labels) > 0
        if family != "llama4":
            assert [t[2] if len(t) == 3 else float(t[1] != -100) for t in doc] == [float(y != -100) for y in labels]


@pytest.mark.parametrize("family", FAMILIES)
def test_limo_supervision(family, tmp_path):
    rows = [
        dict(
            messages=[
                dict(role="system", content="Explain each step and box the answer."),
                dict(role="user", content=f"Compute {i} + 2."),
                dict(role="assistant", content=f"Adding two gives {i + 2}. The answer is {i + 2}."),
            ]
        )
        for i in range(10)
    ]
    check_family(family, rows, tmp_path)
