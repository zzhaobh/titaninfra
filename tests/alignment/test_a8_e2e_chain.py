"""Qwen3 message supervision from RecordV1 through Grain."""

import json
from contextlib import closing
from itertools import islice
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerFast

from titaninfra.config.data import StreamConfig
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_records import convert, read
from titaninfra.data.grain_sources import RawRow
from titaninfra.engine.grain import Processor

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
ROOT = FIXTURES / "tokenizers/qwen3"
SINGLE_TURN_SAMPLE = {
    "messages": [
        {"role": "user", "content": "计算 2+2 等于多少？"},
        {"role": "assistant", "content": "2+2 的结果是 4。"},
    ]
}

MULTI_TURN_SAMPLE = {
    "messages": [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！有什么可以帮你的？"},
        {"role": "user", "content": "帮我写一个 Python hello world"},
        {"role": "assistant", "content": 'print("Hello, world!")'},
    ]
}

WITH_SYSTEM_SAMPLE = {
    "messages": [
        {"role": "system", "content": "你是一个数学助手，回答要简洁。"},
        {"role": "user", "content": "1+1=?"},
        {"role": "assistant", "content": "2"},
    ]
}

BLOCKS_FORMAT_SAMPLE = {
    "messages": [
        {
            "role": "user",
            "blocks": [{"type": "text", "text": "解释量子纠缠"}],
        },
        {
            "role": "assistant",
            "blocks": [
                {"type": "thinking", "text": "用户想了解量子纠缠的概念"},
                {"type": "text", "text": "量子纠缠是两个粒子之间的关联现象。"},
            ],
        },
    ]
}

SAMPLES = [
    SINGLE_TURN_SAMPLE,
    MULTI_TURN_SAMPLE,
    WITH_SYSTEM_SAMPLE,
    BLOCKS_FORMAT_SAMPLE,
    dict(BLOCKS_FORMAT_SAMPLE, loss_config={"type_overrides": {"thinking": 0.5}}),
]


@pytest.fixture(scope="module")
def tokenizer():
    return PreTrainedTokenizerFast.from_pretrained(str(ROOT), local_files_only=True)


def gold(row, tok):
    messages = []
    for m in row["messages"]:
        if "blocks" not in m:
            messages.append(m)
            continue
        msg = {"role": m["role"], "content": ""}
        for b in m["blocks"]:
            assert b["type"] in ("text", "thinking")
            msg["reasoning_content" if b["type"] == "thinking" else "content"] = b["text"]
        messages.append(msg)
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
    labels = [-100] * len(ids)
    weights = [0.0] * len(ids)

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    header = encode("<|im_start|>assistant")
    empty = encode("<think>\n\n</think>")
    end = tok.convert_tokens_to_ids("<|im_end|>")
    scale = row.get("loss_config", {}).get("type_overrides", {}).get("thinking", 1.0)
    turns = 0
    for i, x in enumerate(ids):
        if x != header[0] or ids[i : i + len(header)] != header:
            continue
        turns += 1
        a = i + len(header)
        if ids[a] == encode("\n")[0]:
            a += 1
        z = ids.index(end, a) + 2
        assert ids[z - 1 : z] == encode("\n")
        if ids[a : a + len(empty)] == empty:
            a += len(empty)
        labels[a:z] = ids[a:z]
        weights[a:z] = [1.0] * (z - a)
        if scale != 1:
            start = ids.index(tok.convert_tokens_to_ids("<think>"), a, z) + 1
            stop = ids.index(tok.convert_tokens_to_ids("</think>"), start, z)
            weights[start:stop] = [scale] * (stop - start)
    assert turns == sum(m["role"] == "assistant" for m in messages) > 0
    assert -100 in labels and any(x != -100 for x in labels)
    return ids, labels, weights


def check_rows(rows, tmp_path, tok, *, deliver=False):
    src = tmp_path / "input.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    expected = [gold(r, tok) for r in rows]
    processor = Processor(str(ROOT), True, "qwen3")
    hf = processor()
    source_id = read(src, stream_id="a8").source_id
    for fmt in ("jsonl", "parquet", "lance"):
        dst = tmp_path / f"bundle.{fmt}"
        convert(src, dst, stream_id="a8")
        view = read(dst)
        assert view.source_id == source_id and view.format == fmt
        assert [r.payload for r in view] == rows
        stream = StreamConfig(
            local=str(dst),
            stream_id="a8",
            family="qwen3",
            tokenizer_name="qwen3",
            data_type="messages",
            add_bos_eos=False,
            pack_strategy="full_sample",
        )
        docs = process_window(
            [RawRow(r.source_id, r.ordinal, r.payload) for r in view],
            stream,
            hf,
            seq_len=8192,
            epoch=0,
            start_ordinal=0,
        )
        for doc, (ids, labels, weights) in zip(docs, expected, strict=True):
            assert doc.reason is None
            assert [t[0] for t in doc.document] == ids
            assert [t[1] for t in doc.document] == labels
            assert [t[2] if len(t) == 3 else float(t[1] != -100) for t in doc.document] == weights
        if deliver:
            size = sum(len(ids) for ids, _, _ in expected) - 1
            cfg = GrainLoader.Config(
                streams=[stream],
                processors=[processor],
                asset_files=[(str(ROOT / "tokenizer.json"),)],
                label_vocab_size=152064,
                global_batch_size=1,
                steps=1,
                shuffle=False,
                weighted=True,
            )
            with closing(
                cfg.build(
                    dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=size, num_tokens_per_microbatch=size
                )
            ) as dl:
                it = iter(dl)
                u = dl.prepare_step()
                b = next(it)
                x, y, w = ([v for item in expected for v in item[k]] for k in range(3))
                assert b.input.tolist() == x[:-1] and b.labels.tolist() == y[1:]
                assert b.model_kwargs["loss_kwargs"]["loss_weights"].tolist() == w[1:]
                assert not b.padding_mask.any() and u.global_loss_tokens == sum(v != -100 for v in y[1:])
                dl.commit(u.step)
                assert dl.index == 1
        src = dst
    return expected


def real(path, count, tmp_path, tok):
    with path.open() as f:
        rows = [json.loads(line) for line in islice(f, count)]
    assert len(rows) == count
    check_rows(rows, tmp_path, tok)


@pytest.fixture(scope="module")
def batch(tmp_path_factory, tokenizer):
    return check_rows(SAMPLES, tmp_path_factory.mktemp("chain"), tokenizer, deliver=True)


class TestA8E2EChain:
    @pytest.mark.parametrize("index", range(3), ids=["single_turn", "multi_turn", "with_system"])
    def test_input_ids_match_hf(self, batch, index):
        ids, labels, _ = batch[index]
        assert len(ids) == len(labels) > 0

    def test_batch_all_samples_tokenize_successfully(self, batch):
        assert len(batch) == 5 and batch[3][:2] == batch[4][:2]
        assert 0.5 in batch[4][2] and 0.5 not in batch[3][2]

    def test_real_mds_aime_sft_input_ids_match_hf(self, tmp_path, tokenizer):
        real(FIXTURES / "datasets/aime/sft/train/aime.jsonl", 10, tmp_path, tokenizer)

    def test_basic(self, tmp_path, tokenizer):
        real(FIXTURES / "datasets/sft_test/basic/train.jsonl", 20, tmp_path, tokenizer)
