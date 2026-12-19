"""Qwen2.5 full-sample supervision against an independent HF prompt prefix."""

import json
from contextlib import closing
from pathlib import Path

from transformers import PreTrainedTokenizerFast

from titaninfra.config.data import StreamConfig
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_records import convert, read
from titaninfra.data.grain_sources import RawRow
from titaninfra.engine.grain import Processor

ROOT = Path(__file__).resolve().parents[1] / "fixtures/tokenizers/qwen2_5"
LIMIT = 32768


def check_chain(source, tmp_path, count):
    tok = PreTrainedTokenizerFast.from_pretrained(str(ROOT), local_files_only=True)
    processor = Processor(str(ROOT), True, "qwen2_5")
    hf = processor()
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    assert len(rows) == count
    origin = read(source, stream_id="limo").source_id
    lengths = []
    for fmt in ("jsonl", "parquet", "lance"):
        dest = tmp_path / f"limo.{fmt}"
        convert(source, dest, stream_id="limo")
        view = read(dest)
        assert len(view) == count and view.source_id == origin and view.format == fmt
        stream = StreamConfig(
            local=str(dest),
            stream_id="limo",
            family="qwen2_5",
            tokenizer_name="qwen2_5",
            data_type="messages",
            pack_strategy="full_sample",
            add_bos_eos=False,
        )
        for i, record in enumerate(r for batch in view.batches(16) for r in batch):
            assert record.ordinal == i and record.payload == rows[i], (fmt, i)
            if i >= 10 and fmt != "parquet":
                continue
            messages = rows[i]["messages"]
            assert [m["role"] for m in messages] == ["system", "user", "assistant"]
            ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
            prompt = tok.apply_chat_template(
                messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False
            )
            n = len(prompt)
            assert ids[:n] == prompt and 0 < n < len(ids), (fmt, i, len(ids))
            labels = [-100] * n + ids[n:]
            weights = [0.0] * n + [1.0] * (len(ids) - n)
            if i < 10:
                assert len(ids) < LIMIT
                assert len(ids) - n > 100 and 0.5 <= (len(ids) - n) / len(ids) <= 0.995
            if fmt == "parquet":
                lengths.append(len(ids))
            row = RawRow(record.source_id, i, record.payload)
            (out,) = process_window([row], stream, hf, seq_len=LIMIT, epoch=0, start_ordinal=i)
            if len(ids) > LIMIT:
                assert out.reason == "overlength" and out.document is None
                (out,) = process_window([row], stream, hf, seq_len=len(ids), epoch=0, start_ordinal=i)
            assert out.reason is None, (fmt, i, out.reason)
            assert [t[0] for t in out.document] == ids, (fmt, i)
            assert [t[1] for t in out.document] == labels, (fmt, i)
            assert [t[2] if len(t) == 3 else float(t[1] != -100) for t in out.document] == weights, (fmt, i)
            if i == 0:
                single = tmp_path / "single.jsonl"
                single.write_text(json.dumps(rows[0]) + "\n")
                one = tmp_path / f"single-bundle.{fmt}"
                convert(single, one, stream_id="limo")
                check_batch(stream.model_copy(update={"local": str(one)}), processor, ids, labels, weights)
        assert i + 1 == count
        source = dest
    return lengths


def check_batch(stream, processor, ids, labels, weights):
    size = len(ids) - 1
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[processor],
        asset_files=[(str(ROOT / "tokenizer.json"),)],
        label_vocab_size=152064,
        steps=1,
        global_batch_size=1,
        shuffle=False,
        weighted=True,
        budget_policy="cumulative",
        mode="infinite",
    )
    with closing(
        cfg.build(
            dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=size + 1, num_tokens_per_microbatch=size + 1
        )
    ) as dl:
        it = iter(dl)
        u = dl.prepare_step()
        b = next(it)
        assert b.input[:size].tolist() == ids[:-1] and b.labels[:size].tolist() == labels[1:]
        assert b.model_kwargs["loss_kwargs"]["loss_weights"][:size].tolist() == weights[1:]
        assert (
            u.global_input_tokens == size
            and u.global_loss_tokens == sum(weights[1:])
            and b.padding_mask.tolist() == [False] * size + [True]
        )
        dl.commit(u.step)
        assert dl.index == 1


class TestLimoSFTAlignment:
    def test_input_ids_bit_exact(self, tmp_path):
        source = tmp_path / "raw.jsonl"
        with source.open("w") as f:
            for i in range(10):
                messages = [
                    dict(role="system", content="Explain each step and box the answer."),
                    dict(role="user", content="Compute 2 + 2."),
                    dict(
                        role="assistant",
                        content=f"Solution {i}. "
                        + "Check the sum by counting two pairs. " * 20
                        + "Therefore the answer is 4.",
                    ),
                ]
                print(json.dumps(dict(messages=messages)), file=f)
        assert len(check_chain(source, tmp_path, 10)) == 10
