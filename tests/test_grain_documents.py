import base64
import io
import json

import lance
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data.grain_sources import IndexedSource, RawRow
from titaninfra.data.packer import PackMode, StreamingPacker


@pytest.fixture
def tok():
    words = ["[UNK]", "q", "a", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<s>", "</s>", "think"]
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)), strict=True)), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", bos_token="<s>", eos_token="</s>")


class TextTokenizer:
    def __init__(self, hf):
        self.hf = hf
        self.bos_id = hf.bos_token_id
        self.eos_id = hf.eos_token_id

    def get_vocab(self):
        return self.hf.get_vocab()

    def encode(self, text, *, add_bos, add_eos):
        return (
            ([self.bos_id] if add_bos else [])
            + self.hf.encode(text, add_special_tokens=False)
            + ([self.eos_id] if add_eos else [])
        )


def cfg(**kwargs):
    return StreamConfig(local="fixture", stream_id="train", tokenizer_name="qwen3_5", family="qwen3_5", **kwargs)


def window(path, rows, indices):
    table = pa.Table.from_pylist(rows)
    if path.suffix == ".lance":
        lance.write_dataset(table, path)
    else:
        pq.write_table(table, path)
    return IndexedSource(path, columns=table.column_names).windows([indices])[0]


def run(rows, tokenizer, config, seq_len=512, epoch=2, start=7):
    from titaninfra.data.grain_documents import process_window

    return process_window(rows, config, tokenizer, seq_len=seq_len, epoch=epoch, start_ordinal=start)


def test_text_occurrences(tmp_path, tok):
    rows = window(tmp_path / "text.parquet", [{"id": "A", "body": None}, {"id": "B", "body": "q a"}], [1, 0, 1])
    tokenizer = TextTokenizer(tok)
    config = cfg(text_key="body", add_bos_eos=False)
    first, bad, last = run(rows, tokenizer, config)
    assert first.document == last.document == [(1, 1), (2, 2)]
    assert bad.document is None and bad.reason == "invalid_text" and bad.business_id == "A"
    assert first.business_id == last.business_id == "B"
    assert len({x.digest for x in (first, bad, last)}) == 3
    assert [tuple(x.occurrence) for x in (first, bad, last)] == [
        (rows[0].digest, "train", 2, i, j) for i, j in enumerate([1, 0, 1], 7)
    ]
    assert run(rows[2:], tokenizer, config, start=9) == [last]
    assert run(rows, tokenizer, config, epoch=3)[0].digest != first.digest
    with pytest.raises(ValueError, match="projection"):
        run(rows, tokenizer, cfg(text_key="missing"))
    bos = run(rows, tokenizer, cfg(text_key="body"), seq_len=1)[0]
    assert bos.document == [(6, 6), (1, 1), (2, 2), (7, 7)] and bos.digest != first.digest


@pytest.mark.parametrize("strategy, widths", [("hard_truncate", [5, 5, 3]), ("sentence_boundary", [4, 5, 4])])
def test_pretrain_document_boundaries(tmp_path, tok, strategy, widths):
    from titaninfra.data.grain_packing import Stream
    from titaninfra.data.grain_plan import Planner

    path = tmp_path / "long.parquet"
    pq.write_table(pa.table({"text": ["q a think a q q a a q a q"]}), path)
    opts = {"sentence_end_tokens": ["think"]} if strategy == "sentence_boundary" else {}
    config = cfg(choose=1, pack_strategy=strategy, **opts)
    stream = Stream(config, IndexedSource(path, columns=["text"]), TextTokenizer(tok), "assets")
    expected = [6, 1, 2, 8, 2, 1, 1, 2, 2, 1, 2, 1, 7]
    planner = Planner([stream], seq_len=4, target=len(expected) - len(widths), shuffle=False)
    step = planner.plan()
    offset = 0
    for row, width in zip(step.rows, widths, strict=True):
        batch, labels = stream.materialize(planner.refs[row.row_id], 4, pad_id=0)
        fragment = expected[offset : offset + width]
        assert batch["input"].tolist() == fragment[:-1] + [0] * (5 - width)
        assert labels.tolist() == fragment[1:] + [-100] * (5 - width)
        offset += width
    assert offset == len(expected)
    planner.ack(step)
    assert planner.plan() is None


@pytest.mark.parametrize("error", [MemoryError, OSError, ValueError, RuntimeError, TypeError])
def test_propagate(tok, monkeypatch, error):
    def fail(*args, **kwargs):
        raise error("fatal")

    monkeypatch.setattr(tok, "encode", fail)
    with pytest.raises(error, match="fatal"):
        run([RawRow("abc", 1, {"text": "q"})], TextTokenizer(tok), cfg())


def chat():
    return [
        {"role": "user", "blocks": [{"type": "text", "text": "q"}]},
        {
            "role": "assistant",
            "weight": 0.4,
            "blocks": [{"type": "thinking", "text": "think"}, {"type": "text", "text": "a"}],
        },
    ]


@pytest.mark.parametrize("mode", ["manual", "auto"])
def test_sft(tmp_path, tok, mode, caplog):
    row = dict(
        messages=chat(),
        tools=[{"name": "search", "description": "query"}],
        thinking_intent={"mode": "on"},
        loss_config={"type_overrides": {"thinking": 0.25}},
    )
    raw = {k: json.dumps(v) for k, v in row.items()}
    config = cfg(data_type="messages", sft_mask_mode=mode)
    typed = window(tmp_path / "a.parquet", [row], [0])
    rows = window(tmp_path / "b.parquet", [raw, {**raw, "messages": "{"}, {**raw, "tools": "{}"}], [1, 0, 2])
    bad, good, invalid = run(rows, tok, config)
    from titaninfra.data.native_documents import _make_messages_doc_iter

    gold = next(_make_messages_doc_iter([raw], tok, config, 512))
    assert bad.reason == "invalid_messages" and invalid.reason == "invalid_tools"
    assert good.document == gold == run(typed, tok, config)[0].document
    weights = [t[2] for t in gold]
    assert set(weights) == ({0.0, 0.4, 0.1} if mode == "manual" else {0.0, 1.0, 0.25})
    assert run(typed, tok, config, len(gold) - 2)[0].reason == "overlength"
    assert not list(_make_messages_doc_iter([raw], tok, config, len(gold) - 2))
    assert any(r.levelname == "WARNING" and "reason=overlength" in r.message for r in caplog.records)
    assert run(typed, tok, config, len(gold) - 1)[0].document == gold
    assert run(typed, tok, config, len(gold))[0].document == gold
    packer = StreamingPacker(len(gold) - 1, PackMode.SFT)
    packer.add_document(good.document)
    packed = next(packer.flush_all())
    assert packed.loss_weights == weights and packed.labels == [t[1] for t in gold]


@pytest.mark.parametrize("field", ["family", "tokenizer_name"])
def test_grain_validation_and_worker_reject_the_same_foreign_encoder_before_io(tmp_path, field):
    from types import SimpleNamespace

    from tests.conftest import make_test_model_config, make_test_train_config
    from titaninfra.config._grain import validate_grain_decoder
    from titaninfra.engine import grain

    model = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal")
    val = StreamConfig(local="missing", data_type="messages", **{field: "llama3"})
    train = make_test_train_config(
        data_loading="streaming", val_streams=[val], eval_steps=1, steps=2, scheduler={"warmup_steps": 0}
    )
    error = f"Grain {field} must match qwen3"
    with pytest.raises(ValueError, match=error):
        validate_grain_decoder(model, train, world_size=1)
    with pytest.raises(ValueError, match=error):
        grain.data_loaders([], train, model, tmp_path, SimpleNamespace(vocab_size=151936))


def test_kimi_thinking_alias_keeps_manual_mask_and_native_tokenizer():
    from recipes.kimi_vl.sft_dist_muon import model, streams, train
    from titaninfra.config._grain import validate_dist_muon_stream
    from titaninfra.config._grain_inputs import grain_inputs
    from titaninfra.data.message_family import THINKING_2506

    (stream,) = streams
    thinking = StreamConfig(
        local=stream.local, family=THINKING_2506, data_type="messages", repeat=1,
        add_bos_eos=False, resolution_policy=ResolutionPolicy(),
    )
    inputs = grain_inputs(model)
    bound = inputs.bind(thinking)
    assert bound.family == THINKING_2506 and bound.tokenizer_name == "kimi_vl"
    assert bound.sft_mask_mode == "manual" and bound.message_mask is not None
    validate_dist_muon_stream(model, train, bound)
    with pytest.raises(ValueError, match="tokenizer_name must match kimi_vl"):
        inputs.bind(thinking.model_copy(update={"tokenizer_name": THINKING_2506}))


def jpeg(color):
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), color).save(buf, format="JPEG")
    return buf.getvalue()


def _binary_image_block(raw):
    return {"type": "image", "source": {"type": "bytes", "data": raw}}


def test_lance(tmp_path, tok):
    images = [jpeg("red"), jpeg("blue")]
    sizes = [{"width": 64, "height": 32}] * 2
    row = dict(metadata={"mml_text": "q[IMG_0][IMG_1]a"}, media=[{"media_bytes": b} for b in images], image_sizes=sizes)
    rows = window(
        tmp_path / "raw.lance",
        [
            row,
            {**row, "metadata": {"mml_text": "[IMG_1][IMG_0]"}},
            {**row, "image_sizes": [dict(width=1, height=1)] * 2},
            {**row, "media": [dict(media_bytes=b"bad")] * 2},
        ],
        [2, 1, 0, 3],
    )
    config = cfg(resolution_policy=ResolutionPolicy(min_pixels=1024), add_bos_eos=False)
    tokenizer = TextTokenizer(tok)
    size, order, good, bad = run(rows, tokenizer, config)
    assert [size.reason, order.reason, bad.reason] == ["image_size", "image_order", "invalid_image"]
    structured = dict(images=images, image_positions=[1, 1], text_segments=["q", "a"])
    other = window(tmp_path / "structured.lance", [structured], [0])
    from titaninfra.data.multimodal.image_processor import preprocess_image
    from titaninfra.data.multimodal.mm_doc_iter import _build_interleaved_doc

    gold = _build_interleaved_doc(
        ["q", "a"],
        [1, 1],
        [preprocess_image(b, min_pixels=1024) for b in images],
        tokenizer,
        (3, 4, 5),
        spatial_merge_size=2,
        add_bos_eos=False,
    )
    for doc in (good.document, run(other, tokenizer, config)[0].document):
        assert doc.tokens == gold.tokens and doc.images[1] == gold.images[1]
        assert torch.equal(doc.images[0], gold.images[0])
    assert run(other, tokenizer, config, 2)[0].reason == "overlength"


@pytest.mark.parametrize("suffix", ["parquet", "lance"])
def test_binary_interleaved_matches_golden(tmp_path, tok, suffix):
    images = [jpeg("red"), jpeg("blue")]
    structured = dict(images=images, image_positions=[1, 1], text_segments=["q", "a"])
    path = tmp_path / f"structured.{suffix}"
    window(path, [structured], [0])
    rows = IndexedSource(path, columns=["images", "image_positions", "text_segments"]).windows([[0]])[0]
    config = cfg(resolution_policy=ResolutionPolicy(min_pixels=1024), add_bos_eos=False)
    tokenizer = TextTokenizer(tok)
    from titaninfra.data.multimodal.image_processor import preprocess_image
    from titaninfra.data.multimodal.mm_doc_iter import _build_interleaved_doc

    gold = _build_interleaved_doc(
        ["q", "a"],
        [1, 1],
        [preprocess_image(b, min_pixels=1024) for b in images],
        tokenizer,
        (3, 4, 5),
        spatial_merge_size=2,
        add_bos_eos=False,
    )
    doc = run(rows, tokenizer, config)[0].document
    assert doc.tokens == gold.tokens and doc.images[1] == gold.images[1]
    assert torch.equal(doc.images[0], gold.images[0])


@pytest.mark.parametrize("suffix", ["parquet", "lance"])
def test_binary_messages_match_golden(tmp_path, tok, suffix):
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = jpeg("pink")
    messages = chat()
    messages[0]["blocks"].insert(0, _binary_image_block(raw))
    source = pa.struct([("type", pa.string()), ("data", pa.binary())])
    block = pa.struct([("type", pa.string()), ("text", pa.string()), ("source", source), ("weight", pa.float64())])
    message = pa.struct(
        [("role", pa.string()), ("content", pa.string()), ("blocks", pa.list_(block)), ("weight", pa.float64())]
    )
    table = pa.table({"messages": pa.array([messages], type=pa.list_(message))})
    path = tmp_path / f"chat.{suffix}"
    if suffix == "parquet":
        pq.write_table(table, path)
    else:
        import lance

        lance.write_dataset(table, str(path))
    rows = IndexedSource(path, columns=table.column_names).windows([[0]])[0]
    config = cfg(data_type="messages", resolution_policy=ResolutionPolicy())
    doc = run(rows, tok, config)[0].document
    from titaninfra.data.native_documents import _make_messages_doc_iter

    gold = next(_make_messages_doc_iter([{"messages": messages}], tok, config, 512, image_decode_workers=1))
    assert doc.tokens == gold.tokens and doc.images[1] == gold.images[1]
    assert torch.equal(doc.images[0], gold.images[0])


def test_vlm_chat(tmp_path, tok):
    messages = chat()
    messages[0]["blocks"].insert(
        0, {"type": "image", "source": {"type": "base64", "data": base64.b64encode(jpeg("pink")).decode()}}
    )
    rows = window(tmp_path / "chat.lance", [dict(messages=json.dumps(messages))], [0])
    config = cfg(data_type="messages", resolution_policy=ResolutionPolicy())
    doc = run(rows, tok, config)[0].document
    from titaninfra.data.native_documents import _make_messages_doc_iter

    gold = next(_make_messages_doc_iter([rows[0].data], tok, config, 512, image_decode_workers=1))
    assert doc.tokens == gold.tokens and doc.images[1] == gold.images[1]
    assert torch.equal(doc.images[0], gold.images[0])
    with pytest.raises(NotImplementedError):
        run(rows, tok, config.model_copy(update={"thinking_scale": 0.2}))


def test_bad_metadata(tok):
    rows = [
        RawRow("s", i, {"sample_id": i, "messages": messages})
        for i, messages in enumerate([chat(), [{"role": "user", "weight": "bad"}], [{"role": "invalid"}]])
    ]
    good, *bad = run(rows, tok, cfg(data_type="messages"))
    assert good.business_id == 0
    assert [d.reason for d in bad] == ["invalid_messages"] * 2


def test_history_media(tok):
    from titaninfra.data.schema import HistoryAction, HistoryPolicy

    turns = chat() + chat()
    for i, payload in [(0, b"corrupt"), (2, jpeg("blue"))]:
        turns[i]["blocks"].insert(0, {"type": "image", "source": {"type": "bytes", "data": payload}})
    config = cfg(
        data_type="messages",
        resolution_policy=ResolutionPolicy(),
        history_policy=HistoryPolicy(keep_last_n=1, per_type={"image": HistoryAction(action="drop")}),
    )
    result = run([RawRow("s", 0, {"messages": turns})], tok, config)[0]
    assert len(result.document.images[1]) == 1


def test_missing_identity(tok):
    rows = [RawRow("snap", i, {"id": "", "sample_id": None, "text": "q"}) for i in [1, 0, 1]]
    outcomes = run(rows, TextTokenizer(tok), cfg())
    assert [o.record_id for o in outcomes] == [("snap", 1), ("snap", 0), ("snap", 1)]
    assert all(o.business_id is None for o in outcomes)
    assert len({o.digest for o in outcomes}) == 3


def test_image_infrastructure(tok, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("storage unavailable")

    raw = jpeg("pink")
    monkeypatch.setattr(Image, "open", fail)
    row = RawRow("snap", 3, dict(id="x", images=[raw], text_segments=["q"], image_positions=[0]))
    with pytest.raises(OSError, match="storage unavailable") as caught:
        run([row], TextTokenizer(tok), cfg(resolution_policy=ResolutionPolicy()))
    assert any("train" in note and "snap" in note and "index=3" in note for note in caught.value.__notes__)


def test_ambiguous_image_layout(tok):
    row = RawRow(
        "snap", 3, dict(media=[], metadata={"mml_text": "a"}, images=[], text_segments=["q"], image_positions=[])
    )
    with pytest.raises(ValueError, match="ambiguous"):
        run([row], TextTokenizer(tok), cfg(resolution_policy=ResolutionPolicy()))


def test_malformed_sft_payload(tok):
    messages = chat()
    messages[0]["blocks"].insert(
        0, {"type": "image", "source": {"type": "base64", "data": "!" + base64.b64encode(jpeg("pink")).decode()}}
    )
    rows = [RawRow("s", 0, dict(messages=messages)), RawRow("s", 1, dict(messages=chat()))]
    bad, good = run(rows, tok, cfg(data_type="messages", resolution_policy=ResolutionPolicy()))
    assert bad.reason == "invalid_sample" and good.document


@pytest.mark.parametrize("key", ["system", "tools", "thinking_intent", "loss_config", "sample_id", "messages"])
def test_projection(tmp_path, tok, key):
    p = tmp_path / "a.parquet"
    row = dict(
        messages=json.dumps(chat()),
        system="hello",
        tools=[dict(name="search", description="find")],
        thinking_intent={"mode": "on"},
        loss_config={"type_overrides": {"thinking": 0.25}},
        sample_id="a",
    )
    pq.write_table(pa.Table.from_pylist([{**row, "unused": 42}]), p)
    src = IndexedSource(p)
    config = cfg(data_type="messages")
    good = run(src.project(list(row)).take([0]), tok, config)[0]
    assert good.business_id == "a" and 0.25 in [t[2] for t in good.document]
    with pytest.raises(ValueError, match="projection"):
        run(src.project(sorted(set(row) - {key})).take([0]), tok, config)


def test_mini_arrow(tmp_path):
    from pathlib import Path

    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(
        str(Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"), local_files_only=True
    )
    config = StreamConfig(local="fixture", tokenizer_name="inkling2_loop", family="inkling2_loop", data_type="messages")
    qa = [dict(role="user", content="2+2?"), dict(role="assistant", content="4")]
    mixed = [qa[0], dict(role="assistant", blocks=[dict(type="text", text="4")])]
    rows = window(tmp_path / "chat.parquet", [dict(messages=mixed)], [0]) + [
        RawRow("s", 0, dict(messages=json.dumps(mixed)))
    ]
    expected = list(
        zip(
            hf.apply_chat_template(qa, return_dict=True)["input_ids"],
            [-100] * 19 + [200001, 200004, 19, 200010, 200006],
            strict=True,
        )
    )
    assert [r.document for r in run(rows, hf, config, 23)] == [expected] * 2
    assert all(r.reason == "overlength" for r in run(rows, hf, config, 22))
    config.sft_mask_mode = "manual"
    mixed[1]["weight"] = 0.25
    doc = run(window(tmp_path / "weighted.parquet", [dict(messages=mixed)], [0]), hf, config, 23)[0].document
    assert [t[2] for t in doc] == [0.0] * 19 + [0.25] * 5


@pytest.mark.parametrize("fault", ["system", "tools", "conflict", "unknown"])
def test_invalid_semantics(tok, fault):
    row = dict(messages=chat())
    if fault == "conflict":
        row["messages"][0]["content"] = "other"
    elif fault == "unknown":
        row["messages"][0]["blocks"].append({"type": "alien"})
    else:
        row[fault] = [{}] if fault == "tools" else 42
    assert run([RawRow("s", 0, row)], tok, cfg(data_type="messages"))[0].reason


def test_summary(tok):
    messages = [
        dict(role="latest_reminder", blocks=[dict(type="history_summary", text="q", style="latest_reminder")]),
        *chat(),
    ]
    rows = [RawRow("s", 0, dict(messages=messages))]
    with pytest.raises(ValueError, match="history capabilities"):
        run(rows, tok, cfg(data_type="messages"))
    assert run(rows, tok, cfg(data_type="messages").model_copy(update={"family": "deepseek_v4"}))[0].document


@pytest.mark.parametrize("strategy", ["no_pack", "sentence_boundary", "hard_truncate"])
def test_image_strategy(tok, strategy):
    from pydantic import ValidationError

    from titaninfra.config import PackStrategy

    config = cfg(data_type="messages", resolution_policy=ResolutionPolicy())
    with pytest.raises(ValidationError, match="full_sample"):
        config.pack_strategy = PackStrategy(strategy)
    assert config.pack_strategy == PackStrategy.FULL_SAMPLE
    # A damaged object reaching the document reader must still fail there.
    object.__setattr__(config, "pack_strategy", PackStrategy(strategy))
    with pytest.raises(ValueError, match="full_sample"):
        run([RawRow("s", 0, dict(messages=chat()))], tok, config)


@pytest.mark.parametrize("sft", [True, False])
def test_extra_pad(tok, sft):
    messages = chat()
    messages[0]["blocks"][0]["text"] = "q <|image_pad|> a"
    row = dict(messages=messages) if sft else dict(images=[], text_segments=["q <|image_pad|> a"], image_positions=[])
    config = cfg(data_type="messages" if sft else "text", resolution_policy=ResolutionPolicy())
    assert run([RawRow("s", 0, row)], tok if sft else TextTokenizer(tok), config)[0].reason


def test_alignment_and_lengths(tok, monkeypatch):
    from types import SimpleNamespace

    from titaninfra.data.sft import alignment_check, dispatch

    calls = []
    monkeypatch.setattr(alignment_check, "validate_hf_alignment", lambda *args: calls.append(1))
    config = cfg(data_type="messages", validate_template_alignment=True)
    rows = [RawRow("s", 0, dict(messages=chat()))] * 3
    run(rows, tok, config, start=999)
    assert calls == [1]
    monkeypatch.setattr(
        dispatch,
        "tokenize_sample",
        lambda *a, **kw: SimpleNamespace(input_ids=[1, 2], labels=[1], loss_weights=None, pixel_values=None),
    )
    with pytest.raises(ValueError):
        run(rows, tok, config)


@pytest.mark.parametrize("nested", [True, False])
def test_mixed_tools(tmp_path, tok, nested):
    tools = [dict(name="a", description="a", parameters={"type": "object"}), dict(name="b")]
    if nested:
        tools = [dict(type="function", function=t) for t in tools]
    row = dict(messages=chat(), tools=tools)
    rows = window(tmp_path / "tools.parquet", [row], [0]) + [
        RawRow("s", 0, dict(messages=json.dumps(chat()), tools=json.dumps(tools)))
    ]
    a, b = run(rows, tok, cfg(data_type="messages", sft_mask_mode="manual"))
    assert a.document and a.document == b.document and any(t[2] == 0.4 for t in a.document)


@pytest.mark.parametrize(
    "bad", [42, {}, [1], [{"type": "unknown"}], [{"type": "text", "text": 42}], [{"type": "text"}]]
)
def test_bad_content(tok, bad):
    row = dict(messages=[dict(role="user", content=bad), chat()[1]])
    assert run([RawRow("s", 0, row)], tok, cfg(data_type="messages"))[0].reason == "invalid_messages"


@pytest.mark.parametrize("sft", [False, True])
@pytest.mark.parametrize("image", [False, True])
def test_stray_end(tok, sft, image):
    text = "q <|vision_end|> a"
    messages = chat()
    messages[0]["blocks"][0]["text"] = text
    if image:
        messages[0]["blocks"].append(dict(type="image", source=dict(type="bytes", data=jpeg("red"))))
    row = (
        dict(messages=messages)
        if sft
        else dict(text_segments=[text], images=[jpeg("red")] if image else [], image_positions=[1] if image else [])
    )
    config = cfg(data_type="messages" if sft else "text", resolution_policy=ResolutionPolicy())
    assert run([RawRow("s", 0, row)], tok if sft else TextTokenizer(tok), config)[0].reason == "image_span"


def test_prompt_parts(tok):
    rows = [
        RawRow("s", 0, dict(messages=[dict(role="user", content=value), chat()[1]]))
        for value in (" q ", [{"type": "text", "text": " q "}])
    ]
    plain, parts = run(rows, tok, cfg(data_type="messages"))
    assert (1, -100) in plain.document and parts.document == plain.document


@pytest.mark.parametrize("kind", ["thinking", "text"])
def test_qwen3_content_blocks(kind):
    from pathlib import Path

    from titaninfra.engine.grain import Processor

    root = Path(__file__).parent / "fixtures/tokenizers/qwen3"
    if not (root / "tokenizer.json").is_file():
        pytest.skip("requires the local Qwen3 tokenizer fixture")
    tokenizer = Processor(str(root), True, "qwen3", False)()
    config = StreamConfig(
        local="fixture",
        stream_id="train",
        family="qwen3",
        data_type="messages",
        pack_strategy="full_sample",
        sft_mask_mode="manual",
        message_mask={},
    )
    parts = [
        dict(type=kind, text="用户想了解量子纠缠的概念"),
        dict(type="text", text="量子纠缠是两个粒子之间的关联现象。"),
    ]
    if kind == "text":
        parts[0]["weight"] = parts[1]["weight"] = 0.5

    def encode(**assistant):
        row = dict(
            messages=[
                dict(role="user", content=[dict(type="text", text="解释量子纠缠")]),
                dict(role="assistant", **assistant),
            ],
            loss_config=dict(type_overrides={"thinking": 0.5}),
        )
        return run([RawRow("s", 0, row)], tokenizer, config)[0]

    expected = encode(blocks=parts)
    assert expected.reason is None
    actual = encode(content=parts)
    assert actual.reason is None and actual.document == expected.document
    if kind == "thinking":
        assert any(t[2] == 0.5 for t in actual.document)
        parts[0]["weight"] = 0
        masked = encode(content=parts)
        assert masked.reason is None and masked.document == encode(blocks=parts).document
        assert masked.document != actual.document
    assert encode(content=parts, blocks=parts).reason == "invalid_messages"
    for bad in (
        dict(type="thinking"),
        dict(type="text", text="hi", weight=True),
        dict(type="image", text="x"),
        dict(type="tool_call", text="x"),
    ):
        assert encode(content=[bad]).reason == "invalid_messages"
