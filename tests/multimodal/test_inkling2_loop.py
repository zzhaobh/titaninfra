import base64
import io

import pytest
import torch
from PIL import Image

from tests.sft.test_inkling2_loop import FAMILY, HISTORY, QA, TOOLS, native, oracle, roundtrip
from tests.sft.test_inkling2_loop import hf as hf_fixture
from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data.multimodal.image_processor import estimate_image_tokens, preprocess_image, sft_images_of
from titaninfra.data.multimodal.mm_collate import MMCollator
from titaninfra.data.native_documents import _make_messages_doc_iter
from titaninfra.data.packer import MMDoc, PackMode, StreamingPacker
from titaninfra.data.sft.dispatch import tokenize_sample

hf = hf_fixture


def image(w, h):
    buf = io.BytesIO()
    Image.new("RGBA", (w, h), (7, 63, 250, 108)).save(buf, "PNG")
    return {"type": "image", "source": {"type": "base64", "data": base64.b64encode(buf.getvalue()).decode()}}


def test_patches():
    raw = base64.b64decode(image(41, 43)["source"]["data"])
    pv, grid = preprocess_image(raw, family=FAMILY)
    assert grid.tolist() == [1, 2, 2]
    assert pv.shape == (4, 40, 40, 3)
    torch.testing.assert_close(
        pv[:, 0, 0], torch.tensor([[121, 144, 223], [91, 115, 194]] * 2)[[0, 1, 1, 0]] / 127.5 - 1
    )
    torch.testing.assert_close(pv[-1, -1, -1], torch.full((3,), -1 / 127.5 - 1))


def packed_inputs(packer):
    (row,) = packer.flush_all()
    inputs = {"input": torch.tensor(row.input_ids[:-1]), "positions": torch.tensor(row.positions[:-1])}
    if row.pixel_values is not None:
        inputs.update(pixel_values=row.pixel_values, grid_thw=row.grid_thw)
    return [(inputs, torch.tensor(row.labels[1:]))]


def test_record_vision_chat(hf, tmp_path):
    messages = HISTORY.copy()
    messages[1] = {"role": "user", "content": [image(83, 10), {"type": "text", "text": "天气"}]}
    messages[3] = {"role": "tool", "tool_call_id": "a", "content": ["晴", image(41, 43)]}
    sample = {"messages": messages, "tools": TOOLS, "thinking_intent": {"effort": 0.345}}
    rows = roundtrip(tmp_path, [sample, {"messages": QA}])
    cfg = StreamConfig(
        local="test",
        family=FAMILY,
        tokenizer_name=FAMILY,
        data_type="messages",
        resolution_policy=ResolutionPolicy(),
        pack_strategy="full_sample",
    )
    mm, text = _make_messages_doc_iter(rows, hf, cfg, 512, image_decode_workers=1)
    assert isinstance(mm, MMDoc) and mm.images[1] == [(1, 1, 3), (1, 2, 2)]
    ref = oracle(hf, messages, tools=TOOLS, reasoning_effort=0.345)
    sizes = iter([3, 4])
    expanded = [pair for pair in ref for _ in range(next(sizes) if pair[0] == 200054 else 1)]
    assert mm.tokens == expanded
    assert text == oracle(hf, QA)
    tok = native()
    packer = StreamingPacker(seq_len=512, mode=PackMode.SFT)
    packer.add_document(mm.tokens, mm.images)
    packer.add_document(text)
    collate = MMCollator(tok, num_tokens_per_microbatch=512, max_context_length=512, pad_id=0)
    batch = collate(packed_inputs(packer))
    assert batch.model_kwargs.keys() == {"pixel_values", "grid_thw", "special_tokens"}
    assert batch.model_kwargs["special_tokens"] == {"image_id": 200054}
    assert batch.model_kwargs["grid_thw"].tolist() == [[1, 1, 3], [1, 2, 2]]
    assert batch.model_kwargs["pixel_values"].shape == (7, 40, 40, 3)
    assert batch.positions[len(expanded)] == 0
    labels = [v for _, v in (expanded + text)[1:]]
    assert batch.labels.tolist() == labels + [-100] * (512 - len(labels))
    rank = collate([({"input": torch.tensor([1, 2])}, torch.tensor([-100, 2]))])
    assert rank.model_kwargs == {"special_tokens": {"image_id": 200054}}
    with pytest.raises(ValueError, match="order"):
        collate([({"input": batch.input, "grid_thw": mm.images[1][::-1], "pixel_values": mm.images[0]}, batch.labels)])
    cfg.max_turns = 1
    (short,) = _make_messages_doc_iter(rows[:1], hf, cfg, 512, image_decode_workers=1)
    assert short == oracle(hf, [messages[0], *QA], tools=TOOLS, reasoning_effort=0.345)


def test_missing_and_truncated(hf):
    msg = {"role": "user", "blocks": [image(41, 43)]}
    sample = {"messages": [*QA, msg, QA[1]]}
    with pytest.raises(ValueError, match="decoded_images"):
        tokenize_sample(sample, hf, FAMILY)
    pixels = torch.zeros(4, 40, 40, 3)
    with pytest.raises(ValueError, match="grid"):
        tokenize_sample(sample, hf, FAMILY, decoded_images=[(pixels, torch.tensor([1, 1, 3]))])
    truncated = tokenize_sample(sample, hf, FAMILY, max_length=24, decoded_images=[(pixels, torch.tensor([1, 2, 2]))])
    assert truncated.pixel_values is None and truncated.grid_thw is None


def test_pretrain_images(hf):
    from titaninfra.data.multimodal.decode_pool import ImageDecodePool
    from titaninfra.data.multimodal.mm_doc_iter import _make_multimodal_pretrain_doc_iter

    tok = native()
    sizes = [(40, 40), (80, 41)]
    raw = [base64.b64decode(image(*size)["source"]["data"]) for size in sizes]
    row = {"text_segments": ["中文", "\n"], "image_positions": [0, 1], "images": raw}
    pool = ImageDecodePool(workers=1, preprocess_kwargs={"family": FAMILY})
    (doc,) = _make_multimodal_pretrain_doc_iter([row], tok, pool)
    assert doc.images[1] == [(1, 1, 1), (1, 2, 2)]
    patches = sum(estimate_image_tokens(*size, family=FAMILY) for size in sizes)
    text_tokens = sum(len(hf.encode(t, add_special_tokens=False)) for t in row["text_segments"])
    assert len(doc.tokens) == patches + 2 * len(sizes) + text_tokens + 1
    assert doc.tokens[-1] == (200006, 200006)
    assert doc.tokens.count((200054, -100)) == 5
    with pytest.raises(ValueError, match="image_positions"):
        list(_make_multimodal_pretrain_doc_iter([{**row, "image_positions": [1, 0]}], tok, pool))


    with pytest.raises(ValueError, match="200054"):
        bad = {**row, "text_segments": ["<|unused_200054|>", "a"]}
        list(_make_multimodal_pretrain_doc_iter([bad], tok, pool))


def test_kept_tool_name(hf):

    messages = HISTORY.copy()
    messages[3] = {"role": "tool", "tool_call_id": "a", "content": ["晴", image(41, 43)]}
    policy = ResolutionPolicy()
    row = {"messages": [messages[0], *QA, *messages[1:]]}
    cfg = StreamConfig(
        local="test",
        family=FAMILY,
        tokenizer_name=FAMILY,
        data_type="messages",
        pack_strategy="full_sample",
        resolution_policy=policy,
        max_turns=2,
    )
    (short,) = _make_messages_doc_iter([row], hf, cfg, 512, image_decode_workers=1)
    ref = oracle(hf, messages)
    assert short.tokens == [p for p in ref for _ in range(4 if p[0] == 200054 else 1)]
    with pytest.raises(ValueError, match="200054"):
        tokenize_sample(
            {"messages": messages[1:], "system": "<|unused_200054|>"}, hf, FAMILY,
            decoded_images=[(torch.zeros(4, 40, 40, 3), torch.tensor([1, 2, 2]))],
        )


def test_image_header_injection(hf):
    messages = HISTORY.copy()
    messages[3] = {"role": "tool", "tool_call_id": "a", "name": "<|unused_200054|>", "content": [image(10, 10)]}
    with pytest.raises(ValueError, match="200054"):
        tokenize_sample(
            {"messages": messages}, hf, FAMILY, decoded_images=[(torch.zeros(1, 40, 40, 3), torch.tensor([1, 1, 1]))]
        )


def test_mixed_pretrain_packer(hf, caplog):
    from titaninfra.data.multimodal.decode_pool import ImageDecodePool
    from titaninfra.data.multimodal.mm_doc_iter import _make_multimodal_pretrain_doc_iter

    tok = native()
    plain = {"text_segments": ["a"], "images": [], "image_positions": []}

    def pic(w):
        return {
            "id": str(w),
            "text_segments": [],
            "images": [base64.b64decode(image(w, w)["source"]["data"])],
            "image_positions": [0],
        }

    pool = ImageDecodePool(workers=1, preprocess_kwargs={"family": FAMILY})
    for rows in ([plain, plain], [plain, pic(40), plain], [plain, pic(160), pic(40), plain]):
        docs = _make_multimodal_pretrain_doc_iter(rows, tok, pool, seq_len=16)
        packer = StreamingPacker(seq_len=16, mode=PackMode.SFT)
        for doc in docs:
            packer.add_document(doc.tokens, doc.images)
        collator = MMCollator(tok, num_tokens_per_microbatch=16, max_context_length=16, pad_id=0)
        batch = collator(packed_inputs(packer))
        assert batch.model_kwargs["special_tokens"] == {"image_id": 200054}
        assert batch.input.tolist().count(200054) == int(len(rows) > 2)
        if len(rows) > 2:
            assert batch.model_kwargs["grid_thw"].tolist() == [[1, 1, 1]]
            assert batch.model_kwargs["pixel_values"].shape == (1, 40, 40, 3)
    assert all(s in caplog.text for s in ("id=160", "excluded=1", "19", "17", "(1, 4, 4)"))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mm", [False, True])
def test_weight_order(hf, reverse, mm):
    from titaninfra.data.token_collators import _FlatTokenCollator

    kwargs = dict(num_tokens_per_microbatch=8, max_context_length=4, pad_id=0)
    collate = MMCollator(hf, **kwargs) if mm else _FlatTokenCollator(**kwargs)
    a = ({"input": torch.tensor([1, 2, 3])}, torch.tensor([-100, 3, 4]))
    b = ({"input": torch.tensor([4, 5, 6]), "loss_weights": torch.tensor([0.0, 0.25, 1.0])}, torch.tensor([-100, 6, 7]))
    if mm:
        a[0].update(input=torch.tensor([200054, 2, 3]), pixel_values=torch.zeros(1, 40, 40, 3), grid_thw=[(1, 1, 1)])
    out = collate([b, a] if reverse else [a, b])
    expected = [0, 0.25, 1, 0, 1, 1] if reverse else [0, 1, 1, 0, 0.25, 1]
    assert out.model_kwargs["loss_kwargs"]["loss_weights"].tolist() == expected + [0, 0]


@pytest.mark.parametrize(
    "history", [{"insert_summary": True}, {"keep_last_n": 1, "per_type": {"image": {"action": "drop"}}}]
)
def test_history_images(hf, history):
    cfg = StreamConfig(
        local="s",
        family=FAMILY,
        tokenizer_name=FAMILY,
        data_type="messages",
        resolution_policy=ResolutionPolicy(),
        history_policy=history,
        max_turns=4,
    )
    messages = [{"role": "user", "blocks": [image(41, 50)]}, QA[1], {"role": "user", "blocks": [image(40, 40)]}, QA[1]]
    docs = _make_messages_doc_iter([{"messages": messages}], hf, cfg, 128, image_decode_workers=1)
    if history.get("insert_summary"):
        with pytest.raises(ValueError, match="insert_summary requires a supplied HistorySummaryBlock"):
            list(docs)
        return
    (doc,) = docs
    assert doc.images[1] == [(1, 1, 1)]
    assert doc.tokens.count((200054, -100)) == 1


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "[]",
        "{}",
        "{",
        [{"role": "user", "blocks": [{"type": "image", "source": {"type": "base64", "data": "AA=="}}]}, QA[1]],
    ],
)
def test_corrupt_row_id(hf, raw):
    cfg = StreamConfig(
        local="s",
        family=FAMILY,
        tokenizer_name=FAMILY,
        data_type="messages",
        resolution_policy=ResolutionPolicy(),
        max_turns=3,
    )
    with pytest.raises(ValueError, match="bad-row"):
        list(_make_messages_doc_iter([{"id": "bad-row", "messages": raw}], hf, cfg, 128, image_decode_workers=1))


def test_strict_images(monkeypatch):
    from titaninfra.data.schema import InvalidSampleError

    pic = image(41, 43)
    raw = base64.b64decode(pic["source"]["data"])
    pic["source"]["data"] += "!"
    with pytest.raises(InvalidSampleError):
        sft_images_of({"messages": [{"role": "user", "blocks": [pic]}, QA[1]]}, strict=True)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(InvalidSampleError):
        preprocess_image(raw, family=FAMILY)

    def oom(*args):
        raise MemoryError

    monkeypatch.setattr(Image, "open", oom)
    with pytest.raises(MemoryError):
        preprocess_image(raw, family=FAMILY)


def test_ambiguous_tool_image(hf):
    calls = [{"type": "tool_use", "id": k, "name": k, "input": {}} for k in ("a", "b")]
    results = [{"type": "tool_result", "tool_use_id": k, "text": k} for k in ("a", "b")]
    messages = [
        QA[0],
        {"role": "assistant", "blocks": calls},
        {"role": "tool", "blocks": [*results, image(1, 1)]},
        QA[1],
    ]
    with pytest.raises(ValueError, match="id"):
        tokenize_sample(
            {"messages": messages}, hf, FAMILY, decoded_images=[(torch.zeros(1, 40, 40, 3), torch.tensor([1, 1, 1]))]
        )
