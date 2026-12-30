import base64
import json
import os
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import pytest
import torch
from PIL import Image

from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data.auto_fallback_tokenizer import AutoFallbackTokenizer
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_records import convert, read
from titaninfra.data.sft_utils import load_tokenizer

LOSS_VOCAB = 163840  # deepseek_v3/kimi_vl_a3b
ROOT = (
    Path(os.environ.get("KIMI_VL_TOKENIZER_DIR", Path(__file__).parent / "fixtures/tokenizers/kimi_vl"))
    .expanduser()
    .resolve()
)
FILES = tuple(str(ROOT / name) for name in ("tiktoken.model", "tokenization_moonshot.py", "tokenizer_config.json"))


@pytest.fixture(scope="module", autouse=True)
def assets():
    missing = [name for name in FILES if not Path(name).is_file()]
    if missing:
        message = f"Missing {missing}; set KIMI_VL_TOKENIZER_DIR to a trusted local Kimi-VL tokenizer directory"
        if "KIMI_VL_TOKENIZER_DIR" in os.environ:
            pytest.fail(message)
        pytest.skip(message)
    assert len(hf()) == LOSS_VOCAB + 2
    assert hf().pad_token_id == LOSS_VOCAB - 2
    assert hf().unk_token_id == LOSS_VOCAB - 1
    assert all(0 <= i < LOSS_VOCAB for i in (hf().bos_token_id, hf().eos_token_id))


@lru_cache(None)
def hf():
    return load_tokenizer(str(ROOT), local_files_only=True, trust_remote_code=True)


@lru_cache(None)
def native():
    return AutoFallbackTokenizer(tokenizer_path=str(ROOT))


def encode(text):
    return hf().encode(text, add_special_tokens=False)


def chain(tmp_path, *rows, media=None, reverse=False):
    src = tmp_path / "raw.jsonl"
    src.write_text("".join(json.dumps(row) + "\n" for row in rows))
    opts = dict(media_root=media, stream_id="kimi")
    originals = list(read(src, **opts))
    for ordinal, (row, original) in enumerate(zip(rows, originals, strict=True)):
        expected = dict(row)
        if media:
            expected["images"] = [(media / name).read_bytes() for name in row["image_refs"]]
        assert original.payload == expected
        assert (original.stream_id, original.ordinal, original.split) == ("kimi", ordinal, None)
    formats = ("parquet", "lance", "jsonl")
    if reverse:
        formats += ("lance", "parquet", "jsonl")
    for index, fmt in enumerate(formats):
        dst = tmp_path / f"out-{index}.{fmt}"
        convert(src, dst, **opts)
        assert list(read(dst, format=fmt)) == originals
        yield dst
        src, opts = dst, {}


def loader(path, size, *, training=False, steps=2, **kwargs):
    if "family" not in kwargs:
        kwargs["tokenizer_name"] = "kimi_vl"
    stream = StreamConfig(local=str(path), stream_id="kimi", **kwargs)
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[hf if stream.data_type == "messages" else native],
        asset_files=[FILES],
        label_vocab_size=LOSS_VOCAB,
        steps=steps,
        shuffle=False,
        lookahead=1,
        pad_id=hf().pad_token_id,
        weighted=True,
    )
    if not training:
        cfg = cfg.for_validation(-1)
    return cfg.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=native(),
        vision_processor=None,
        max_context_length=size,
        num_tokens_per_microbatch=size,
    )


def batches(path, size, **kwargs):
    with closing(loader(path, size, **kwargs)) as dl:
        return list(dl)


def check(batch, ids, labels, size, weights=None):
    assert ((0 <= batch.input) & (batch.input < LOSS_VOCAB)).all()
    assert ((batch.labels == -100) | ((0 <= batch.labels) & (batch.labels < LOSS_VOCAB))).all()
    n = len(ids) - 1
    pad = size - n
    assert batch.input.tolist() == ids[:-1] + [hf().pad_token_id] * pad
    assert batch.labels.tolist() == labels[1:] + [-100] * pad
    assert batch.positions.tolist() == list(range(n)) + [-1] * pad
    assert batch.padding_mask.tolist() == [False] * n + [True] * pad
    assert batch.loss_token_counts.item() == sum(y != -100 for y in labels[1:])
    assert batch.routing_token_counts.item() == n
    assert (
        batch.to_input_dict("cpu")["loss_kwargs"]["loss_weights"].tolist()
        == (weights if weights is not None else [float(y != -100) for y in labels[1:]]) + [0.0] * pad
    )


def images(tmp_path):
    media = tmp_path / "assets"
    media.mkdir()
    Image.new("RGB", (56, 28), "red").save(media / "a.png")
    Image.new("RGB", (28, 84), "blue").save(media / "b.png")
    row = dict(
        id="图文", image_refs=["b.png", "a.png", "b.png"], image_positions=[0, 1, 1], text_segments=["先看", "再比较。"]
    )
    return row, media


def image_tokens(counts):
    ids, labels = [hf().bos_token_id], [hf().bos_token_id]
    for count, text in zip(counts, ("先看", "", "再比较。"), strict=True):
        span = encode("<|media_start|>image<|media_content|>" + "<|media_pad|>" * count + "<|media_end|>")
        ids.extend(span + encode(text))
        labels.extend([-100] * len(span) + encode(text))
    ids.append(hf().eos_token_id)
    labels.append(hf().eos_token_id)
    return ids, labels


def check_rgb(batch, colors):
    raw = torch.as_tensor(colors, dtype=torch.uint8).repeat_interleave(196, dim=1)
    actual = batch.model_kwargs["pixel_values"]
    expected = raw.float().div(255).sub(0.5).div(0.5)
    assert actual.dtype == torch.float32 and torch.equal(actual, expected)
    assert torch.equal(actual.add(1).mul(127.5).round().byte(), raw)


def test_images(tmp_path):
    row, media = images(tmp_path)
    ids, labels = image_tokens((3, 2, 3))
    for path in chain(tmp_path, row, media=media):
        (batch,) = batches(
            path, 64, add_bos_eos=True, pack_strategy="full_sample", resolution_policy=ResolutionPolicy(min_pixels=1)
        )
        check(batch, ids, labels, 64)
        kw = batch.model_kwargs
        assert kw["grid_thw"].tolist() == [[1, 6, 2], [1, 2, 4], [1, 6, 2]]
        assert kw["special_tokens"]["image_id"] == hf().convert_tokens_to_ids("<|media_pad|>")
        assert kw["special_tokens"]["video_id"] == kw["special_tokens"]["image_id"]
        assert "mrope_positions" not in kw
        colors = torch.tensor([[0, 0, 255]] * 12 + [[255, 0, 0]] * 8 + [[0, 0, 255]] * 12, dtype=torch.uint8)
        check_rgb(batch, colors)


def test_images_overlength_excluded(tmp_path):
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow
    from titaninfra.data.packer import MMDoc

    row, media = images(tmp_path)
    raw = dict(row, images=[(media / name).read_bytes() for name in row["image_refs"]])
    ids, labels = image_tokens((3, 2, 3))
    config = StreamConfig(
        local=str(tmp_path),
        stream_id="kimi",
        tokenizer_name="kimi_vl",
        data_type="text",
        add_bos_eos=True,
        pack_strategy="full_sample",
        resolution_policy=ResolutionPolicy(min_pixels=1),
    )

    def process(limit):
        (result,) = process_window(
            [RawRow("source", 0, raw)], config, native(), seq_len=limit, epoch=0, start_ordinal=0
        )
        return result

    exact = process(len(ids) - 1)
    assert exact.reason is None and isinstance(exact.document, MMDoc)
    assert exact.document.tokens == list(zip(ids, labels, strict=True))
    for limit in (len(ids) - 2, 8):
        result = process(limit)
        assert result.document is None and result.reason == "overlength"


def test_long_text(tmp_path):
    row = dict(id=42, text="中文与 English 123！\n" * 13)
    ids = [hf().bos_token_id, *encode(row["text"]), hf().eos_token_id]
    size = 16
    chunks = [ids[i : i + size + 1] for i in range(0, len(ids), size + 1)]
    assert len(chunks) > 2 and 1 < len(chunks[-1]) < size
    for path in chain(tmp_path, row):
        for batch, chunk in zip(
            batches(path, size, add_bos_eos=True, pack_strategy="hard_truncate"), chunks, strict=True
        ):
            check(batch, chunk, chunk, size)


def test_messages(tmp_path):
    messages = [dict(role="user", content="问好"), dict(role="assistant", content="你好！")]
    row = dict(
        id="对话", messages=[dict(role=m["role"], blocks=[dict(type="text", text=m["content"])]) for m in messages]
    )
    ids = encode(hf().apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
    answer = encode("你好！<|im_end|>")
    assert ids[-len(answer) :] == answer
    for path in chain(tmp_path, row):
        (batch,) = batches(path, 64, data_type="messages", sft_mask_mode="manual")
        check(batch, ids, [-100] * (len(ids) - len(answer)) + answer, 64)


@pytest.mark.parametrize("token_id", [163840, 163841])
@pytest.mark.parametrize("side", ["input", "target"])
def test_reserved(tmp_path, token_id, side):
    token = hf().convert_ids_to_tokens(token_id)
    text = token + "A" if side == "input" else "A" + token
    assert encode(text) == ([token_id] + encode("A") if side == "input" else encode("A") + [token_id])
    path = next(chain(tmp_path, dict(text=text)))
    with closing(loader(path, 1, training=True, add_bos_eos=False, pack_strategy="full_sample")) as dl:
        with pytest.raises(ValueError, match=f"{side} {token_id} .*outside"):
            dl.prepare_step()


def advance(dl, ids, labels, step):
    info = dl.prepare_step()
    assert info.gas == 1 and info.global_input_tokens == dl.target == len(ids) - 1
    assert info.physical_slots == dl.target and info.in_row_padding == info.dummy_slots == 0
    assert info.global_loss_tokens == sum(y != -100 for y in labels[1:])
    batch = next(iter(dl))
    check(batch, ids, labels, dl.target)
    dl.commit(info.step)
    assert dl.index == step
    assert json.loads(dl.state_dict()["data_plan"])["occurrences"]["kimi"] == dict(
        admitted=2, trained=step, excluded=0, pending=2 - step, dropped=0, calibration=0, partial_tokens=0
    )
    return info, batch


@pytest.mark.parametrize("visual", [False, True])
def test_resume(tmp_path, visual):
    if visual:
        first, media = images(tmp_path)
        Image.new("RGB", (28, 84), "lime").save(media / "c.png")
        second = dict(first, id="图文二", image_refs=["a.png", "c.png", "b.png"])
        before, after = image_tokens((3, 2, 3)), image_tokens((2, 3, 3))
        size = 25
    else:
        first, second = dict(text="甲 123 甲 456"), dict(text="乙 456 乙 123")
        media = None

        def text_tokens(row):
            ids = [hf().bos_token_id, *encode(row["text"]), hf().eos_token_id]
            return ids, ids

        before, after = text_tokens(first), text_tokens(second)
        size = 8
    parquet, *destinations = chain(tmp_path, first, second, media=media, reverse=True)
    assert len(destinations) == 5

    def train(path):
        return closing(
            loader(
                path,
                size,
                training=True,
                repeat=1.0,
                add_bos_eos=True,
                pack_strategy="full_sample",
                resolution_policy=ResolutionPolicy(min_pixels=1) if visual else None,
            )
        )

    with train(parquet) as ref:
        initial, first_batch = advance(ref, *before, step=1)
        state = ref.state_dict()
        assert ref.index == 1
        expected, batch = advance(ref, *after, step=2)
        assert expected.realized_digest != initial.realized_digest
        assert not torch.equal(first_batch.input, batch.input)
        if visual:
            assert first_batch.model_kwargs["grid_thw"].tolist() == [[1, 6, 2], [1, 2, 4], [1, 6, 2]]
            assert batch.model_kwargs["grid_thw"].tolist() == [[1, 2, 4], [1, 6, 2], [1, 6, 2]]
            colors = torch.tensor([[255, 0, 0]] * 8 + [[0, 255, 0]] * 12 + [[0, 0, 255]] * 12, dtype=torch.uint8)
            check_rgb(batch, colors)
            assert not torch.equal(first_batch.model_kwargs["pixel_values"], batch.model_kwargs["pixel_values"])
        for path in destinations:
            with train(path) as resumed:
                resumed.load_state_dict(state)
                assert resumed.index == 1 and resumed.state_dict() == state
                actual, other = advance(resumed, *after, step=2)
                assert actual == expected
                assert resumed.index == ref.index == 2 and resumed.state_dict() == ref.state_dict()
                for name in ("input", "labels", "positions", "padding_mask", "model_kwargs"):
                    torch.testing.assert_close(getattr(other, name), getattr(batch, name), rtol=0, atol=0)


CHAT = dict(
    data_type="messages",
    pack_strategy="full_sample",
    sft_mask_mode="manual",
    resolution_policy=ResolutionPolicy(min_pixels=1),
)


def chat_row(media, names, answer):
    def image(name):
        return dict(
            type="image", source=dict(type="base64", data=base64.b64encode((media / name).read_bytes()).decode())
        )

    blocks = [dict(type="text", text="先看"), image(names[0]), dict(type="text", text="再看"), image(names[1])]
    return dict(
        messages=[dict(role="user", blocks=blocks), dict(role="assistant", blocks=[dict(type="text", text=answer)])]
    )


def chat_oracle(row, counts):
    user, reply = row["messages"]
    answer = reply["blocks"][0]["text"]
    wire = hf().apply_chat_template(
        [dict(role="user", content=user["blocks"]), dict(role="assistant", content=answer)],
        tokenize=False,
        add_generation_prompt=False,
    )
    marker = "<|media_pad|>"
    left, middle, right = wire.split(marker)
    ids = encode(left + marker * counts[0] + middle + marker * counts[1] + right)
    supervised = encode(answer + "<|im_end|>")
    assert ids[-len(supervised) :] == supervised
    return ids, [-100] * (len(ids) - len(supervised)) + supervised


def test_image_chat(tmp_path):
    _, media = images(tmp_path)
    first = chat_row(media, ["a.png", "b.png"], "A")
    second = chat_row(media, ["b.png", "a.png"], "B")
    before = chat_oracle(first, (2, 3))
    after = chat_oracle(second, (3, 2))
    size = len(before[0]) - 1
    parquet, lance, jsonl = chain(tmp_path, first, second)

    def train(path):
        return closing(loader(path, size, training=True, repeat=1.0, **CHAT))

    def pixels(batch, reverse):
        grids = [[1, 2, 4], [1, 6, 2]]
        colors = [[255, 0, 0]] * 8 + [[0, 0, 255]] * 12
        if reverse:
            grids.reverse()
            colors.reverse()
        assert batch.model_kwargs["grid_thw"].tolist() == grids
        check_rgb(batch, colors)

    with train(parquet) as ref:
        initial, b = advance(ref, *before, step=1)
        assert initial.global_trajectories == 1
        pixels(b, False)
        state = ref.state_dict()
        expected, b = advance(ref, *after, step=2)
        assert expected.global_trajectories == 1 and initial.realized_digest != expected.realized_digest
        pixels(b, True)
        for path in (lance, jsonl):
            with train(path) as dl:
                dl.load_state_dict(state)
                actual, b = advance(dl, *after, step=2)
                assert actual == expected and dl.state_dict() == ref.state_dict()
                pixels(b, True)


@pytest.mark.parametrize("fault", ["missing", "assistant", "marker", "short"])
def test_reject_image_chat(tmp_path, fault):
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow

    _, media = images(tmp_path)
    row = chat_row(media, ["a.png", "b.png"], "A")
    size = len(chat_oracle(row, (2, 3))[0]) - 1
    user, reply = row["messages"]
    if fault == "missing":
        del user["blocks"][1]["source"]
    elif fault == "assistant":
        reply["blocks"].append(user["blocks"].pop())
    elif fault == "marker":
        user["blocks"][0]["text"] += "<|media_pad|>"
    else:
        size -= 1
    config = StreamConfig(local=str(tmp_path), stream_id="kimi", tokenizer_name="kimi_vl", **CHAT)
    (result,) = process_window(
        [RawRow("source", 0, row, frozenset(row))], config, hf(), seq_len=size, epoch=0, start_ordinal=0
    )
    assert result.document is None and result.reason
    if fault == "short":
        assert result.reason == "overlength"


def test_mixed_cpt(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch.distributed.checkpoint as dcp

    from examples.api_tour import build_config, convert_records

    _, train, templates = build_config()
    size = train.seq_len
    text, chat = tmp_path / "raw.jsonl", tmp_path / "raw.parquet"
    documents, messages, answers = [], [], []
    with text.open("w") as out:
        for i in range(13):
            body = f"文档 {i} 测试 甲乙。"
            body += " x" * (2 * size - len(encode(body)))
            ids = [hf().bos_token_id, *encode(body), hf().eos_token_id]
            assert len(ids) == 2 * (size + 1)
            documents.append(ids)
            out.write(json.dumps(dict(id=f"t-{i}", text=body)) + "\n")

    def wire(prompt, answer):
        msgs = [dict(role="user", content=prompt), dict(role="assistant", content=answer)]
        return encode(hf().apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

    for i in range(25):
        prompt, answer = f"回答以下问题 {i}。", f"答 {i}。"
        answer += " x" * (size + 1 - len(wire(prompt, answer)))
        ids = wire(prompt, answer)
        target = encode(answer + "<|im_end|>")
        assert len(ids) == size + 1 and ids[-len(target) :] == target
        answers.append((ids, [-100] * (len(ids) - len(target)) + target))
        messages.append(
            dict(
                id=f"m-{i}",
                messages=[
                    dict(role=r, blocks=[dict(type="text", text=t)])
                    for r, t in [("user", prompt), ("assistant", answer)]
                ],
            )
        )
    pq.write_table(pa.Table.from_pylist(messages), chat)
    convert_records(text, chat, tmp_path)

    def mixed(paths):
        streams = [
            s.model_copy(update=dict(local=str(path), tokenizer_name="kimi_vl", family="kimi_vl"))
            for s, path in zip(templates, paths, strict=True)
        ]
        cfg = GrainLoader.Config(
            streams=streams,
            processors=[native, hf],
            asset_files=[FILES] * 2,
            label_vocab_size=LOSS_VOCAB,
            seed=train.shuffle_seed,
            shuffle=train.shuffle,
            steps=train.steps,
            num_workers=0,
            prefetch=1,
            global_batch_size=train.global_batch_size,
            weighted=True,
            pad_id=hf().pad_token_id,
        )
        return closing(
            cfg.build(
                dp_world_size=1,
                dp_rank=0,
                dp_ranks=[0],
                tokenizer=native(),
                max_context_length=size,
                num_tokens_per_microbatch=size,
                vision_processor=None,
            )
        )

    def run(dl):
        info = dl.prepare_step()
        assert info.global_input_tokens == 32768 and info.gas == 8
        assert dl.planner.weights == {"text": 0.7, "messages": 0.3}
        it = iter(dl)
        seen = []
        for ref in dl.planner.refs:
            (span,) = ref.spans
            sid = ref.row.stream_id
            idx = span.occurrence.index
            source = dl.local[sid].source
            business_id = source.take([idx])[0].data["id"]
            if sid == "text":
                assert business_id == f"t-{idx}"
                assert span.start in (0, size + 1) and span.stop == span.start + size + 1
                ids = labels = documents[idx][span.start : span.stop]
            else:
                assert sid == "messages" and business_id == f"m-{idx}"
                assert (span.start, span.stop) == (0, size + 1)
                ids, labels = answers[idx]
            check(next(it), ids, labels, size)
            seen.append((business_id, span.start))
        dl.commit(info.step)
        assert dl.planner.audit == {"text": {}, "messages": {}}
        assert dl.planner.state["weights"] == dl.planner.weights
        print(seen, info.per_stream, dl.planner.occurrences)
        return info, seen, dl.state_dict()

    checkpoint = tmp_path / "step1"
    with mixed((text, chat)) as dl:
        first = run(dl)
        dcp.save({"loader": dl}, checkpoint_id=checkpoint, no_dist=True)
        following = [run(dl), run(dl)]
        assert all(dl.planner.completed[sid] > 0 for sid in ("text", "messages"))
    with mixed((tmp_path / "text.parquet", tmp_path / "messages.jsonl")) as dl:
        dcp.load({"loader": dl}, checkpoint_id=checkpoint, no_dist=True)
        assert dl.index == 1 and dl.state_dict() == first[2]
        assert [run(dl), run(dl)] == following


THINKING = "kimi_vl_thinking_2506"


@pytest.mark.parametrize("visual", [False, True])
@pytest.mark.parametrize("reason", ["先算 2+2", None])
def test_thinking_2506(tmp_path, visual, reason):
    from scripts.data.prepare_fsb import prepare

    answer = "答案是四。"
    if visual:
        _, media = images(tmp_path)
        row = chat_row(media, ["a.png", "b.png"], answer)
        if reason:
            row["messages"][1]["blocks"].insert(0, dict(type="thinking", text=reason))
        prompt = row["messages"][0]["blocks"]
        paths = list(chain(tmp_path, row))
    else:
        prompt = "二加二？"
        raw = tmp_path / "fsb.jsonl"
        body = f"<think>{reason}</think>{answer}" if reason else answer
        raw.write_text(
            json.dumps(dict(messages=[dict(role="user", content=prompt), dict(role="assistant", content=body)])) + "\n"
        )
        paths = [tmp_path / f"fsb-out.{fmt}" for fmt in ("jsonl", "parquet", "lance")]
        for path in paths:
            report = prepare(raw, path, "kimi")
            assert report["accepted"] == report["read_back"] == 1 and report["excluded"] == report["pending"] == 0
    prefix = f"◁think▷{reason}◁/think▷" if reason else ""
    wire = hf().apply_chat_template(
        [dict(role="user", content=prompt), dict(role="assistant", content=prefix + answer)],
        tokenize=False,
        add_generation_prompt=False,
    )
    if visual:
        a, b, c = wire.split("<|media_pad|>")
        wire = a + "<|media_pad|>" * 2 + b + "<|media_pad|>" * 3 + c
    ids = encode(wire)
    target = encode(prefix + answer + "<|im_end|>")
    assert ids[-len(target) :] == target
    labels = [-100] * (len(ids) - len(target)) + target
    weights = (
        [0.0] * (len(ids) - 1 - len(target)) + [0.25] * len(encode(prefix)) + [1.0] * len(encode(answer + "<|im_end|>"))
    )
    for path in paths:
        cfg = dict(
            CHAT, family=THINKING, thinking_scale=0.25, resolution_policy=CHAT["resolution_policy"] if visual else None
        )
        with closing(loader(path, len(ids) - 1, training=True, steps=1, repeat=1.0, **cfg)) as dl:
            info = dl.prepare_step()
            assert info.global_trajectories == 1 and info.global_loss_tokens == len(target)
            batch = next(iter(dl))
            check(batch, ids, labels, len(ids) - 1, weights)
            if visual:
                assert batch.model_kwargs["grid_thw"].tolist() == [[1, 2, 4], [1, 6, 2]]
                colors = torch.tensor([[255, 0, 0]] * 8 + [[0, 0, 255]] * 12, dtype=torch.uint8)
                check_rgb(batch, colors)
            dl.commit(info.step)


def test_thinking_2506_rejects_wrapped(tmp_path):
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow

    row = dict(
        messages=[
            dict(role="user", content="question"),
            dict(
                role="assistant", blocks=[dict(type="thinking", text="◁think▷x◁/think▷"), dict(type="text", text="y")]
            ),
        ]
    )
    cfg = StreamConfig(
        local=str(tmp_path),
        stream_id="kimi",
        family=THINKING,
        tokenizer_name="kimi_vl",
        data_type="messages",
        sft_mask_mode="manual",
    )
    (result,) = process_window([RawRow("source", 0, row)], cfg, hf(), seq_len=128, epoch=0, start_ordinal=0)
    assert result.reason == "invalid_thinking" and result.document is None


@pytest.mark.parametrize("visual", [False, True])
@pytest.mark.parametrize("scale", [0.0, None, 0.25])
def test_2506_denominator(tmp_path, visual, scale):
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow

    blocks = [dict(type="text", text="测试。")]
    if visual:
        png = tmp_path / "red.png"
        Image.new("RGB", (28, 28), "red").save(png)
        blocks.append(dict(type="image", source=dict(type="base64", data=base64.b64encode(png.read_bytes()).decode())))
    row = dict(
        messages=[
            dict(role="user", blocks=blocks),
            dict(role="assistant", blocks=[dict(type="thinking", text="推演一。"), dict(type="text", text="结论二。")]),
        ]
    )
    prefix = "◁think▷推演一。◁/think▷"
    ids = encode(
        hf().apply_chat_template(
            [dict(role="user", content=blocks), dict(role="assistant", content=prefix + "结论二。")],
            tokenize=False,
            add_generation_prompt=False,
        )
    )
    reason = encode(prefix)
    tail = encode("结论二。<|im_end|>")
    assert (len(reason), len(tail)) == (14, 4)
    prompt = len(ids) - len(reason) - len(tail)
    labels = [-100] * prompt + ([-100] * len(reason) if scale == 0 else reason) + tail
    weights = [0.0] * (prompt - 1) + [1.0 if scale is None else scale] * len(reason) + [1.0] * len(tail)
    opts = dict(CHAT, family=THINKING, resolution_policy=CHAT["resolution_policy"] if visual else None)
    if scale is not None:
        opts["thinking_scale"] = scale
    cfg = StreamConfig(local=str(tmp_path), stream_id="kimi", **opts)
    (outcome,) = process_window([RawRow("s", 0, row)], cfg, hf(), seq_len=len(ids) - 1, epoch=0, start_ordinal=0)
    doc = outcome.document.tokens if visual else outcome.document
    assert [x[1] for x in doc] == labels
    path = next(chain(tmp_path, row))
    with closing(loader(path, len(ids) - 1, training=True, steps=1, repeat=1.0, **opts)) as dl:
        info = dl.prepare_step()
        assert info.global_loss_tokens == (4 if scale == 0 else 18)
        check(next(iter(dl)), ids, labels, len(ids) - 1, weights)
        dl.commit(info.step)


def test_2506_pretrain(tmp_path):
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow

    png = tmp_path / "red.png"
    Image.new("RGB", (28, 28), "red").save(png)
    row = RawRow("s", 0, dict(text_segments=["A", "B"], image_positions=[1], images=[png.read_bytes()]))

    def get(family):
        cfg = StreamConfig(
            local=str(tmp_path),
            stream_id="th",
            family=family,
            pack_strategy="full_sample",
            resolution_policy=ResolutionPolicy(min_pixels=1),
            add_bos_eos=True,
        )
        (result,) = process_window([row], cfg, native(), seq_len=64, epoch=0, start_ordinal=0)
        return result.document

    ref, actual = get("kimi_vl"), get(THINKING)
    assert actual.tokens == ref.tokens and actual.images[1] == ref.images[1] == [(1, 2, 2)]
    torch.testing.assert_close(actual.images[0], ref.images[0])


@pytest.mark.parametrize("bad", [[None], [dict(type="text", text=1)], "oops"])
@pytest.mark.parametrize("index", [0, 1])
def test_2506_invalid(tmp_path, bad, index):
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow

    msgs = [dict(role=r, blocks=[dict(type="text", text="x")]) for r in ("user", "assistant")]
    msgs[index]["blocks"] = bad
    cfg = StreamConfig(
        local=str(tmp_path), stream_id="th", family=THINKING, data_type="messages", sft_mask_mode="manual"
    )
    (outcome,) = process_window([RawRow("s", 0, dict(messages=msgs))], cfg, hf(), seq_len=64, epoch=0, start_ordinal=0)
    assert outcome.reason and outcome.document is None


@pytest.mark.parametrize("visual", [False, True])
@pytest.mark.parametrize("family", ["kimi_vl", THINKING])
def test_manual_kimi_weights(tmp_path, visual, family):
    _, media = images(tmp_path)
    row = chat_row(media, ["a.png", "b.png"], "答案 <| x")
    user, assistant = row["messages"]
    if not visual:
        user["blocks"] = [dict(type="text", text="题目 <| x")]
    user["weight"] = 1.0
    user["blocks"][0]["weight"] = 1.0
    assistant["weight"] = 0.5
    assistant["blocks"][0]["weight"] = 0.25
    prefix = ""
    if family == THINKING:
        assistant["blocks"].insert(0, dict(type="thinking", text="思考", weight=0.0))
        prefix = "◁think▷思考◁/think▷"
    wire = hf().apply_chat_template(
        [dict(role="user", content=user["blocks"]), dict(role="assistant", content=prefix + "答案 <| x")],
        tokenize=False,
        add_generation_prompt=False,
    )
    if visual:
        a, b, c = wire.split("<|media_pad|>")
        wire = a + "<|media_pad|>" * 2 + b + "<|media_pad|>" * 3 + c
    ids = encode(wire)
    tail = encode("答案 <| x<|im_end|>")
    assert ids[-len(tail) :] == tail
    labels = [-100] * (len(ids) - len(tail)) + tail
    weights = [0.0] * (len(ids) - 1 - len(tail)) + [0.125] * (len(tail) - 1) + [0.5]
    opts = dict(CHAT, family=family, resolution_policy=CHAT["resolution_policy"] if visual else None)
    if prefix:
        opts["thinking_scale"] = 0.75
    path = next(chain(tmp_path, row))
    with closing(loader(path, len(ids) - 1, training=True, steps=1, repeat=1.0, **opts)) as dl:
        info = dl.prepare_step()
        assert info.global_loss_tokens == len(tail)
        batch = next(iter(dl))
        check(batch, ids, labels, len(ids) - 1, weights)
        if visual:
            assert batch.model_kwargs["grid_thw"].tolist() == [[1, 2, 4], [1, 6, 2]]
        dl.commit(info.step)


@pytest.mark.parametrize("bad", [True, -0.1, 1.1, float("inf"), float("nan"), "0.5"])
def test_bad_kimi_weights(tmp_path, bad):
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow

    cfg = StreamConfig(
        local=str(tmp_path), stream_id="t", family="kimi_vl", data_type="messages", sft_mask_mode="manual"
    )
    msgs = [dict(role="user", content="x"), dict(role="assistant", blocks=[dict(type="text", text="ok", weight=bad)])]
    (outcome,) = process_window([RawRow("s", 0, dict(messages=msgs))], cfg, hf(), seq_len=64, epoch=0, start_ordinal=0)
    assert outcome.reason and outcome.document is None


@pytest.mark.parametrize("parts", [["<|im_", "end|>"], ["◁think", "▷x"], ["[BOS]"]])
def test_kimi_protocol_injection(tmp_path, parts):
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow

    cfg = StreamConfig(
        local=str(tmp_path), stream_id="t", family=THINKING, data_type="messages", sft_mask_mode="manual"
    )
    msgs = [
        dict(role="user", blocks=[dict(type="text", text=x) for x in parts]),
        dict(role="assistant", blocks=[dict(type="text", text="ok")]),
    ]
    (outcome,) = process_window([RawRow("s", 0, dict(messages=msgs))], cfg, hf(), seq_len=64, epoch=0, start_ordinal=0)
    assert outcome.reason and outcome.document is None


@pytest.mark.parametrize(
    ("unit", "scale_b", "order"),
    [(None, 0.0, "ababab"), (None, 1.0, "ababab"), ("input_tokens", 0.0, "ababab"), ("loss_tokens", 0.0, "abbbbb")],
)
def test_kimi_mixed_thinking_supervision(tmp_path, unit, scale_b, order):
    from tests.test_grain_plan import _mix_options

    # A positive fractional scale still counts every thinking label once.
    # Unmasking thinking adds 14 labels without changing either input or the fresh draw.
    targets = dict(a=18, b=18 if scale_b else 4)
    streams = []
    expected = {}
    reason = "◁think▷推演一。◁/think▷"
    tail = encode("结论二。<|im_end|>")
    assert (len(encode(reason)), len(tail)) == (14, 4)
    for sid, scale in (("a", 0.25), ("b", scale_b)):
        path = tmp_path / f"{sid}.jsonl"
        with path.open("w") as out:
            for i in range(6):
                prompt = f"测试 {i}。"
                user = dict(role="user", blocks=[dict(type="text", text=prompt)])
                reply = [dict(type="thinking", text="推演一。"), dict(type="text", text="结论二。")]
                messages = [user, dict(role="assistant", blocks=reply)]
                out.write(json.dumps(dict(id=f"{sid}-{i}", messages=messages)) + "\n")
                wire = hf().apply_chat_template(
                    [dict(role="user", content=prompt), dict(role="assistant", content=reason + "结论二。")],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                assert prompt in wire
                ids = encode(wire)
                assert ids[-18:] == encode(reason) + tail
                labels = [-100] * (len(ids) - 18) + (encode(reason) if scale else [-100] * 14) + tail
                weights = [0.0] * (len(ids) - 19) + [scale] * 14 + [1.0] * 4
                expected[sid, i] = (ids, labels, weights)
        streams.append(
            StreamConfig(
                local=str(path),
                stream_id=sid,
                family=THINKING,
                data_type="messages",
                sft_mask_mode="manual",
                thinking_scale=scale,
                pack_strategy="no_pack",
                proportion=0.5,
            )
        )
    (size,) = {len(ids) - 1 for ids, _, _ in expected.values()}
    cfg = GrainLoader.Config(
        streams=streams,
        processors=[hf, hf],
        asset_files=[FILES, FILES],
        label_vocab_size=LOSS_VOCAB,
        global_batch_size=len(order),
        steps=1,
        shuffle=False,
        weighted=True,
        pad_id=hf().pad_token_id,
        **_mix_options(unit),
    )
    with closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=native(),
            vision_processor=None,
            max_context_length=size,
            num_tokens_per_microbatch=size,
        )
    ) as dl:
        assert dl.mix_unit == dl.planner.mix_unit == (unit or "input_tokens")
        info = dl.prepare_step()
        it = iter(dl)
        counts = dict(a=0, b=0)
        for sid, ref in zip(order, dl.planner.refs, strict=True):
            (span,) = ref.spans
            assert (ref.row.stream_id, span.occurrence.index) == (sid, counts[sid])
            ids, labels, weights = expected[sid, counts[sid]]
            check(next(it), ids, labels, size, weights)
            counts[sid] += 1
        assert info.global_input_tokens == len(order) * size
        assert info.global_loss_tokens == sum(counts[sid] * targets[sid] for sid in counts)
        for sid, n in counts.items():
            assert info.per_stream[sid] == (n * size, n * targets[sid], n)
        dl.commit(info.step)
