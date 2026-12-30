import json
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from titaninfra.config import StreamConfig
from titaninfra.data.elastic_plan import Crossing, FiniteTail, place_rows
from titaninfra.data.grain_sources import IndexedSource


class Text:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(ord, text))


def stream(tmp_path, texts, name="a", ids=None, **opts):
    from titaninfra.data.grain_packing import Stream

    path = tmp_path / f"{name}.parquet"
    pq.write_table(pa.table({"text": texts, "id": ids or list(range(len(texts)))}), path, row_group_size=2)
    cfg = StreamConfig(local=str(path), stream_id=name, tokenizer_name="test", add_bos_eos=False, **opts)
    return Stream(cfg, IndexedSource.from_stream(cfg), Text(), "assets")


def plan(streams, s, t, **kw):
    from titaninfra.data.grain_plan import Planner

    kw.setdefault("shuffle", False)
    return Planner(streams, seq_len=s, target=t, **kw)


def _mix_options(unit):
    """Only historical metadata can select the retired supervision policy."""
    if unit is None:
        return {}
    return {"saved_mix_unit": unit} if unit == "loss_tokens" else {"mix_unit": unit}


def test_tail_and_prefix(tmp_path):
    a = stream(tmp_path, ["abcd", "abcd", "abc", "abcd"], choose=4, pack_strategy="no_pack")
    with pytest.raises(FiniteTail, match="reachable=3"):
        plan([a], 5, 8)
    p = plan([a], 5, 8, mode="drop_last")
    assert p.main_steps == 1 and p.selected["a"].input_tokens == 11
    first = p.plan()
    assert [r.input_tokens for r in first.rows] == [3, 3, 2]
    p.ack(first)
    assert p.plan() is None
    assert p.tail.totals.input_tokens == 3 and p.trained["a"].input_tokens == 8
    q = plan([a], 5, 8, mode="drop_last", snapshot=p.snapshot())
    assert q.plan() is None and q.tail == p.tail


def test_internal_crossing(tmp_path):
    a = stream(tmp_path, ["x" * 3001] * 5 + ["x" * 1385], choose=6, pack_strategy="full_sample")
    with pytest.raises(Crossing, match="reachable=6000,9000.*full_sample.*ordinal.*remaining"):
        plan([a], 4096, 8192, mode="drop_last")


def test_suffix_and_sentence(tmp_path):
    a = stream(tmp_path, ["ab.cd", "efg"], choose=2, pack_strategy="sentence_boundary", sentence_end_tokens=["."])
    p = plan([a], 4, 6, window=1)
    step = p.plan()
    assert [r.input_tokens for r in step.rows] == [2, 4]
    ref = p.refs[1]
    assert [(s.start, s.stop) for s in ref.spans] == [(3, 5), (0, 3)]
    raw = a.packed(ref, 4)
    assert raw.positions == [0, 1, 0, 1, 2]
    batch, labels = a.materialize(ref, 4, pad_id=0)
    assert labels.tolist() == list(map(ord, "defg"))
    assert batch["input"].tolist() == list(map(ord, "cdef"))
    with pytest.raises(ValueError, match="drift"):
        a.packed(ref._replace(row=replace(ref.row, loss_tokens=1)), 4)


def test_selection(tmp_path):
    a = stream(tmp_path, ["abc", "", "def"], repeat=1.5, pack_strategy="no_pack")
    p = plan([a], 3, 2, calibration=1)
    assert p.main_steps == 2 and p.exclusions["a"][0].reason == "empty"
    seen = []
    while step := p.plan():
        seen.append(p.refs[0].spans[0].occurrence)
        p.ack(step)
    assert [x.index for x in seen] == [0, 2, 0] and len(set(seen)) == 3
    assert p.calibrated["a"].input_tokens == 2
    with pytest.raises(ValueError, match="override"):
        plan([a], 3, 2, steps=1)


@pytest.mark.parametrize(
    "texts,ids,error",
    [
        (["abc", ""], [1, 2], "shortfall"),
        (["abc", "abc"], [1, 1], "duplicate"),
        (["abc", "x"], [1, 2], "short"),
        (["abc", "abcde"], [1, 2], "oversized"),
    ],
)
def test_invalid(tmp_path, texts, ids, error):
    with pytest.raises(ValueError, match=error):
        plan([stream(tmp_path, texts, ids=ids, choose=2, pack_strategy="no_pack")], 3, 2)


@pytest.mark.parametrize("mix_unit", ["row", "input_tokens", "loss_tokens"])
def test_retry_and_restore(tmp_path, mix_unit):
    a = stream(tmp_path, ["abcdefghi"] * 50, proportion=0.4)
    b = stream(tmp_path, ["abcde"] * 50, "b", proportion=0.6)
    calls = []

    def read(st, req, s):
        calls.append(req)
        if len(calls) == 2:
            raise OSError
        return st.probe(req, s)

    kw = dict(steps=8, mode="infinite", shuffle=True, seed=7)
    p = plan([a, b], 4, 12, window=1, reader=read, **_mix_options(mix_unit), **kw)
    before = p.snapshot()
    assert not calls
    with pytest.raises(OSError):
        p.plan()
    assert before == p.snapshot()
    step = p.plan()
    assert step is p.plan() and len(calls) < 10
    p.ack(step)
    saved = json.loads(json.dumps(p.snapshot()))
    q = plan([a, b], 4, 12, window=7, snapshot=saved, **kw)
    seen = set()
    while step := p.plan():
        other = q.plan()
        assert step == other and p.refs == q.refs
        seen.update(r.stream_id for r in step.rows)
        for dp in (1, 4):
            place_rows(step, dp=dp)
        p.ack(step)
        q.ack(other)
    assert seen == {"a", "b"} and q.plan() is None
    with pytest.raises(ValueError, match="drift"):
        plan([b, a], 4, 12, snapshot=saved, **kw)


def test_epochs(tmp_path):
    a = stream(tmp_path, ["abc"] * 3, pack_strategy="no_pack")
    p = plan([a], 4, 4, steps=2, mode="infinite")
    p.ack(p.plan())
    p.plan()
    assert [r.spans[0].occurrence.epoch for r in p.refs] == [0, 1]
    empty = stream(tmp_path, [""], "empty")
    p = plan([empty], 4, 4, steps=1, mode="infinite")
    with pytest.raises(ValueError, match=r"no admissible rows for empty epoch=0 exclusions=.*empty"):
        p.plan()


def test_native_weighted(tmp_path):
    from transformers import PreTrainedTokenizerFast

    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_packing import Stream

    tok = PreTrainedTokenizerFast.from_pretrained("tests/fixtures/tokenizers/qwen3", local_files_only=True)
    msg = [
        dict(role="user", blocks=[dict(type="text", text="q")]),
        dict(role="assistant", weight=0.4, blocks=[dict(type="text", text="answer")]),
    ]
    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({"messages": [json.dumps(msg)] * 2}), path)
    c = StreamConfig(local=str(path), data_type="messages", tokenizer_name="qwen3", sft_mask_mode="manual", choose=2)
    a = Stream(c, IndexedSource.from_stream(c), tok, "qwen")
    doc = process_window(a.source.take([0]), c, tok, seq_len=512, epoch=0, start_ordinal=0)[0].document
    n = len(doc) * 2 - 1
    p = plan([a], 512, n)
    assert p.plan().global_trajectories == 2
    batch, labels = a.materialize(p.refs[0], 512, pad_id=9)
    assert labels[:n].tolist() == [x[1] for x in (doc * 2)[1:]]
    assert torch.equal(batch["loss_weights"][:n], torch.tensor([x[2] for x in (doc * 2)[1:]]))
    assert batch["padding_mask"].sum() == 512 - n and batch["positions"][len(doc)] == 0


def test_no_pack_boundary(tmp_path, caplog):
    from transformers import PreTrainedTokenizerFast

    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_packing import Stream

    tok = PreTrainedTokenizerFast.from_pretrained("tests/fixtures/tokenizers/qwen3", local_files_only=True)
    turn = [dict(role=role, blocks=[dict(type="text", text="hello world")]) for role in ("user", "assistant")]
    path = tmp_path / "chat.parquet"
    pq.write_table(pa.table({"messages": [json.dumps(turn * 2)]}), path)
    c = StreamConfig(
        local=str(path),
        data_type="messages",
        tokenizer_name="qwen3",
        pack_strategy="no_pack",
    )
    a = Stream(c, IndexedSource.from_stream(c), tok, "qwen")
    doc = process_window(a.source.take([0]), c, tok, seq_len=512, epoch=0, start_ordinal=0)[0].document
    assert plan([a], len(doc) - 1, len(doc) - 1, steps=1).plan().global_trajectories == 1
    boundary = next(i for i in range(1, len(doc)) if doc[i - 1][1] != -100 and doc[i][1] == -100)
    for s in (len(doc) - 2, boundary, boundary - 2):
        caplog.clear()
        with pytest.raises(ValueError, match="no admissible rows.*overlength"):
            plan([a], s, s - 1, steps=1).plan()
        assert any(r.levelname == "WARNING" and "overlength" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    "fault", [dict(length=5, labels=5), dict(cuts=(2,)), dict(reason="empty", length=0, labels=0, first=0)]
)
def test_bad_probe(tmp_path, fault):
    a = stream(tmp_path, ["abcdef", "abcde"], choose=1)

    def reader(st, req, s):
        first, *rest = st.probe(req, s)
        return [first._replace(**fault), *rest]

    with pytest.raises(ValueError, match="probe"):
        plan([a], 5, 4, reader=reader)


@pytest.mark.parametrize("key,value", [("draw", 0), ("epoch", 5), ("positions", {"a": [0, 0]}), ("weights", {"a": 0})])
def test_resealed(tmp_path, key, value):
    from titaninfra.data.grain_plan import digest

    a = stream(tmp_path, ["abc"] * 6)
    p = plan([a], 2, 2, steps=4)
    p.ack(p.plan())
    p.ack(p.plan())
    saved = json.loads(json.dumps(p.snapshot()))
    saved["state"][key] = value
    saved.pop("checksum")
    saved["checksum"] = digest(saved)
    with pytest.raises(ValueError):
        plan([a], 2, 2, steps=4, snapshot=saved)


@pytest.mark.parametrize("bad", [True, 0.5, -1])
def test_dimensions(tmp_path, bad):
    a = stream(tmp_path, ["abc"])
    with pytest.raises(ValueError):
        plan([a], 2, 2, steps=1, calibration=bad)


@pytest.mark.parametrize("tail", [[], ["xy"]])
def test_shortfall_replay(tmp_path, tail):
    a = stream(tmp_path, ["abc", *tail], pack_strategy="no_pack")
    p = plan([a], 3, 2, mode="drop_last", steps=2)
    p.ack(p.plan())
    for q in (p, p, plan([a], 3, 2, mode="drop_last", steps=2, snapshot=p.snapshot())):
        with pytest.raises(ValueError, match="target=2.*reachable=.*no_pack.*remaining"):
            q.plan()


def test_alias(tmp_path):
    a = stream(tmp_path, ["abc"], repeat=2)
    b = replace(a, config=a.config.model_copy(update={"stream_id": "b"}))
    with pytest.raises(ValueError, match="duplicate"):
        plan([a, b], 2, 2)


def test_bounded(tmp_path):
    from titaninfra.data.elastic_plan import ShortWindow

    a = stream(tmp_path, ["abc"] + [""] * 2048 + ["def"], pack_strategy="full_sample")
    reads = []

    def read(st, req, s):
        reads.extend(x.index for x in req)
        return st.probe(req, s)

    p = plan([a], 3, 2, window=13, steps=2, reader=read)
    before = p.snapshot()
    with pytest.raises(ShortWindow):
        p.plan()
    while True:
        assert p.snapshot() == before
        try:
            step = p.plan()
            break
        except ShortWindow:
            continue
    p.ack(step)
    p.ack(p.plan())
    assert reads == list(range(2050))
    assert p.audit["a"]["empty"] == 2048


@pytest.mark.parametrize("field", ["labels", "positions", "input_ids"])
def test_realized(tmp_path, monkeypatch, field):
    from titaninfra.data.packer import StreamingPacker

    a = stream(tmp_path, ["abcde"], choose=1)
    p = plan([a], 4, 4)
    p.plan()
    original = StreamingPacker.flush_all

    def bad(self):
        for row in original(self):
            getattr(row, field).reverse()
            yield row

    monkeypatch.setattr(StreamingPacker, "flush_all", bad)
    with pytest.raises(ValueError, match="drift"):
        a.materialize(p.refs[0], 4, pad_id=0)


def test_images(tmp_path, monkeypatch):
    import io

    import lance
    from PIL import Image
    from tokenizers import Tokenizer, models, pre_tokenizers

    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_packing import Stream
    from titaninfra.data.packer import StreamingPacker

    class Vision:
        def __init__(self):
            self.t = Tokenizer(
                models.WordLevel(
                    {"q": 1, "a": 2, "<|vision_start|>": 3, "<|image_pad|>": 4, "<|vision_end|>": 5}, unk_token="q"
                )
            )
            self.t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()

        def get_vocab(self):
            return self.t.get_vocab()

        def encode(self, text, **kw):
            return self.t.encode(text).ids

    images = []
    for color in ["red", "blue"]:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color).save(buf, "JPEG")
        images.append(buf.getvalue())
    path = tmp_path / "images.lance"
    lance.write_dataset(
        pa.Table.from_pylist([dict(images=images, image_positions=[1, 1], text_segments=["q", "a"])]), path
    )
    c = StreamConfig(
        local=str(path),
        tokenizer_name="qwen3_5",
        pack_strategy="full_sample",
        resolution_policy={"min_pixels": 1024},
        add_bos_eos=False,
        choose=1,
    )
    a = Stream(c, IndexedSource.from_stream(c), Vision(), "vision")
    doc = process_window(a.source.take([0]), c, a.tokenizer, seq_len=512, epoch=0, start_ordinal=0)[0].document
    p = plan([a], 512, len(doc.tokens) - 1)
    p.plan()
    batch, labels = a.materialize(p.refs[0], 512, pad_id=0)
    assert (
        batch["grid_thw"] == doc.images[1]
        and len(doc.images[1]) == 2
        and torch.equal(batch["pixel_values"], doc.images[0])
    )
    assert labels[: len(doc.tokens) - 1].tolist() == [t[1] for t in doc.tokens[1:]]
    original = StreamingPacker.flush_all

    def corrupt(self):
        for r in original(self):
            r.pixel_values = r.pixel_values.roll(len(r.pixel_values) // 2, 0)
            yield r

    monkeypatch.setattr(StreamingPacker, "flush_all", corrupt)
    with pytest.raises(ValueError, match="drift"):
        a.packed(p.refs[0], 512)


def test_repeat_identity(tmp_path):
    a = stream(tmp_path, ["abc"], repeat=2)

    def reader(st, req, s):
        (d,) = st.probe(req, s)
        return (d._replace(business_id=4) if req[0].epoch else d,)

    with pytest.raises(ValueError, match="drift"):
        plan([a], 2, 2, reader=reader)


def test_reconciliation(tmp_path):
    a = stream(tmp_path, ["abc"], choose=1)
    p = plan([a], 2, 2)
    p.ack(p.plan())
    p.trained["a"] = p.trained["a"]._replace(loss_tokens=0)
    with pytest.raises(ValueError, match="reconciliation"):
        p.plan()


def test_partial_after_rejections(tmp_path):
    from titaninfra.data.elastic_plan import ShortWindow

    a = stream(
        tmp_path, ["ab.", ""] + [""] * 38 + ["cdefg"], pack_strategy="sentence_boundary", sentence_end_tokens=["."]
    )
    seen = []

    def read(st, req, s):
        seen.extend(x.index for x in req)
        return st.probe(req, s)

    p = plan([a], 4, 2, steps=1, window=2, lookahead=5, reader=read)
    for _ in range(8):
        with pytest.raises(ShortWindow):
            p.plan()
    p.ack(p.plan())
    assert seen == list(range(41))
    assert p.audit["a"] == {}


def test_mixed_weights_and_local_zero(tmp_path, monkeypatch):
    from titaninfra.data import grain_documents

    original = grain_documents._document
    docs = [[(1, -100), (2, -100), (3, -100)], [(4, -100, 0.0), (5, 5, 0.25), (6, 6, 1.0)], [(7, 7), (8, -100), (9, 9)]]

    def native(data, *args):
        original(data, *args)
        return docs[data["id"]]

    monkeypatch.setattr(grain_documents, "_document", native)
    a = stream(tmp_path, ["abc"] * 3, choose=3, pack_strategy="full_sample")
    p = plan([a], 3, 6)
    assert p.plan().global_loss_tokens == 3
    batch, labels = a.materialize(p.refs[0], 3, pad_id=0)
    assert labels.tolist() == [-100] * 3 and batch["padding_mask"].tolist() == [False, False, True]
    q = plan([a], 9, 8)
    q.plan()
    batch, labels = a.materialize(q.refs[0], 9, pad_id=0)
    assert batch["loss_weights"].tolist() == [0, 0, 0, 0.25, 1, 1, 0, 1, 0]
    assert labels.tolist() == [-100, -100, -100, 5, 6, 7, -100, 9, -100]


def test_future_oversized(tmp_path, caplog):
    from transformers import PreTrainedTokenizerFast

    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_packing import Stream

    tok = PreTrainedTokenizerFast.from_pretrained("tests/fixtures/tokenizers/qwen3", local_files_only=True)
    turn = [dict(role=role, blocks=[dict(type="text", text="hello world")]) for role in ("user", "assistant")]
    path = tmp_path / "future.parquet"
    pq.write_table(pa.table({"messages": [json.dumps(turn), json.dumps(turn * 3), json.dumps(turn)]}), path)
    c = StreamConfig(
        local=str(path), stream_id="chat", data_type="messages", tokenizer_name="qwen3", pack_strategy="no_pack"
    )
    a = Stream(c, IndexedSource.from_stream(c), tok, "qwen")
    n = len(process_window(a.source.take([0]), c, tok, seq_len=512, epoch=0, start_ordinal=0)[0].document)
    first = plan([a], n, n - 1, steps=1, window=1).plan()
    for w in (1, 2):
        p = plan([a], n, n - 1, steps=1, window=w)
        assert p.plan() == first
        p.ack(p.plan())
        assert p.plan() is None
        q = plan([a], n, n - 1, steps=2, window=w)
        assert q.plan() == first
        q.ack(q.plan())
        restored = plan([a], n, n - 1, steps=2, window=3 - w, snapshot=q.snapshot())
        for r in (q, restored):
            step = r.plan()
            assert r.refs[0].spans[0].occurrence.index == 2
            assert step.global_trajectories == 1 and step.rows[0].input_tokens == n - 1
            assert r.audit["chat"] == {}
            r.ack(step)
            assert r.audit["chat"] == {"overlength": 1}
            assert r.plan() is None
        assert q.snapshot() == restored.snapshot()
    assert any("overlength" in r.message and "index=1" in r.message for r in caplog.records)

    active = replace(a, config=c.model_copy(update={"proportion": 1.0}))
    mixed = plan([active], n, 2 * (n - 1), steps=1, saved_mix_unit="loss_tokens", lookahead=1)
    step = mixed.advance()
    assert [ref.spans[0].occurrence.index for ref in mixed.refs] == [0, 2]
    counted = sum(int(active.materialize(ref, n, pad_id=0)[1].ne(-100).sum()) for ref in mixed.refs)
    mixed.ack(step)
    assert mixed.state["consumed"] == {"chat": counted} and mixed.audit["chat"] == {"overlength": 1}

    caplog.clear()
    finite = plan([replace(a, config=c.model_copy(update={"choose": 2}))], n, n - 1)
    assert [d.occurrence.index for d in finite.selection["chat"]] == [0, 2]
    assert [d.reason for d in finite.exclusions["chat"]] == ["overlength"]
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING" and "overlength" in r.message]
    assert len(warnings) == 1 and "chat" in warnings[0] and f"seq_len={n}" in warnings[0]
    assert "hello world" not in warnings[0]
    with pytest.raises(ValueError, match="selection shortfall.*admitted=2 quota=3"):
        plan([replace(a, config=c.model_copy(update={"choose": 3}))], n, n - 1)


def test_terminal_repeat(tmp_path):
    a = stream(tmp_path, ["abcd", "abcd", "abc", "abcd"], choose=4, pack_strategy="no_pack")
    p = plan([a], 5, 8, mode="drop_last")
    p.ack(p.plan())
    snap = p.snapshot()
    for q in (p, plan([a], 5, 8, mode="drop_last", snapshot=snap)):
        assert q.plan() is None
        audit = q.tail
        refs = q.refs
        assert audit.totals.input_tokens == 3 and len(refs) == 1
        for _ in range(3):
            assert q.plan() is None and q.tail == audit and q.refs == refs and q.snapshot() == snap


def test_stalled_restore(tmp_path):
    from titaninfra.data.elastic_plan import ShortWindow

    a = stream(tmp_path, ["abc", "def"])
    p = plan([a], 2, 2, steps=2)
    p.ack(p.plan())
    calls = []

    def stall(*args):
        calls.append(1)
        assert len(calls) == 1
        raise ShortWindow("upstream stalled")

    with pytest.raises(ShortWindow, match="upstream stalled"):
        plan([a], 2, 2, steps=2, reader=stall, snapshot=p.snapshot())
    assert len(calls) == 1


def test_bounded_restore(tmp_path):
    from titaninfra.data.elastic_plan import ShortWindow

    a = stream(tmp_path, [""] * 128 + ["abc", "def"])
    p = plan([a], 2, 2, steps=2)
    p.ack(p.plan())
    calls = []

    def read(st, req, s):
        calls.extend(req)
        return st.probe(req, s)

    q = plan([a], 2, 2, steps=2, reader=read, lookahead=1, snapshot=p.snapshot())
    assert len(calls) == 1
    for _ in range(130):
        before = len(calls)
        try:
            step = q.plan()
        except ShortWindow:
            assert len(calls) == before + 1
            continue
        assert step == p.plan() and q.snapshot() == p.snapshot()
        break
    else:
        pytest.fail("restore did not progress")


@pytest.mark.parametrize("when", ["original", "bound", "pending", "ack", "materialize", "next"])
def test_config_drift(tmp_path, when):
    a = stream(tmp_path, ["abc", "def"])
    original = a.config
    p = plan([a], 2, 2, steps=2)
    if when not in ("original", "bound"):
        step = p.plan()
        ref = p.refs[0]
    if when == "next":
        p.ack(step)
    cfg = original if when == "original" else p.streams["a"].config
    cfg.add_bos_eos = True
    with pytest.raises(ValueError, match="stream config drift"):
        if when == "ack":
            p.ack(step)
        elif when == "materialize":
            a.materialize(ref, 2, pad_id=0)
        else:
            p.plan()
    assert p.kernel.cursor.step == int(when == "next")


@pytest.mark.parametrize("quota", [dict(choose=5), dict(repeat=1.0)])
def test_quota_override(tmp_path, quota):
    a = stream(tmp_path, ["abcd", "", "abcd", "abc", "abcd", "abc"], pack_strategy="no_pack", **quota)
    for unit in ("input_tokens", "loss_tokens"):
        with pytest.raises(ValueError, match="mix_unit"):
            plan([a], 5, 8, mode="drop_last", mix_unit=unit)
    with pytest.raises(ValueError, match="override"):
        plan([a], 5, 8, mode="drop_last", steps=2)
    p = plan([a], 5, 8, mode="drop_last")
    q = plan([a], 5, 8, mode="drop_last", steps=1)
    assert p.key == q.key and p.plan() == q.plan()
    p.ack(p.plan())
    q = plan([a], 5, 8, mode="drop_last", steps=1, snapshot=p.snapshot())
    assert q.terminal_audit == p.terminal_audit and q.exclusions["a"][0].reason == "empty"
    assert q.terminal_audit["rows"] == [
        dict(
            row_id=r.row_id,
            stream_id="a",
            content_digest=r.content_digest,
            input_tokens=r.input_tokens,
            loss_tokens=r.loss_tokens,
            trajectories=0,
        )
        for r in p.tail.rows
    ]


@pytest.mark.parametrize("mix_unit", ["row", "input_tokens", "loss_tokens"])
def test_positive_stream_all_rejected(tmp_path, mix_unit):
    a = stream(tmp_path, ["abc"] * 8, proportion=0.5, pack_strategy="no_pack")
    b = stream(tmp_path, [""] * 3, name="bad", proportion=0.5, pack_strategy="no_pack")
    p = plan([a, b], 2, 16, steps=1, window=1, lookahead=2, **_mix_options(mix_unit))
    with pytest.raises(ValueError, match="bad.*empty.*3"):
        p.advance()


def test_restore_disabled_positive_stream(tmp_path):
    a = stream(tmp_path, ["abc"] * 32, proportion=0.5, pack_strategy="no_pack")
    b = stream(tmp_path, ["", "", ""], name="bad", proportion=0.5, pack_strategy="no_pack")
    p = plan([a, b], 2, 16, steps=3, mix_unit="row")
    with pytest.raises(ValueError, match="bad.*empty.*3"):
        p.advance()
    # Legacy planners committed the rejected draw and filled the step from a.
    p.work["weights"]["bad"] = 0
    p.state = p.work
    # Replan the first step from its origin with the rejected draw already counted.
    p.state["positions"]["a"] = [0, 0]
    p.state["draw"] = 1
    for _ in range(2):
        p.ack(p.advance())
    snapshot = json.loads(json.dumps(p.snapshot()))
    assert snapshot["anchor"]["previous"]["state"]["audit"]["bad"] == {"empty": 3}
    with pytest.raises(ValueError, match="bad.*epoch=0.*empty.*3"):
        plan([a, b], 2, 16, steps=3, snapshot=snapshot)


@pytest.mark.parametrize("weight", [0.0, 0.5])
@pytest.mark.parametrize("unit", ["row", None])
def test_restore_valid_disabled_stream(tmp_path, weight, unit):
    a = stream(tmp_path, ["abc"] * 32, proportion=1 - weight, pack_strategy="no_pack")
    b = stream(tmp_path, ["", "abc", ""], name="b", proportion=weight, pack_strategy="no_pack")
    p = plan([a, b], 2, 16, steps=3, mix_unit=unit)
    for _ in range(2):
        p.ack(p.advance())
    assert p.state["weights"]["b"] == 0
    assert p.audit["b"] == ({"empty": 2} if weight else {})
    restored = plan([a, b], 2, 16, steps=3, snapshot=p.snapshot())
    assert restored.mix_unit == p.mix_unit == (unit or "input_tokens")
    assert restored.advance() == p.advance()


def test_proportional_rollover_charges_shifted_tokens_and_keeps_pass_boundaries(tmp_path):
    streams = [
        stream(tmp_path, ["", "abc", ""], "z", proportion=0.5, pack_strategy="full_sample"),
        stream(tmp_path, ["abcde"] * 10, "a", proportion=0.5, pack_strategy="full_sample"),
    ]
    kwargs = dict(mode="infinite", steps=4, lookahead=1)
    p = plan(streams, 6, 8, **kwargs)
    assert p.snapshot()["rollover"] == "stream-v1"
    for step in range(4):
        before = p.snapshot()
        update = p.advance()
        assert p.snapshot() == before
        assert [(r.stream_id, r.input_tokens) for r in update.rows] == [("z", 2), ("a", 4), ("z", 2)]
        assert all(len(ref.spans) == 1 for ref in p.refs)
        assert [ref.spans[0].occurrence.epoch for ref in p.refs] == [2 * step, 0, 2 * step + 1]
        p.ack(update)
        assert p.state["consumed"] == {"z": 4 * (step + 1), "a": 4 * (step + 1)}
        assert p.state["weights"] == p.weights and not p.exhaustions
        assert p.audit["z"] == {"empty": 4 * (step + 1) - 1}
        saved = json.loads(json.dumps(p.snapshot(), sort_keys=True))
        replay = plan(streams, 6, 8, snapshot=saved, window=1, **kwargs)
        replay.advance(restoring=True)
        assert replay.advance() == p.advance() and replay.refs == p.refs


def test_proportional_rollover_rejects_empty_stream_transactionally(tmp_path):
    streams = [
        stream(tmp_path, [""] * 3, "bad", proportion=0.5, pack_strategy="no_pack"),
        stream(tmp_path, ["abcdef"] * 8, "good", proportion=0.5, pack_strategy="no_pack"),
    ]
    p = plan(streams, 5, 5, mode="infinite", steps=1, window=1, lookahead=1)
    initial = p.snapshot()
    with pytest.raises(ValueError, match="bad.*epoch=0.*empty.*3"):
        p.advance()
    assert p.snapshot() == initial


def test_infinite_legacy_global_epochs_stay_pinned(tmp_path):
    from titaninfra.data.grain_packing import digest

    streams = [
        stream(tmp_path, ["abc"] * n, sid, proportion=0.5, pack_strategy="hard_truncate")
        for sid, n in [("z", 1), ("a", 2)]
    ]
    kw = dict(mode="infinite", steps=3)
    p = plan(streams, 2, 6, saved_rollover="legacy", **kw)
    for epoch in range(3):
        step = p.advance()
        assert [r.stream_id for r in step.rows] == ["z", "a", "a"]
        assert [ref.spans[0].occurrence.epoch for ref in p.refs] == [epoch] * 3
        p.ack(step)
        saved = json.loads(json.dumps(p.snapshot()))
        assert "rollover" not in saved
        p = plan(streams, 2, 6, snapshot=saved, **kw)

    fresh = plan(streams, 2, 6, **kw)
    assert fresh.key != p.key
    fresh.ack(fresh.advance())
    saved = fresh.snapshot()
    with pytest.raises(ValueError, match="rollover"):
        plan(streams, 2, 6, snapshot=saved, saved_rollover="legacy", **kw)
    saved.pop("rollover")
    saved.pop("checksum")
    with pytest.raises(ValueError, match="snapshot drift"):
        plan(streams, 2, 6, snapshot=dict(saved, checksum=digest(saved)), **kw)


def test_infinite_single_text_crosses_passes_and_restarts(tmp_path):
    from titaninfra.data.elastic_plan import Crossing

    a = stream(tmp_path, ["abc", ""], pack_strategy="hard_truncate")
    with pytest.raises(Crossing):
        plan([a], 7, 7, steps=2, mode="infinite", saved_rollover="legacy").plan()
    p = plan([a], 7, 7, steps=4, mode="infinite", lookahead=1)
    initial = p.snapshot()
    first = p.advance()
    assert p.snapshot() == initial
    (ref,) = p.refs
    assert [s.occurrence.epoch for s in ref.spans] == [0, 1, 2]
    x, y = a.materialize(ref, 7, pad_id=0)
    assert x["input"].tolist() == list(map(ord, "abcabca"))
    assert y.tolist() == list(map(ord, "bcabcab"))
    p.ack(first)
    assert sum(p.audit["a"].values()) == 2
    for _ in range(3):
        q = plan([a], 7, 7, steps=4, mode="infinite", window=1, snapshot=json.loads(json.dumps(p.snapshot())))
        u = p.advance()
        assert q.advance() == u and q.refs == p.refs
        p.ack(u)
        assert len(p.cache) <= 1
    assert p.plan() is None and p.trained["a"] == (28, 28, 0)
    assert sum(p.audit["a"].values()) == 10


@pytest.mark.parametrize("shares", [(0.6, 0.4), (None, None)])
def test_infinite_text_rollover_fills_only_the_chosen_stream(tmp_path, shares):
    a = stream(tmp_path, ["a", "b"], proportion=shares[0], pack_strategy="hard_truncate")
    b = stream(tmp_path, ["xyz" * 30], "b", proportion=shares[1], pack_strategy="hard_truncate")
    kwargs = dict(mode="infinite", steps=6, shuffle=True, seed=42)
    p = plan([a, b], 5, 20, **kwargs)
    for _ in range(6):
        saved = json.loads(json.dumps(p.snapshot()))
        assert saved["rollover"] == "stream-v1"
        assert p.mix_unit == ("row" if shares[0] is None else "input_tokens")
        q = plan([a, b], 5, 20, snapshot=saved, window=1, **kwargs)
        u = p.advance()
        assert q.advance() == u and q.refs == p.refs
        assert all(r.input_tokens == 5 for r in u.rows)
        for ref in p.refs:
            assert all(s.occurrence.stream_id == ref.row.stream_id for s in ref.spans)
        p.ack(u)
        assert p.state["weights"] == p.weights
        assert len(p.cache) <= 2
    assert all(p.trained[k].input_tokens for k in ("a", "b"))
    assert p.state["positions"]["a"][0] > len(a.source)


def test_infinite_text_empty_and_zero_weight(tmp_path):
    a = stream(tmp_path, [""], proportion=1.0, pack_strategy="hard_truncate")
    p = plan([a], 4, 4, steps=2, mode="infinite")
    with pytest.raises(ValueError, match="no admissible"):
        p.advance()
    assert p.kernel.cursor.step == 0
    b = stream(tmp_path, ["valid"], "b", proportion=1.0, pack_strategy="hard_truncate")
    zero = replace(a, config=a.config.model_copy(update={"proportion": 0.0}))
    assert plan([zero, b], 4, 4, steps=2, mode="infinite").plan().rows[0].stream_id == "b"


def test_infinite_text_requires_whole_rows_and_rejects_removed_policy(tmp_path):
    source = stream(tmp_path, ["valid"], pack_strategy="hard_truncate")
    with pytest.raises(ValueError, match="whole"):
        plan([source], 4, 5, steps=2, mode="infinite")
    with pytest.raises(ValueError, match="steps"):
        plan([source], 4, 4, mode="infinite")
    with pytest.raises(ValueError, match="cycle"):
        plan([source], 4, 4, steps=2, mode="cycle")
    saved = plan([source], 4, 4, steps=2, mode="infinite").snapshot()
    with pytest.raises(ValueError, match="cycle"):
        plan([source], 4, 4, steps=2, mode="infinite", snapshot=dict(saved, mode="cycle"))


def test_rollover_rejects_resealed_partial_offset_before_replay(tmp_path):
    from titaninfra.data.grain_packing import digest

    sources = [
        stream(tmp_path, ["abcde"], sid, proportion=0.5, pack_strategy="hard_truncate")
        for sid in ("z", "a")
    ]
    p = plan(sources, 2, 2, mode="infinite", steps=3)
    for _ in range(2):
        p.ack(p.advance())
    saved = p.snapshot()
    anchor = saved["anchor"]
    assert saved["state"]["positions"]["z"] == [0, 3]
    for point in (saved, anchor["previous"]):
        point["state"]["positions"]["z"][1] = 99
    anchor["binding"] = digest((anchor["previous"], anchor["step_digest"]))
    saved.pop("checksum")
    saved["checksum"] = digest(saved)
    with pytest.raises(ValueError, match="position drift"):
        plan(sources, 2, 2, mode="infinite", steps=3, snapshot=saved)


def test_legacy_row_order_and_grain_v2_snapshot(tmp_path):
    from titaninfra.data.grain_packing import digest

    sources = [stream(tmp_path, ["abc"] * 10, sid, proportion=0.5, pack_strategy="no_pack") for sid in "za"]
    assert plan(sources, 2, 8, steps=3).mix_unit == "input_tokens"
    original = plan(sources, 2, 8, steps=3, mix_unit="row")
    identities = [(a.identity, 0.5) for a in sources]
    assert original.key == digest(("grain-v2", identities, 2, 8, "strict", 0, False, 0, 3, {}))
    first = original.advance()
    original.ack(first)
    saved = json.loads(json.dumps(original.snapshot(), sort_keys=True))
    assert set(saved["state"]) == {"weights", "positions", "epoch", "draw", "audit"}
    assert "mix_unit" not in saved
    resumed = plan(sources, 2, 8, steps=3, snapshot=saved)
    assert resumed.mix_unit == "row"
    with pytest.raises(ValueError, match="mix_unit.*fresh cursor"):
        plan(sources, 2, 8, steps=3, mix_unit="input_tokens", snapshot=saved)
    order = [row.stream_id for row in first.rows]
    while step := original.advance():
        other = resumed.advance()
        assert other == step and resumed.refs == original.refs
        order.extend(row.stream_id for row in step.rows)
        original.ack(step)
        resumed.ack(other)
    assert "".join(order) == "azzazzaazzaa"  # Seed zero, mix-v1, configuration order z then a.
    assert resumed.snapshot() == original.snapshot()


@pytest.mark.parametrize("unit", ["input_tokens", "loss_tokens"])
def test_token_exhaustion_rebases_on_survivors_at_commit(tmp_path, caplog, unit):
    from titaninfra.data.grain_packing import digest
    from titaninfra.data.grain_plan import ProbeLimit

    sources = [
        stream(tmp_path, ["abc"] * n, sid, proportion=w, pack_strategy="no_pack")
        for sid, n, w in [("z", 1, 0.5), ("b", 12, 0.375), ("c", 12, 0.125), ("off", 1, 0.0)]
    ]
    p = plan(sources, 2, 16, steps=2, window=1, lookahead=1, **_mix_options(unit))
    before = p.snapshot()
    with pytest.raises(ProbeLimit):
        p.plan()
    step = p.advance()
    # The fourth attempt is short by one token. Only b and c remain, with relative weights 3:1.
    assert "".join(row.stream_id for row in step.rows) == "zbcbbbcb"
    with pytest.raises(ValueError):
        p.ack(replace(step))
    assert p.snapshot() == before and p.exhaustions == () and "Grain stream exhausted" not in caplog.text
    assert p.plan() is step
    p.ack(step)
    assert p.state["consumed"] == {"z": 2, "b": 10, "c": 4, "off": 0}
    assert p.exhaustions == (dict(stream_id="z", epoch=0, draw=4, deficit=1, mix_unit=unit),)
    assert caplog.text.count("Grain stream exhausted") == 1
    saved = json.loads(json.dumps(p.snapshot(), sort_keys=True))
    assert saved["mix_unit"] == unit
    resumed = plan(sources, 2, 16, steps=2, snapshot=saved)
    assert resumed.mix_unit == unit
    assert resumed.advance() == p.advance() and resumed.refs == p.refs
    assert caplog.text.count("Grain stream exhausted") == 1
    assert {r.row.stream_id for r in p.refs} == {"b", "c"}
    # A valid outer checksum cannot justify debt inconsistent with the accepted row spans.
    saved["state"]["consumed"].update(b=8, c=6)
    saved.pop("checksum")
    saved["checksum"] = digest(saved)
    with pytest.raises(ValueError, match="drift"):
        plan(sources, 2, 16, steps=2, snapshot=saved)


def test_historical_loss_tokens_keep_global_epoch_scope(tmp_path):
    sources = [
        stream(tmp_path, ["abc"] * n, sid, proportion=0.5, pack_strategy="hard_truncate")
        for sid, n in [("z", 1), ("a", 2)]
    ]
    kwargs = dict(steps=2, saved_mix_unit="loss_tokens")
    strict = plan(sources, 2, 8, **kwargs)
    before = strict.snapshot()
    with pytest.raises(ValueError, match=r"horizon shortfall target=8 reachable=6.*exhausted=.*stream_id"):
        strict.advance()
    assert strict.snapshot() == before
    p = plan(sources, 2, 6, mode="infinite", **kwargs)
    first = p.advance()
    spans = [ref.spans[0].occurrence for ref in p.refs]
    p.ack(first)
    resumed = plan(sources, 2, 6, mode="infinite", snapshot=p.snapshot(), steps=2)
    assert resumed.advance() == p.advance() and resumed.refs == p.refs
    spans.extend(ref.spans[0].occurrence for ref in resumed.refs)
    assert "".join(o.stream_id for o in spans) == "zaazaa"
    assert [o.epoch for o in spans] == [0, 0, 0, 1, 1, 1]
    assert len({(o.stream_id, o.epoch, o.index) for o in spans}) == 6


@pytest.mark.parametrize(
    "quota,indices",
    [({"choose": 2}, [0, 2]), ({"repeat": 1.5}, [0, 2, 3, 4, 6, 0, 2, 3])],
)
def test_shared_metadata_concurrent_runs_keep_full_audit(tmp_path, monkeypatch, quota, indices):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from titaninfra.data.grain_packing import Stream

    a = stream(tmp_path, ["ABC", "", "DEF", "GHI", "JKL", "", "MNO", ""], pack_strategy="no_pack", **quota)
    reference = plan([a], 2, 2, window=2)
    assert [d.business_id for d in reference.selection["a"]] == indices
    assert [(d.business_id, d.reason) for d in reference.exclusions["a"]] == [(i, "empty") for i in (1, 5, 7)]

    def trace(planner):
        assert planner.key == reference.key
        assert planner.selection == reference.selection and planner.exclusions == reference.exclusions
        assert planner.final_summary == reference.final_summary
        draws = []
        while step := planner.advance():
            refs = planner.refs
            planner.ack(step)
            draws.append((step.digest, refs, planner.snapshot()))
        return draws

    expected = trace(reference)
    assert len(expected) == len(indices)
    start = Barrier(2)
    probes = []
    read = Stream._read

    def observe(source, req, *args, **kwargs):
        probes.extend((item.epoch, item.index) for item in req)
        return read(source, req, *args, **kwargs)

    monkeypatch.setattr(Stream, "_read", observe)

    def build(run):
        # Each experiment owns its source handle, local cache and window.
        other = replace(a, source=IndexedSource.from_stream(a.config), tokenizer=Text())
        if run < 3:
            start.wait(timeout=30)
        return plan(
            [other], 2, 2, window=run, metadata_dir=tmp_path / f"run-{run}", shared_metadata_dir=tmp_path / "shared"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        for planner in pool.map(build, (1, 2)):
            assert trace(planner) == expected
    assert [i for epoch, i in probes if epoch == 0] == list(range(8))
    assert [i for epoch, i in probes if epoch == 1] == indices[5:]
    # A third experiment must reuse the complete transcript, including the
    # unused tail. Source verification may read bytes but must not re-encode.
    probes.clear()
    assert trace(build(3)) == expected
    assert not probes


def test_shared_metadata_rechecks_ids_beyond_choose_and_rejects_stale_resume(tmp_path):
    texts = ["ABC", "DEF", "GHI", "JKL", ""]

    def build(run, ids, snapshot=None):
        a = stream(tmp_path, texts, ids=ids, choose=2, pack_strategy="no_pack")
        return plan(
            [a],
            2,
            2,
            window=2,
            snapshot=snapshot,
            metadata_dir=tmp_path / run,
            shared_metadata_dir=tmp_path / "shared",
        )

    old = build("cold", [0, 1, 2, 3, 4])
    old.ack(old.advance())
    saved = old.snapshot()
    # The first window already fills choose=2. The last row is itself
    # excluded, but its ID must still participate in the full snapshot audit.
    with pytest.raises(ValueError, match="duplicate business ID"):
        build("duplicate", [0, 1, 2, 3, 0])
    with pytest.raises(ValueError, match="snapshot drift"):
        build("changed", [0, 1, 2, 3, 5], saved)


def test_shared_metadata_proportion_report_does_not_scan(tmp_path, monkeypatch):
    from titaninfra.data.grain_exposure import grain_exposure
    from titaninfra.data.stream_exposure import exposure_report

    sources = [stream(tmp_path, ["ABC"] * 100, sid, proportion=0.5, pack_strategy="no_pack") for sid in "za"]
    reads = []
    take = IndexedSource.take

    def observe(source, indices, **kwargs):
        reads.extend(indices)
        return take(source, indices, **kwargs)

    monkeypatch.setattr(IndexedSource, "take", observe)
    planner = plan(
        sources, 2, 4, steps=2, window=1, metadata_dir=tmp_path / "local", shared_metadata_dir=tmp_path / "shared"
    )
    initial = planner.snapshot()
    exposure_report(grain_exposure(planner), steps=2, completed_steps=0)
    assert planner.snapshot() == initial and not reads
    step = planner.advance()
    assert step.rows and 0 < len(reads) < 100
    planner.ack(step)
    before = reads.copy()
    exposure_report(grain_exposure(planner), steps=2, completed_steps=1)
    assert reads == before
