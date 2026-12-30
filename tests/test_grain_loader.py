import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from titaninfra.config import StreamConfig
from titaninfra.data.elastic_plan import ShortWindow
from titaninfra.data.grain_packing import Stream
from titaninfra.data.grain_plan import Planner, ProbeLimit
from titaninfra.data.grain_sources import IndexedSource


class Text:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(ord, text))


@pytest.fixture
def stream(tmp_path):
    p = tmp_path / "x.parquet"
    pq.write_table(pa.table({"text": ["abcd", "xyz", "abc", "wxyz"] * 2}), p)
    return StreamConfig(local=str(p), stream_id="x", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack")


def config(stream, **kwargs):
    from titaninfra.data.grain_loader import GrainLoader

    return replace(
        GrainLoader.Config(
            streams=[stream],
            processors=[Text],
            asset_files=[(__file__,)],
            label_vocab_size=256,
            steps=4,
            shuffle=False,
            lookahead=1,
        ),
        **kwargs,
    )


def build(cfg, m=1):
    return cfg.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        vision_processor=None,
        max_context_length=5,
        num_tokens_per_microbatch=m * 5,
    )


def test_pinned_reopen_verifies_the_live_processor_without_building_a_duplicate(stream, tmp_path):
    from titaninfra.data.grain_workers import streams

    calls = []
    asset = tmp_path / "tokenizer"
    asset.write_text("v1")

    def make():
        calls.append(1)
        return Text()

    cfg = config(stream, processors=[make], asset_files=[(str(asset),)])
    original = streams(cfg)["x"].identity
    assert len(calls) == 2
    pinned = replace(cfg, pinned=(original,))
    assert streams(pinned)["x"].identity == original
    assert len(calls) == 3

    def changed():
        processor = Text()
        processor.revision = 2
        return processor

    with pytest.raises(ValueError, match="identity drift"):
        streams(replace(pinned, processors=[changed]))
    factories = iter((make, changed))
    with pytest.raises(ValueError, match="unstable processor"):
        streams(replace(cfg, processors=[lambda: next(factories)()]))
    asset.write_text("v2")
    with pytest.raises(ValueError, match="identity drift"):
        streams(pinned)


def test_budgeted_grain_windows(stream, monkeypatch):
    import grain

    from titaninfra.data.grain_documents import Occurrence

    mapped, reads = [], []
    grain_map, take = grain.MapDataset.map, IndexedSource.take

    def observe(dataset, transform):
        def apply(window):
            rows = transform(window)
            assert tuple(row.index for row in rows) == window
            mapped.append(window)
            return rows

        return grain_map(dataset, apply)

    def record(source, indices, *, max_bytes=None):
        reads.append((tuple(indices), max_bytes))
        return take(source, indices, max_bytes=max_bytes)

    monkeypatch.setattr(grain.MapDataset, "map", observe)
    monkeypatch.setattr(IndexedSource, "take", record)
    cfg = config(stream.model_copy(update={"choose": 8}), steps=None, max_bytes=65536, prefetch=2)
    dl = build(cfg)
    try:
        assert mapped == [(0, 1, 2, 3), (4, 5, 6, 7)]
        dl.prepare_step()
        assert mapped[2:] == [(0,), (1,)]
        source = dl.local["x"].source
        order = (3, 0, 3)
        req = tuple(Occurrence(source.digest, "x", 0, i, j) for i, j in enumerate(order))
        assert tuple(p.occurrence for p in dl.group.probe("x", req, 5)) == req
        assert mapped[-1] == order
        assert reads.pop(0) == (tuple(range(8)), 256 << 20)
        # The window budget is not divided by the prefetch depth.
        assert reads == [(w, 65536 - len(w) * 256 - 5 * 64) for w in mapped]
        dl.local["x"].probe(req, 5)
        assert mapped[-1] == mapped[-2] == order and reads[-1] == (order, None)
    finally:
        dl.close()


def test_single_rank_transition_checks_seals_without_serializing_for_peers(stream, monkeypatch):
    from contextlib import closing

    from titaninfra.data import grain_loader

    with closing(build(config(stream))) as loader:
        start = loader.state_dict()
        loader.prepare_step()
        stale = iter(loader)
        loader.load_state_dict(start)
        pending = loader.prepare_step()
        monkeypatch.setattr(grain_loader, "_update_fields", lambda *_: pytest.fail("serialized local agreement"))
        assert loader.prepare_step() is pending
        with pytest.raises(ValueError, match="stale iterator"):
            next(stale)
        loader.batches[0].labels[0] += 1
        with pytest.raises(ValueError, match="prepared batch drift"):
            next(iter(loader))
        assert loader.state_dict() == start and loader.drawn == 0


def test_commit_restore(stream, monkeypatch):
    # The restored run must spawn a real worker even on memory-constrained CI.
    monkeypatch.setattr("titaninfra.data.grain_workers._available_host_bytes", lambda: 128 << 30)
    cfg = config(stream)
    dl = build(cfg)
    start = dl.state_dict()
    assert isinstance(start["data_plan"], bytes)
    info = dl.prepare_step()
    assert info.gas == 2 and info.global_loss_tokens == info.global_input_tokens == dl.target == 5
    assert info.in_row_padding == 5 and info.physical_slots == 10
    it = iter(dl)
    b = next(it)
    assert isinstance(b, TokenizedTrainingMicrobatch)
    assert b.input.tolist() == [97, 98, 99, 0, 0] and b.labels.tolist() == [98, 99, 100, -100, -100]
    assert b.padding_mask.tolist() == [False] * 3 + [True] * 2
    with pytest.raises(ValueError):
        dl.commit(info.step)
    next(it)
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(dl.state_dict).result() == start
    dl.commit(info.step)
    with pytest.raises(ValueError):
        dl.commit(info.step)
    saved = dl.state_dict()
    assert saved != start
    expected = dl.prepare_step()
    assert dl.state_dict() == saved
    dl.close()
    children = set(multiprocessing.active_children())
    other = build(replace(cfg, num_workers=1, prefetch=2, window=2, lookahead=2), 2)
    try:
        other.load_state_dict(saved)
        actual = other.prepare_step()
        assert actual.gas == 1 and actual.plan_digest == expected.plan_digest
        assert actual.row_hashes == expected.row_hashes and actual.realized_digest == expected.realized_digest
        assert set(multiprocessing.active_children()) - children
    finally:
        other.close()
    assert not set(multiprocessing.active_children()) - children


def test_incomplete_restore(stream):
    a = Stream(stream, IndexedSource.from_stream(stream), Text(), "assets")
    p = Planner([a], seq_len=5, target=5, steps=4, shuffle=False)
    step = p.plan()
    p.ack(step)
    q = Planner([a], seq_len=5, target=5, steps=4, shuffle=False, snapshot=p.snapshot(), lookahead=1)
    for op in (q.snapshot, lambda: q.ack(step)):
        with pytest.raises(ValueError, match="restore incomplete"):
            op()
    with pytest.raises(ProbeLimit):
        q.plan()
    assert q.snapshot() == p.snapshot()


def test_validation(stream):
    cfg = config(stream, validation=True, steps=10, repeat=True)
    dl = build(cfg)
    assert [int(b.loss_token_counts) for b in dl] == [3, 2, 2, 3] * 2 + [3, 2]
    assert dl.closed
    assert len(list(build(replace(cfg, repeat=False, steps=None)))) == 8


@pytest.mark.parametrize(
    "sources, expected",
    [
        pytest.param({"z": ["A12", "B1234"]}, [("z", "A", 2), ("z", "B", 4), ("z", "A", 2)], id="short-pool"),
        pytest.param(
            {"z": ["A12", "B1234"], "a": ["C1", "D123"]},
            [("z", "A", 2), ("z", "B", 4), ("a", "C", 1), ("a", "D", 3), ("z", "A", 2)],
            id="two-streams",
        ),
    ],
)
def test_validation_reads_streams_in_order_then_repeats_to_step_limit(stream, tmp_path, sources, expected):
    # The first token identifies the source record even when the evaluation pass wraps.
    streams = []
    for sid, rows in sources.items():
        path = tmp_path / f"{sid}.parquet"
        pq.write_table(pa.table({"text": rows}), path)
        streams.append(stream.model_copy(update={"local": str(path), "stream_id": sid}))
    cfg = config(
        stream,
        streams=streams,
        processors=[Text] * len(streams),
        asset_files=[(__file__,)] * len(streams),
        num_workers=0,
    ).for_validation(len(expected))
    loader = build(cfg)
    observed = []
    for batch in loader:
        (row,) = loader.pending.rows
        count = int(batch.labels.ne(-100).sum())
        assert int(batch.loss_token_counts) == count == loader.info.global_loss_tokens
        observed.append((row.stream_id, chr(int(batch.input[0])), count))
    assert observed == expected


@pytest.mark.parametrize("fail_log", [False, True])
def test_validation_keeps_control_group_until_cleanup(stream, monkeypatch, fail_log):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS

    import torch

    from titaninfra.engine import grain

    cfg = config(stream).for_validation(2)
    model = torch.nn.Linear(1, 1)
    events = []

    def make_loader(**kwargs):
        dl = cfg.build(**kwargs)
        collect = dl.group.collect

        def checked_collect(fn):
            assert not dl.closed, "validation used a closed control group"
            return collect(fn)

        monkeypatch.setattr(dl.group, "collect", checked_collect)
        monkeypatch.setattr(dl.group, "close", lambda: events.append(("closed", model.training)))
        return dl

    def log_validation(*, loss, step, **kwargs):
        events.append(("logged", step, loss))
        if fail_log:
            raise RuntimeError("injected metric failure")

    monkeypatch.setattr(grain, "eval_loss", lambda *args: (2.5, 1))
    validator = NS(
        dl_config=NS(build=make_loader),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        seq_len=5,
        num_tokens_per_microbatch=5,
        vision_processor=None,
        metrics_processor=NS(reset=lambda: None, log_validation=log_validation),
        parallelism_context=NS(activate_spmd=nullcontext),
        parallelism=None,
        loss_fn=None,
        config=NS(steps=2),
    )
    with pytest.raises(RuntimeError, match="injected metric failure") if fail_log else nullcontext():
        grain.DenseValidator.validate(validator, [model], 7)
    assert events == [("logged", 7, 1.0), ("closed", True)]


def test_invalid(stream, monkeypatch):
    with pytest.raises(ValueError, match="dense"):
        build(config(stream, pp=2))
    dl = build(config(stream))
    for state in ({}, {"data_plan": b"bad"}):
        with pytest.raises(ValueError):
            dl.load_state_dict(state)

    def fail(*args, **kwargs):
        raise ShortWindow("upstream")

    monkeypatch.setattr(IndexedSource, "take", fail)
    with pytest.raises(ShortWindow, match="upstream"):
        dl.prepare_step()
    dl.close()


def test_vocab(stream):
    with pytest.raises(ValueError, match="outside"):
        build(config(stream, label_vocab_size=50)).prepare_step()


@pytest.mark.parametrize("fault", ["substitute", "counts", "extra", "weights", "worker"])
def test_tensor_fault(stream, fault):
    import torch

    dl = build(config(stream))
    original = dl.collate

    def bad(rows):
        if fault == "substitute":
            rows[0][1][0] += 1
        b = original(rows)
        if fault == "counts":
            b.loss_token_counts = b.loss_token_counts.float().reshape(1)
        if fault == "extra":
            b.labels = torch.cat([b.labels, torch.tensor([-100])])
        if fault == "weights":
            b.model_kwargs["loss_kwargs"] = {"loss_weights": torch.ones(5)}
        return b

    dl.collate = bad
    if fault == "worker":
        ordered = dl.workers.ordered

        def corrupt(jobs):
            for result in ordered(jobs):
                if isinstance(result[0], dict):
                    result[0]["input"][0] += 1
                yield result

        dl.workers.ordered = corrupt
    with pytest.raises(ValueError):
        dl.prepare_step()
    dl.close()


def test_upstream_limit(stream, monkeypatch):
    dl = build(config(stream))
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        assert len(calls) == 1
        raise ProbeLimit("source")

    monkeypatch.setattr(IndexedSource, "take", fail)
    with pytest.raises(ProbeLimit, match="source"):
        dl.prepare_step()
    dl.close()


def test_publication(stream, monkeypatch):
    dl = build(config(stream))
    old = dl.state_dict()
    u = dl.prepare_step()
    it = iter(dl)
    for _ in range(u.gas):
        next(it)

    def fail(*args):
        raise RuntimeError("encode")

    with monkeypatch.context() as m:
        m.setattr(dl, "_encode", fail)
        with pytest.raises(RuntimeError):
            dl.commit(0)
    assert old == dl.state_dict()
    with pytest.raises(ValueError, match="restore"):
        dl.prepare_step()
    dl.load_state_dict(old)
    assert dl.prepare_step() == u
    dl.close()


@pytest.mark.parametrize("count,tail", [(4, 0), (5, 3)])
def test_terminal(stream, count, tail):
    cfg = config(stream.model_copy(update={"choose": count}), steps=None, mode="drop_last", global_batch_size=1)
    dl = build(cfg)
    it = iter(dl)
    for step in range(2):
        u = dl.prepare_step()
        for _ in range(u.gas):
            next(it)
        assert dl.terminal_audit is None
        dl.commit(step)
    audit = dl.terminal_audit
    assert audit["totals"]["dropped"][0] == tail and audit["totals"]["trained"][0] == 10
    other = build(cfg, 2)
    other.load_state_dict(dl.state_dict())
    assert other.terminal_audit == audit and other.prepare_step() is None and other.prepare_step() is None
    other.close()
    dl.close()


def _no_pack_tail_peers(rank, rendezvous, cfg, saved, expected, final):
    from datetime import timedelta
    from functools import partial

    import torch
    import torch.distributed as dist

    from tests.test_grain_record_loader import _reader

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        with _reader(cfg, dp=2, rank=rank, local=2, size=5) as loader:
            collate = loader.collate

            def damage_empty_rank(rows, field, value):
                assert len(rows) == (1 if rank == 0 else 0)
                batch = collate(rows)
                if rank == 1:
                    getattr(batch, field)[-1] = value
                return batch

            # Corrupt only a collator-created slot. Both peers must reject
            # it against the independently sealed rows before either draws.
            for field, value in (("positions", -1), ("input", 0), ("labels", 1), ("padding_mask", False)):
                loader.load_state_dict(saved)
                loader.collate = partial(damage_empty_rank, field=field, value=value)
                with pytest.raises(ValueError, match="rank 1: .*batch tensor drift"):
                    loader.prepare_step()
                assert loader.state_dict() == saved and loader.info is None and loader.drawn == 0

            loader.collate = collate
            loader.load_state_dict(saved)
            update = loader.prepare_step()
            assert update.gas == 1 and update.physical_slots == 20 and update.dummy_slots == 15
            assert update.global_input_tokens == update.global_loss_tokens == 5
            assert update.rank_inputs == update.rank_losses == (5, 0)
            assert update.row_hashes == expected.row_hashes and update.plan_digest == expected.plan_digest
            batch = next(iter(loader))
            n = update.rank_inputs[rank]
            assert batch.input.tolist() == list(map(ord, "UVWXY"[:n])) + [cfg.pad_id] * (10 - n)
            assert batch.labels.tolist() == list(map(ord, "VWXYZ"[:n])) + [-100] * (10 - n)
            assert batch.positions.tolist() == list(range(5)) * 2
            assert batch.padding_mask.tolist() == [False] * n + [True] * (10 - n)
            assert int(batch.loss_token_counts) == n and batch.routing_token_counts.tolist() == [n]
            assert batch.model_kwargs["loss_kwargs"]["stream_ids"].tolist() == [0] * n + [-1] * (10 - n)
            assert loader.state_dict() == saved
            loader.commit(update.step)
            assert loader.state_dict() == final and loader.prepare_step() is None
    finally:
        dist.destroy_process_group()


@pytest.fixture
def no_pack_text_tail(tmp_path):
    from tests.test_grain_plan import stream as make_stream

    rows = ["ABCDEF", "GHIJKL", "MNOPQR", "STUVWX", "UVWXYZ"]
    source = make_stream(tmp_path, rows, name="x", pack_strategy="no_pack", choose=5)
    return config(
        source.config, steps=None, global_batch_size=4, budget_policy="cumulative", pad_id=7, stream_loss_ids=("x",)
    )


def test_no_pack_text_tail_rejects_explicit_weights(no_pack_text_tail):
    from contextlib import closing

    with pytest.raises(ValueError, match="unweighted"), closing(build(replace(no_pack_text_tail, weighted=True), m=2)):
        pytest.fail("an empty text rank has no weights to collate")


def test_no_pack_text_tail_with_empty_gloo_rank(tmp_path, no_pack_text_tail):
    from contextlib import closing

    import torch

    from tests.test_grain_loader_cumulative import consume

    if not torch.distributed.is_gloo_available():
        pytest.skip("requires CPU Gloo")
    cfg = no_pack_text_tail
    with closing(build(cfg, m=2)) as loader:
        first = consume(loader)
        assert first.global_loss_tokens == 20 and first.dummy_slots == 0
        loader.commit(first.step)
        saved = loader.state_dict()
        expected = consume(loader)
        assert expected.global_loss_tokens == 5 and expected.dummy_slots == 5
        loader.commit(expected.step)
        final = loader.state_dict()
    torch.multiprocessing.spawn(
        _no_pack_tail_peers, args=((tmp_path / "store").as_uri(), cfg, saved, expected, final), nprocs=2,
    )


class Future(Text):
    def encode(self, text, **kw):
        return super().encode(text.replace("w", "v"), **kw)


def test_future(stream):
    cfg = config(stream)
    dl = build(cfg)
    other = build(replace(cfg, processors=[Future]))
    with pytest.raises(ValueError):
        other.load_state_dict(dl.state_dict())
    dl.close()
    other.close()


def test_limits(stream):
    with pytest.raises(ValueError):
        build(config(stream, max_bytes=1)).prepare_step()
    with pytest.raises(ValueError):
        build(config(stream, pp=True))
    with pytest.raises(ValueError):
        build(config(stream, validation=True, repeat=False, steps=1))


def qwen():
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained("tests/fixtures/tokenizers/qwen3", local_files_only=True)


def test_no_pack_validation_skips_overlength_messages(tmp_path, caplog):
    import json

    from titaninfra.data.grain_loader import _evaluation

    turn = [dict(role=role, blocks=[dict(type="text", text="hello world")]) for role in ("user", "assistant")]
    path = tmp_path / "validation.parquet"
    pq.write_table(pa.table({"messages": [json.dumps(turn * 10), json.dumps(turn)]}), path)
    cfg = StreamConfig(
        local=str(path), stream_id="val", data_type="messages", tokenizer_name="qwen3", pack_strategy="no_pack"
    )
    stream = Stream(cfg, IndexedSource.from_stream(cfg), qwen(), "qwen")
    (row,) = _evaluation([stream], size=64, repeat=False, window=2)
    assert row.spans[0].occurrence.index == 1 and row.row.row_id == 0
    assert any(
        r.levelname == "WARNING" and "overlength" in r.message and "index=0" in r.message for r in caplog.records
    )
    with pytest.raises(ValueError, match="empty validation pass"):
        next(_evaluation([stream], size=2, repeat=True, window=1))


def test_weighted_eval(tmp_path):
    import json

    p = tmp_path / "chat.parquet"
    msg = [
        dict(role="user", blocks=[dict(type="text", text="q")]),
        dict(role="assistant", weight=0.4, blocks=[dict(type="text", text="answer")]),
    ]
    pq.write_table(pa.table({"messages": [json.dumps(msg)]}), p)
    c = StreamConfig(local=str(p), data_type="messages", tokenizer_name="qwen3", sft_mask_mode="manual")
    cfg = config(
        c, processors=[qwen], asset_files=[("tests/fixtures/tokenizers/qwen3/tokenizer.json",)], label_vocab_size=152064
    ).for_validation(-1)
    dl = cfg.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        max_context_length=512,
        num_tokens_per_microbatch=1024,
        vision_processor=None,
    )
    it = iter(dl)
    b = next(it)
    w = b.to_input_dict("cpu")["loss_kwargs"]["loss_weights"]
    assert (w == 0.4).any() and not w[b.padding_mask].any() and b.loss_token_counts == b.labels.ne(-100).sum() > 0
    assert b.padding_mask[512:].all()
    print("weighted", int((~b.padding_mask).sum()), int(b.loss_token_counts), int((w == 0.4).sum()))
    it.close()
    assert dl.closed


def test_packed_pixels_check_each_segment_without_another_concat(monkeypatch):
    import torch

    from titaninfra.data.grain_packing import _matches_pixels

    packed = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    parts = [packed[:2].clone(), packed[2:].clone()]

    def unexpected_cat(*args, **kwargs):
        pytest.fail("Pixel verification allocated a second packed row")

    monkeypatch.setattr(torch, "cat", unexpected_cat)
    assert _matches_pixels(None, [])
    assert _matches_pixels(packed, parts)
    assert _matches_pixels(packed, [packed.clone()])
    assert not _matches_pixels(None, parts)
    assert not _matches_pixels(packed, [])
    assert not _matches_pixels(packed, parts[::-1])
    assert not _matches_pixels(packed[:-1], parts)
    assert not _matches_pixels(packed, parts[:1])
    assert not _matches_pixels(packed.reshape(6, 2, 2), parts)
    assert not _matches_pixels(packed.double(), parts)
    parts[-1][-1, -1] += 1
    assert not _matches_pixels(packed, parts)


def test_vision_loader(tmp_path, monkeypatch):
    import io

    import lance
    from PIL import Image
    from tokenizers import Tokenizer, models, pre_tokenizers

    class Vision:
        def __init__(self):
            self.t = Tokenizer(
                models.WordLevel(
                    {
                        "<|video_pad|>": 6,
                        "q": 1,
                        "a": 2,
                        "<|vision_start|>": 3,
                        "<|image_pad|>": 4,
                        "<|vision_end|>": 5,
                    },
                    unk_token="q",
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
    )

    cfg = config(c, processors=[Vision]).for_validation(-1)

    def make():
        return cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=Vision(),
            max_context_length=512,
            num_tokens_per_microbatch=512,
            vision_processor=None,
        )

    from titaninfra.data.multimodal.mm_collate import MMCollator

    native = MMCollator.__call__
    calls = []

    def observe(self, rows):
        calls.append(len(rows))
        return native(self, rows)

    with monkeypatch.context() as patch:
        patch.setattr(MMCollator, "__call__", observe)
        (b,) = list(make())
    assert calls == [1]
    assert b.model_kwargs["mrope_positions"].shape == (512, 3) and len(b.model_kwargs["grid_thw"]) == 2
    print("vision", b.model_kwargs["grid_thw"], b.model_kwargs["pixel_values"].shape)
    for field in ("pixel_values", "grid_thw", "mrope_positions"):
        dl = make()
        original = dl.collate

        def corrupt(rows, field=field, original=original):
            batch = original(rows)
            batch.model_kwargs.pop(field)
            return batch

        dl.collate = corrupt
        with pytest.raises(ValueError):
            next(iter(dl))
        assert dl.closed

    def mutate_source(self, rows):
        rows[0][0]["pixel_values"].numpy().flat[0] += 1
        return native(self, rows)

    with monkeypatch.context() as patch:
        patch.setattr(MMCollator, "__call__", mutate_source)
        with pytest.raises(ValueError, match="batch tensor drift"):
            list(make())

    def shared(self, rows):
        b = native(self, rows)
        b.model_kwargs["mrope_positions"].zero_()
        return b

    monkeypatch.setattr(MMCollator, "__call__", shared)
    with pytest.raises(ValueError, match="mRoPE"):
        list(make())
    cfg.max_pixels = 4000
    with pytest.raises(ValueError, match="raw"):
        list(make())


def test_cpu_domains():
    from titaninfra.data.grain_workers import partition

    assert partition([[0, 1], [2, 3]], 1) == [2, 3]
    assert partition([[0, 1], [0, 1]], 1) == [1]


@pytest.mark.parametrize("workers", [0, 1])
def test_raw_budget(stream, workers):
    pq.write_table(pa.table({"text": ["a" * 50000]}), stream.local)
    dl = build(config(stream, num_workers=workers, max_bytes=32768))
    try:
        with pytest.raises(ValueError, match="raw"):
            dl.prepare_step()
    finally:
        dl.close()


def test_live_chain(stream):
    dl = build(config(stream.model_copy(update={"choose": 4}), steps=None))
    it = iter(dl)
    for step in range(2):
        u = dl.prepare_step()
        for _ in range(u.gas):
            next(it)
        if step == 0:
            dl.commit(step)
            dl.planner.final_summary["streams"]["x"]["trained_rows"] = "bad"
        else:
            with pytest.raises(ValueError):
                dl.commit(step)
    dl.close()


def test_backend_flag():
    from titaninfra.data.grain_workers import processor_key

    class Wrapper:
        def __init__(self, flag):
            self.backend_tokenizer = qwen().backend_tokenizer
            self.chat_template = "same"
            self.special_tokens_map = {}
            self.padding_side = self.truncation_side = "right"
            self.flag = flag

        def encode(self, text, **kw):
            return self.backend_tokenizer.encode(text + "!" if self.flag and text == "later" else text).ids

    assert processor_key(Wrapper(True)) != processor_key(Wrapper(False))


def test_preseal(stream, monkeypatch):
    import torch

    dl = build(config(stream))
    original = torch.LongTensor

    def substitute(data):
        x = original(data)
        x[0] += 1
        return x

    monkeypatch.setattr(torch, "LongTensor", substitute)
    with pytest.raises(ValueError):
        dl.prepare_step()
    dl.close()


class GuardText(Text):
    def encode(self, *args, **kwargs):
        raise AssertionError("processor invoked before admission")

    def get_vocab(self):
        return {"<|vision_start|>": 3, "<|image_pad|>": 4, "<|vision_end|>": 5, "<|video_pad|>": 6}


def jpeg_bytes():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("workers", [0, 1])
@pytest.mark.parametrize("layout", ["binary", "inline"])
def test_media_admission(tmp_path, workers, layout, monkeypatch):
    import base64
    import json

    import lance

    from titaninfra.data import grain_documents

    raw = jpeg_bytes()
    path = tmp_path / "images.lance"
    if layout == "binary":
        row = dict(images=[raw], image_positions=[1], text_segments=["q", "a"])
    else:
        row = dict(
            messages=json.dumps([dict(role="user", blocks=[dict(type="image", image=base64.b64encode(raw).decode())])])
        )
    lance.write_dataset(pa.Table.from_pylist([row]), path)
    c = StreamConfig(
        local=str(path),
        data_type="messages" if layout == "inline" else "text",
        tokenizer_name="qwen3_5",
        pack_strategy="full_sample",
        resolution_policy={"min_pixels": 65536},
        add_bos_eos=False,
    )
    cfg = config(c, processors=[GuardText], num_workers=workers, max_pixels=32768).for_validation(-1)

    def fail(*args, **kwargs):
        raise AssertionError("decoder invoked before admission")

    monkeypatch.setattr(grain_documents, "preprocess_image", fail)
    dl = cfg.build(
        dp_world_size=1, dp_rank=0, tokenizer=GuardText(), max_context_length=512, num_tokens_per_microbatch=512
    )
    # An unreadable medium is a per-sample rejection: the row is skipped and
    # the decoder is never invoked. A budget that cannot take the row is
    # fatal for the window. Both paths agree, whichever worker layout runs.
    if layout == "binary":
        with pytest.raises(ValueError, match="budget"):
            list(dl)
    else:
        with pytest.raises(ValueError, match="empty validation pass"):
            list(dl)
    assert dl.closed


def test_unrelated_bytes(stream):
    pq.write_table(pa.table({"text": ["abcd", "xyz"], "opaque": [jpeg_bytes()[:80]] * 2}), stream.local)
    dl = build(config(stream, processors=[Text]))
    assert dl.prepare_step().global_input_tokens == 5
    dl.close()


@pytest.mark.parametrize("workers", [0, 1])
def test_truncated_media(tmp_path, workers):
    import lance

    path = tmp_path / "truncated.lance"
    lance.write_dataset(
        pa.Table.from_pylist([dict(id=17, images=[jpeg_bytes()[:80]], image_positions=[1], text_segments=["q", "a"])]),
        path,
    )
    c = StreamConfig(
        local=str(path),
        stream_id="broken",
        tokenizer_name="qwen3_5",
        pack_strategy="full_sample",
        resolution_policy={"min_pixels": 1024},
        add_bos_eos=False,
    )
    cfg = config(c, processors=[GuardText], num_workers=workers).for_validation(-1)
    dl = cfg.build(
        dp_world_size=1, dp_rank=0, tokenizer=GuardText(), max_context_length=512, num_tokens_per_microbatch=512
    )
    from titaninfra.data.grain_documents import Occurrence

    a = dl.remote[0]
    occ = Occurrence(a.source.digest, a.sid, 0, 0, 0)
    try:
        (d,) = a.probe((occ,), 512)
        assert (d.occurrence, d.business_id, d.reason) == (occ, 17, "invalid_image")
    finally:
        dl.close()


def test_infrastructure(stream, monkeypatch):
    dl = build(config(stream))

    def fail(*args, **kwargs):
        raise PermissionError("source denied")

    monkeypatch.setattr(IndexedSource, "take", fail)
    with pytest.raises(PermissionError):
        dl.prepare_step()
    dl.close()


def test_cumulative_resize():
    from titaninfra.data.grain_workers import Admission

    c = StreamConfig(local="fixture", tokenizer_name="qwen3_5", resolution_policy={"min_pixels": 1024})
    raw = jpeg_bytes()
    # A 32x32 image is four 16px patches = 1024 decoded pixels; two images
    # need 2048, so a 2047 pixel budget rejects the second one.
    budget = Admission(1 << 20, 2047)
    with pytest.raises(ValueError, match="budget"):
        budget.check(dict(text_segments=["q"], images=[raw, raw]), c)


def test_media_permission(monkeypatch):
    from titaninfra.data.grain_documents import Image, image_dimensions

    def deny(*args):
        raise PermissionError("permission denied")

    monkeypatch.setattr(Image, "open", deny)
    with pytest.raises(PermissionError):
        image_dimensions(b"jpeg")


def test_bounded_lance_calls(tmp_path, monkeypatch):
    import lance

    from titaninfra.data.grain_documents import Occurrence

    path = tmp_path / "bulk.lance"
    ds = lance.write_dataset(pa.table({"text": [f"{i:03}" for i in range(16)], "id": list(range(16))}), path)
    c = StreamConfig(
        local=str(path), stream_id="bulk", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack"
    )
    dl = build(config(c, window=16, lookahead=16, validation=True, steps=None))
    calls = []
    real = type(ds).take

    def count(self, indices, **kw):
        calls.append(tuple(indices))
        return real(self, indices, **kw)

    monkeypatch.setattr(type(ds), "take", count)
    try:
        a = dl.remote[0]
        source = a.source
        indices = [15, 2, 15, 0, 9, 8, 7, 6, 5, 4, 3, 1, 12, 13, 14, 10]
        req = tuple(Occurrence(source.digest, a.sid, 0, i, j) for i, j in enumerate(indices))
        docs = a.probe(req, 5)
        assert [d.business_id for d in docs] == indices
        probes = len(calls)
        calls.clear()
        rows = source.project(["text"]).take(indices, max_bytes=1 << 26)
        assert [row.data for row in rows] == [{"text": f"{i:03}"} for i in indices]
        bulk = len(calls)
        calls.clear()
        print("Lance 16 source/probe", bulk, probes)
        assert bulk <= 2 and probes <= 4
        with pytest.raises(ValueError, match="budget"):
            source.take([0] * 16, max_bytes=100)
        assert source.take([0], max_bytes=100)[0].data["id"] == 0
        calls.clear()
        assert next(iter(dl)).input[:2].tolist() == [48, 48]
        assert len(calls) <= 5
    finally:
        dl.close()
