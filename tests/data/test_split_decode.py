"""Split text-tokenization and image-decoding CPU-domain tests."""

from __future__ import annotations

import base64
import gc
import io
import json
import math
import weakref
from concurrent.futures import Future
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data import grain_documents, grain_workers
from titaninfra.data.cpu_affinity import available_cpus
from titaninfra.data.grain_documents import Occurrence, process_window
from titaninfra.data.grain_packing import Span, Stream
from titaninfra.data.grain_sources import IndexedSource, RawRow
from titaninfra.data.grain_workers import Workers, _is_split_stream
from titaninfra.data.sft.dispatch import tokenize_sample

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "tokenizers"
INKLING2_ROOT = FIXTURE_ROOT / "inkling2_loop"


@pytest.fixture
def room_for_both_pools(monkeypatch):
    # Exercise dispatch independently of the host running these tests.
    # test_worker_scheduling covers inline fallback under memory pressure.
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)


def _vision_tokenizer():
    words = [
        "[UNK]", "q", "a", "think", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
        "<|im_start|>", "<|im_end|>", "user", "assistant",
    ]
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)), strict=True)), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", bos_token="<s>", eos_token="</s>"
    )


def _jpeg(color, size=(64, 32)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _image_block(raw):
    return {
        "type": "image",
        "source": {"type": "base64", "data": base64.b64encode(raw).decode()},
    }


def _binary_image_block(raw):
    return {"type": "image", "source": {"type": "bytes", "data": raw}}


def _qwen_config(path):
    return StreamConfig(
        local=str(path),
        stream_id="stream",
        tokenizer_name="qwen3_5",
        family="qwen3_5",
        data_type="messages",
        pack_strategy="full_sample",
        resolution_policy=ResolutionPolicy(min_pixels=1024),
        add_bos_eos=False,
    )


def _rows():
    good = _jpeg("red")
    return [
        RawRow(
            "snap",
            0,
            {
                "id": "good",
                "messages": [
                    {"role": "user", "blocks": [{"type": "text", "text": "q"}, _image_block(good)]},
                    {"role": "assistant", "blocks": [{"type": "text", "text": "a"}]},
                ],
            },
        ),
        RawRow(
            "snap",
            1,
            {
                "id": "text",
                "messages": [
                    {"role": "user", "blocks": [{"type": "text", "text": "q"}]},
                    {"role": "assistant", "blocks": [{"type": "text", "text": "a"}]},
                ],
            },
        ),
        RawRow(
            "snap",
            2,
            {
                "id": "bad-image",
                "messages": [
                    {"role": "user", "blocks": [_image_block(b"bad")]},
                    {"role": "assistant", "blocks": [{"type": "text", "text": "a"}]},
                ],
            },
        ),
        RawRow("snap", 3, {"id": "bad-messages", "messages": "{"}),
        RawRow(
            "snap",
            4,
            {
                "id": "bad-payload",
                "messages": [
                    {
                        "role": "user",
                        "blocks": [
                            {"type": "image", "source": {"type": "base64", "data": "!" + base64.b64encode(good).decode()}}
                        ],
                    },
                    {"role": "assistant", "blocks": [{"type": "text", "text": "a"}]},
                ],
            },
        ),
    ]


def _assert_outcome_equal(left, right):
    assert left.occurrence == right.occurrence
    assert left.business_id == right.business_id
    assert left.reason == right.reason
    assert left.digest == right.digest
    assert type(left.document) is type(right.document)
    if hasattr(left.document, "tokens"):
        assert left.document.tokens == right.document.tokens
        assert left.document.images[1] == right.document.images[1]
        if left.document.images[0] is None:
            assert right.document.images[0] is None
        else:
            assert torch.equal(left.document.images[0], right.document.images[0])
    else:
        assert left.document == right.document


def test_split_helpers_match_process_window_bitwise_and_order():
    tok = _vision_tokenizer()
    config = _qwen_config("fixture")
    rows = _rows()
    seq_len = 512
    serial = process_window(rows, config, tok, seq_len=seq_len, epoch=2, start_ordinal=7)
    occs = [
        Occurrence(row.digest, config.resolve_stream_id(), 2, 7 + pos, row.index)
        for pos, row in enumerate(rows)
    ]
    text_results = [
        grain_documents.split_text_row(row, occ, config, tok, seq_len)
        for row, occ in zip(rows, occs, strict=True)
    ]
    image_results = [
        grain_documents.split_image_row(row, occ, config, seq_len)
        for row, occ in zip(rows, occs, strict=True)
    ]
    split_groups = grain_documents.split_finish_window(config, tok, [occs], [text_results], [image_results], seq_len)
    assert [o.occurrence for o in split_groups[0]] == [o.occurrence for o in serial]
    assert [o.business_id for o in split_groups[0]] == [o.business_id for o in serial]
    assert [o.reason for o in split_groups[0]] == [o.reason for o in serial]
    for left, right in zip(split_groups[0], serial, strict=True):
        _assert_outcome_equal(left, right)
    assert [o.reason for o in split_groups[0]] == [None, None, "invalid_image", "invalid_messages", "invalid_sample"]


def test_split_error_precedence_matches_process_window():
    tok = _vision_tokenizer()
    config = _qwen_config("fixture")
    rows = [
        RawRow(
            "snap",
            0,
            {
                "messages": [
                    {"role": "user", "blocks": [_image_block(b"bad")]},
                    {"role": "assistant", "blocks": [{"type": "text", "text": "a"}]},
                ],
            },
        ),
        RawRow(
            "snap",
            1,
            {
                "messages": [
                    {"role": "user", "blocks": [_image_block(_jpeg("blue"))]},
                    {"role": "assistant", "blocks": [{"type": "text", "text": "a"}]},
                ],
            },
        ),
    ]
    serial = process_window(rows, config, tok, seq_len=2, epoch=0, start_ordinal=0)
    occs = [Occurrence(row.digest, config.resolve_stream_id(), 0, pos, row.index) for pos, row in enumerate(rows)]
    texts = [
        grain_documents.split_text_row(row, occ, config, tok, 2)
        for row, occ in zip(rows, occs, strict=True)
    ]
    images = [
        grain_documents.split_image_row(row, occ, config, 2)
        for row, occ in zip(rows, occs, strict=True)
    ]
    split = grain_documents.split_finish_window(config, tok, [occs], [texts], [images], 2)[0]
    assert [o.reason for o in split] == [o.reason for o in serial] == ["invalid_image", "overlength"]
    for left, right in zip(split, serial, strict=True):
        _assert_outcome_equal(left, right)


def test_split_assembler_prepare_finish_parity():
    from titaninfra.data.sft.assembler import assemble, finish_assembly, prepare_assembly
    from titaninfra.data.sft.segment import SegKind, Segment, TokenClass

    tok = _vision_tokenizer()
    segments = [
        Segment(
            text="q ", token_ids=None, kind=SegKind.CONTENT, role="user",
            is_generation=False, token_class=TokenClass.PROTOCOL,
        ),
        Segment(
            text=None, token_ids=None, kind=SegKind.IMAGE, role="user",
            is_generation=False, token_class=TokenClass.PROTOCOL, image_source={},
        ),
        Segment(
            text=" a", token_ids=None, kind=SegKind.CONTENT, role="assistant",
            is_generation=True, token_class=TokenClass.DECODED, scale_factor=0.5,
        ),
    ]
    decoded = [(torch.zeros(4, 8), torch.tensor([1, 4, 4]))]
    expected = assemble(segments, tok, mode="sft", spatial_merge_size=2, decoded_images=decoded)
    prepared = prepare_assembly(segments, tok, mode="sft", spatial_merge_size=2)
    actual = finish_assembly(prepared, tok, decoded_images=decoded)
    assert actual.input_ids == expected.input_ids
    assert actual.labels == expected.labels
    assert actual.positions == expected.positions
    assert actual.loss_weights == expected.loss_weights
    assert actual.grid_thw == expected.grid_thw
    assert torch.equal(actual.pixel_values, expected.pixel_values)


def test_dispatch_prepare_finish_matches_tokenize_sample():
    from titaninfra.data.sft.dispatch import finish_tokenize_sample, prepare_tokenize_sample

    tok = _vision_tokenizer()
    sample = {
        "messages": [
            {"role": "user", "blocks": [{"type": "text", "text": "q"}, _image_block(_jpeg("red"))]},
            {"role": "assistant", "blocks": [{"type": "text", "text": "a"}]},
        ],
        "loss_config": {"type_overrides": {"thinking": 0.5}},
    }
    decoded = [(torch.zeros(4, 8), torch.tensor([1, 4, 4]))]
    expected = tokenize_sample(
        sample, tok, "qwen3_5", spatial_merge_size=2, decoded_images=decoded
    )
    prepared = prepare_tokenize_sample(
        sample, tok, "qwen3_5", spatial_merge_size=2, loss_config=sample["loss_config"]
    )
    actual = finish_tokenize_sample(prepared, tok, decoded)
    assert actual.input_ids == expected.input_ids
    assert actual.labels == expected.labels
    assert actual.positions == expected.positions
    assert actual.loss_weights == expected.loss_weights
    assert actual.grid_thw == expected.grid_thw
    assert torch.equal(actual.pixel_values, expected.pixel_values)


def _window_images(local, job, windows, cache=None):
    images = grain_workers._SplitImages(local[job[0]], job, windows, cache)
    for task, results in images.tasks:
        results.append(grain_workers._split_image_run(local, task))
    return images.result()


class _SyncExecutor:
    instances: list[_SyncExecutor] = []
    active = None

    def __init__(self, max_workers, *, mp_context=None, initializer=None, initargs=()):
        self.max_workers = max_workers
        self.mp_context = mp_context
        self.initializer = initializer
        self.initargs = initargs
        self.cpus = tuple(initargs[1])
        self.submitted = []
        self.closed = False
        self.__class__.instances.append(self)

    def submit(self, fn, *args):
        self.submitted.append((fn.__name__, args[1]))
        previous = self.__class__.active
        self.__class__.active = self
        future = Future()
        try:
            future.set_result(fn(*args))
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            self.__class__.active = previous
        return future

    def shutdown(self, cancel_futures=False):
        self.closed = True


def _inkling_rows(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = _jpeg("green")
    rows = [
        {
            "id": "img",
            "messages": [
                {"role": "user", "blocks": [_binary_image_block(raw), {"type": "text", "text": "2+2?"}]},
                {"role": "assistant", "content": "4"},
            ],
        },
        {
            "id": "qa",
            "messages": [
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "4"},
            ],
        },
        {
            "id": "bad",
            "messages": [
                {"role": "user", "blocks": [_binary_image_block(b"bad")]},
                {"role": "assistant", "content": "4"},
            ],
        },
    ]
    source = pa.struct([("type", pa.string()), ("data", pa.binary())])
    block = pa.struct([("type", pa.string()), ("text", pa.string()), ("source", source)])
    message = pa.struct([("role", pa.string()), ("content", pa.string()), ("blocks", pa.list_(block))])
    table = pa.table(
        {
            "id": [row["id"] for row in rows],
            "messages": pa.array([row["messages"] for row in rows], type=pa.list_(message)),
        }
    )
    pq.write_table(table, path)
    config = StreamConfig(
        local=str(path),
        stream_id="mm",
        tokenizer_name="inkling2_loop",
        family="inkling2_loop",
        data_type="messages",
        pack_strategy="full_sample",
        resolution_policy=ResolutionPolicy(min_pixels=1, max_pixels=4096**2),
        add_bos_eos=False,
    )
    return config


def _inkling_tokenizer():
    if not (INKLING2_ROOT / "tokenizer.json").is_file():
        pytest.skip("requires the local inkling2_loop tokenizer fixture")
    return AutoTokenizer.from_pretrained(str(INKLING2_ROOT), local_files_only=True)


def _materialize_job(stream, occurrence, seq_len):
    row = stream.source.take([occurrence.index])[0]
    outcome = process_window([row], stream.config, stream.tokenizer, seq_len=seq_len, epoch=0, start_ordinal=0)[0]
    doc = outcome.document
    tokens = doc.tokens if hasattr(doc, "tokens") else doc
    labels = sum(t[1] != -100 for t in tokens)
    patches = sum(math.prod(g) for g in doc.images[1]) if hasattr(doc, "images") else 0
    ref = stream.reference(0, (Span(occurrence, outcome.digest, 0, len(tokens)),), seq_len, labels, patches)
    return ref


def _image_windows(tmp_path, monkeypatch, counts, *, depth=1, image_block=_binary_image_block):
    from tests.test_grain_qwen35_image_budget import _stream, _turn

    sizes = ((64, 32), (32, 64), (64, 64), (32, 32))
    rows = []
    for row, count in enumerate(counts):
        images = [
            image_block(_jpeg((i * 4, row * 17, 255 - i * 4), sizes[i % len(sizes)]))
            for i in range(count)
        ]
        rows.append(_turn(*images))
    stream, request = _stream(tmp_path, *rows)
    local = {stream.sid: stream}
    monkeypatch.setattr(grain_workers, "_local", local, raising=False)
    monkeypatch.setattr(grain_workers, "ProcessPoolExecutor", _SyncExecutor)
    _SyncExecutor.instances.clear()
    cfg = SimpleNamespace(
        num_workers=None, prefetch=depth, max_bytes=8 << 20, max_pixels=1 << 20,
        pinned=(), multimodal_worker_cpu_ratio=1.0,
    )
    return stream, request, Workers(local, cfg, list(range(4)))


@pytest.mark.parametrize(
    "backend,count",
    [(backend, n) for n in (1, 4, 16, 64) for backend in ("local", "shared")] + [("failed", 4)],
)
def test_one_window_refills_free_image_slots_before_slow_first_image(
    tmp_path, monkeypatch, room_for_both_pools, backend, count,
):
    stream, request, workers = _image_windows(tmp_path, monkeypatch, [count])
    width = 2048
    submitted = []
    first = Future()
    submit_local = workers.submit_local
    wait = grain_workers.wait

    def bounded_wait(active, **kwargs):
        assert 1 <= len(active) <= 2
        done, pending = wait(active, timeout=2, **kwargs)
        assert done, "waiting for image 0 blocked a free decode slot"
        return done, pending

    def submit(task):
        submitted.append(task)
        if count > 1 and task.index == 0:
            return first
        if backend == "failed":
            failed = Future()
            failed.set_exception(RuntimeError("decode worker exited"))
            return failed
        result = submit_local(task)
        if task.index == 2:
            first.set_result(submit_local(submitted[0]).result())
        return result

    monkeypatch.setattr(grain_workers, "wait", bounded_wait)
    try:
        assert workers.worker_counts["multimodal"] == 2
        if backend == "shared":
            def close_shared():
                assert not workers.multimodal_pool.closed

            workers.shared_decode = SimpleNamespace(
                capacity=2, submit=submit, close=close_shared, stats=lambda: {"requests": len(submitted)},
            )
        else:
            monkeypatch.setattr(workers, "submit_local", submit)
        jobs = [(stream.sid, request, width, None)]
        if backend == "failed":
            with pytest.raises(RuntimeError, match="decode worker exited"):
                list(workers.ordered(jobs))
            assert first.cancelled() and [task.index for task in submitted] == [0, 2]
            assert workers.stats()["prefetch"]["pending"] == 0
            return

        (probe,) = stream.probe(request, width)
        assert probe.reason is None and probe.patches > 0
        assert list(workers.ordered(jobs)) == [(probe,)]
        # Oldest image is protected. The others cost 4K, 2K, 2K or
        # 1K pixels, with equal-cost tasks retaining their original order.
        order = [0] + sorted(range(1, count), key=lambda i: -(2, 2, 4, 1)[i % 4])
        assert [(task.occurrence, task.index) for task in submitted] == [(request[0], i) for i in order]
        assert workers.stats()["prefetch"]["peak_pending"] == 1
        ref = stream.reference(
            0, (Span(probe.occurrence, probe.digest, 0, probe.length),), width, probe.labels - probe.first, probe.patches
        )
        expected = stream.materialize(ref, width, pad_id=0, sealed=True)
        (actual,) = workers.ordered([(stream.sid, ref, width, 0)])
        assert len(submitted) == count  # Owner served the admitted probe's private copies.
        assert workers.stats()["cache"][stream.sid]["hits"] == 1
        assert len(actual[0]["grid_thw"]) == count
        assert actual[2] == expected[2]
        torch.testing.assert_close(actual[:2], expected[:2], atol=0, rtol=0)
        if backend == "shared":
            assert workers.stats()["shared_decode"] == {"requests": count}
    finally:
        workers.close()


def test_delayed_worker_futures_release_shared_tensors_without_gc(tmp_path, monkeypatch, room_for_both_pools):
    _, request, workers = _image_windows(tmp_path, monkeypatch, [1])
    pending = []

    def delay(*args):
        pending.append(Future())
        return pending[-1]

    def consume(submit):
        # Complete after callback registration, as a process-pool worker would.
        handle = submit()
        future = pending.pop()
        assert not future.done()
        pixels = torch.empty((4, 32), device="cpu").share_memory_()
        future.set_result(pixels)
        assert handle.result() is pixels
        return weakref.ref(future), weakref.ref(pixels)

    with closing(workers):
        monkeypatch.setattr(workers.multimodal_pool, "submit", delay)
        monkeypatch.setattr(workers.pool, "submit", delay)
        task = grain_documents.ImageTask(request[0], 0, _jpeg("red"))

        def decode():
            # The shared broker gets the raw Future, without the wrapper.
            return workers.submit_local(task)

        def finish():
            return workers._submit(grain_workers.TASK_TOKENIZE, grain_workers._split_finish_run)

        enabled = gc.isenabled()
        gc.disable()
        try:
            for submit in (decode, finish):
                future, pixels = consume(submit)
                assert future() is None and pixels() is None
                failed = submit()
                pending.pop().set_exception(RuntimeError("worker failed"))
                assert failed.cancel() is False
                cancelled = submit()
                assert cancelled.cancel() and pending.pop().cancelled()
        finally:
            if enabled:
                gc.enable()

        stats = workers.stats()
        for kind in ("decode", "tokenize"):
            counts = stats["tasks"][kind]
            assert counts["submitted"] == 3 and counts["in_flight"] == 0
            assert counts["completed"] == counts["failed"] == counts["cancelled"] == 1
        assert stats["rejections"] == {"RuntimeError: worker failed": 2}


@pytest.mark.parametrize("image_block", [_binary_image_block, _image_block], ids=["binary", "base64"])
def test_ready_text_delivery_reclaims_decode_slots_with_stable_media_costs(
    tmp_path, monkeypatch, room_for_both_pools, image_block,
):
    stream, request, workers = _image_windows(tmp_path, monkeypatch, [0, 0, 4], depth=3, image_block=image_block)
    jobs = [(stream.sid, (occ,), 1024, None) for occ in request]
    expected = [stream.probe((occ,), 1024) for occ in request]
    with closing(workers), closing(workers.ordered(jobs)) as deliveries:
        assert workers.worker_counts["multimodal"] == 2
        assert next(deliveries) == expected[0]
        # Both decode slots finished synchronously. The next two images
        # should already be dispatched before the first text row is yielded.
        assert [task.index for _, task in workers.multimodal_pool.submitted] == [0, 2, 1, 3]
        assert list(deliveries) == expected[1:]


def test_unknown_image_cost_keeps_fifo_without_reading_headers_twice(
    tmp_path, monkeypatch, room_for_both_pools,
):
    stream, request, workers = _image_windows(tmp_path, monkeypatch, [4])
    dimensions = grain_workers.image_dimensions
    charged = []

    def omit_one_estimate(raw):
        charged.append(raw)
        if len(charged) == 2:
            raise grain_workers.DocumentRejected("invalid_image")
        return dimensions(raw)

    expected = stream.probe(request, 1024)
    with closing(workers):
        monkeypatch.setattr(grain_workers, "image_dimensions", omit_one_estimate)
        assert list(workers.ordered([(stream.sid, request, 1024, None)])) == [expected]
        assert len(charged) == 4
        assert [task.index for _, task in workers.multimodal_pool.submitted] == list(range(4))


@pytest.mark.parametrize("blocked", ["_split_text_run", "_split_finish_run"])
def test_decode_refills_across_streams_while_first_text_stage_is_blocked(
    tmp_path, monkeypatch, room_for_both_pools, blocked,
):
    stream, request, workers = _image_windows(tmp_path, monkeypatch, [1, 1, 1, 3, 1], depth=5)
    other = replace(stream, config=stream.config.model_copy(update={"stream_id": "other"}))
    workers.local[other.sid] = other
    workers.split_streams = frozenset(workers.local)
    jobs = []
    expected = []
    for index, occurrence in enumerate(request):
        owner = other if index == 3 else stream
        group = (occurrence._replace(stream_id=owner.sid),)
        jobs.append((owner.sid, group, 1024, None))
        expected.append(owner.probe(group, 1024))

    # A scheduling regression should fail promptly instead of hanging CI.
    class Gate(Future):
        def result(self, timeout=2):
            return super().result(timeout=timeout)

    gate = Gate()
    held = []
    text_submit = workers.pool.submit
    submit = workers.submit_local
    dispatched = []

    def hold_first(fn, *args):
        result = text_submit(fn, *args)
        if fn.__name__ == blocked and not held:
            held.append(result.result())
            return gate
        return result

    def release_after_refill(task):
        dispatched.append((task.occurrence, task.index))
        result = submit(task)
        if len(dispatched) == 7:
            gate.set_result(held[0])
        return result

    monkeypatch.setattr(workers.pool, "submit", hold_first)
    monkeypatch.setattr(workers, "submit_local", release_after_refill)
    with closing(workers):
        deliveries = workers.ordered(jobs)
        try:
            assert next(deliveries) == expected[0]
            assert gate.done()
            assert list(deliveries) == expected[1:]
        finally:
            deliveries.close()
        order = ((0, 0), (1, 0), (2, 0), (3, 0), (3, 2), (3, 1), (4, 0))
        assert dispatched == [(jobs[row][1][0], i) for row, i in order]
        assert workers.stats()["prefetch"] == {"depth": 5, "pending": 0, "peak_pending": 5}


@pytest.mark.parametrize("depth", [1, 2, 5])
def test_decode_prefetch_bounds_windows_and_global_image_slots(
    tmp_path, monkeypatch, room_for_both_pools, depth,
):
    stream, request, workers = _image_windows(tmp_path, monkeypatch, [1] * 7, depth=depth)
    active_counts = []
    wait = grain_workers.wait

    def record(active, **kwargs):
        active_counts.append(len(active))
        return wait(active, **kwargs)

    monkeypatch.setattr(grain_workers, "wait", record)
    with closing(workers):
        jobs = [(stream.sid, (occ,), 512, None) for occ in request]
        expected = [stream.probe((occ,), 512) for occ in request]
        assert list(workers.ordered(jobs)) == expected
        assert workers.worker_counts["multimodal"] == 2
        assert min(active_counts) > 0 and max(active_counts) == min(depth, 2)
        stats = workers.stats()
        assert stats["prefetch"] == {"depth": depth, "pending": 0, "peak_pending": depth}
        assert stats["budget"]["jobs_admitted"] == len(jobs)
        assert stats["tasks"]["decode"]["completed"] == len(jobs)
        assert stats["tasks"]["decode"]["in_flight"] == 0
        assert [task.occurrence for _, task in workers.multimodal_pool.submitted] == list(request)


def test_repeated_image_probe_rechecks_source_and_counts_only_worker_failures(
    tmp_path, monkeypatch, room_for_both_pools,
):
    stream, request, workers = _image_windows(tmp_path, monkeypatch, [1], depth=2)
    reads = []
    damaged = False
    take = stream.source.take

    def observed(indices, **kwargs):
        rows = take(indices, **kwargs)
        reads.append(tuple(indices))
        if damaged:
            rows[0].data["messages"][0]["blocks"][0]["source"]["data"] = b"broken jpeg"
        return rows

    with closing(workers):
        expected = stream.probe(request, 512)
        ref = _materialize_job(stream, request[0], 512)
        sealed = stream.materialize(ref, 512, pad_id=0, sealed=True)
        monkeypatch.setattr(stream.source, "take", observed)
        job = stream.sid, request, 512, None
        # Two outstanding probes can finish before either one is consumed.
        assert list(workers.ordered([job, job])) == [expected, expected]
        before = workers.stats()["cache"][stream.sid]
        assert reads == [(0,), (0,)]
        assert before["records"] == 1 and before["resident_bytes"] > 0
        damaged = True
        ((bad,),) = workers.ordered([job])
        assert bad.occurrence == request[0] and bad.reason == "invalid_image"
        stats = workers.stats()
        assert stats["tasks"]["decode"]["completed"] == 3
        assert stats["tasks"]["decode"]["failed"] == 0 and not stats["rejections"]
        assert stats["cache"][stream.sid]["resident_bytes"] == before["resident_bytes"]
        damaged = False
        (actual,) = workers.ordered([(stream.sid, ref, 512, 0)])
        assert reads == [(0,)] * 4 and actual[2] == sealed[2]
        cache = workers.stats()["cache"][stream.sid]
        assert cache["hits"] == 1 and cache["records"] == cache["resident_bytes"] == 0
        assert workers.stats()["tasks"]["decode"]["submitted"] == 3

        def fail_decode(local, task):
            raise RuntimeError("decode worker exited")

        monkeypatch.setattr(grain_workers, "_split_image_run", fail_decode)
        with pytest.raises(RuntimeError, match="decode worker exited"):
            list(workers.ordered([job]))
        stats = workers.stats()
        assert reads == [(0,)] * 5
        assert stats["rejections"] == {"RuntimeError: decode worker exited": 1}
        assert stats["tasks"]["decode"]["failed"] == 1
        assert stats["tasks"]["decode"]["in_flight"] == stats["prefetch"]["pending"] == 0


def test_workers_split_routes_image_decode_to_multimodal_pool(tmp_path, monkeypatch, room_for_both_pools):
    monkeypatch.setattr(grain_workers, "ProcessPoolExecutor", _SyncExecutor)
    monkeypatch.setattr(grain_workers, "processor_key", lambda tokenizer: "key")
    _SyncExecutor.instances.clear()
    tok = _inkling_tokenizer()
    config = _inkling_rows(tmp_path / "rows.parquet")
    source = IndexedSource.from_stream(config)
    stream = Stream(config, source, tok, "assets")
    local = {"mm": stream}
    monkeypatch.setattr(grain_workers, "_local", local, raising=False)
    workers_cfg = SimpleNamespace(
        num_workers=1,
        prefetch=2,
        max_bytes=1 << 30,
        max_pixels=64 << 20,
        pinned=(),
        multimodal_worker_cpu_ratio=1.0,
    )
    workers = Workers(local, workers_cfg, list(range(4)))
    try:
        assert workers.split_streams == frozenset({"mm"})
        assert set(workers.normal_cpus).isdisjoint(workers.multimodal_cpus)
        occs = tuple(Occurrence(source.digest, "mm", 0, i, i) for i in range(3))
        serial_probe = stream.probe(occs, 512)
        assert [probe.reason for probe in serial_probe] == [None, None, "invalid_image"]
        seen = []
        original_decode = grain_documents._decode

        def record_decode(raw, cfg, size=None):
            if _SyncExecutor.active is not None:
                seen.append(_SyncExecutor.active)
            return original_decode(raw, cfg, size)

        monkeypatch.setattr(grain_documents, "_decode", record_decode)
        jobs = [("mm", occs[:2], 512, None), ("mm", occs[2:], 512, None)]
        assert list(workers.ordered(jobs)) == [stream.probe(occs[:2], 512), stream.probe(occs[2:], 512)]
        result = list(workers.ordered([("mm", occs, 512, None)]))
        assert result == [serial_probe]
        normal_pool = next(p for p in _SyncExecutor.instances if p.initargs[1] == workers.normal_cpus)
        multimodal_pool = next(p for p in _SyncExecutor.instances if p.initargs[1] == workers.multimodal_cpus)
        assert normal_pool is not multimodal_pool
        assert normal_pool.submitted[0][0] == "_split_text_run"
        assert all(name in ("_split_text_run", "_split_finish_run") for name, _job in normal_pool.submitted)
        assert multimodal_pool.submitted and all(
            name == "_split_image_run" for name, _job in multimodal_pool.submitted
        )
        assert seen and all(pool is multimodal_pool for pool in seen)
        # Materialize path also matches the serial realization bit for bit.
        ref = _materialize_job(stream, occs[0], 512)
        serial = stream.materialize(ref, 512, pad_id=0, sealed=True)
        (actual,) = workers.ordered([("mm", ref, 512, 0)])
        expected_output, expected_labels, expected_seal = serial
        actual_output, actual_labels, actual_seal = actual
        assert actual_seal == expected_seal
        assert torch.equal(actual_labels, expected_labels)
        assert set(actual_output) == set(expected_output)
        for key in actual_output:
            value, expected_value = actual_output[key], expected_output[key]
            if torch.is_tensor(value):
                assert torch.equal(value, expected_value)
            else:
                assert value == expected_value
        blocked_serial = stream.materialize(ref, 512, pad_id=0, sealed=True, blocks=True)
        (blocked_actual,) = workers.ordered([("mm", ref, 512, 0, True)])
        blocked_output, blocked_labels, blocked_seal = blocked_actual
        expected_blocked_output, expected_blocked_labels, expected_blocked_seal = blocked_serial
        assert blocked_seal == expected_blocked_seal
        assert torch.equal(blocked_labels, expected_blocked_labels)
        assert set(blocked_output) == set(expected_blocked_output)
        assert "block_type_ids" in blocked_output
        for key in blocked_output:
            value, expected_value = blocked_output[key], expected_blocked_output[key]
            if torch.is_tensor(value):
                assert torch.equal(value, expected_value)
            else:
                assert value == expected_value
    finally:
        workers.close()
    assert all(pool.closed for pool in _SyncExecutor.instances)


def test_workers_unsplit_paths_keep_legacy_multimodal_pool(monkeypatch, room_for_both_pools):
    monkeypatch.setattr(grain_workers, "ProcessPoolExecutor", _SyncExecutor)
    monkeypatch.setattr(grain_workers, "processor_key", lambda tokenizer: "key")
    _SyncExecutor.instances.clear()
    interleaved = StreamConfig(
        local="fixture", stream_id="interleaved", tokenizer_name="qwen3_5", family="qwen3_5",
        data_type="text", pack_strategy="full_sample",
        resolution_policy=ResolutionPolicy(min_pixels=1024),
    )
    kimi = StreamConfig(
        local="fixture", stream_id="kimi", tokenizer_name="kimi_vl", family="kimi_vl",
        data_type="messages", pack_strategy="full_sample",
        resolution_policy=ResolutionPolicy(min_pixels=1024),
    )
    qwen_messages = StreamConfig(
        local="fixture", stream_id="qwen", tokenizer_name="qwen3_5", family="qwen3_5",
        data_type="messages", pack_strategy="full_sample",
        resolution_policy=ResolutionPolicy(min_pixels=1024),
    )
    # Structured interleaved rows split: their media and insertion points live
    # apart from the text segments.
    assert _is_split_stream(interleaved)
    assert not _is_split_stream(kimi)
    assert _is_split_stream(qwen_messages)
    assert grain_workers._stream_task_kinds(interleaved) == (
        grain_workers.TASK_TOKENIZE,
        grain_workers.TASK_DECODE,
    )
    assert grain_workers._stream_task_kinds(kimi) == (grain_workers.TASK_MULTIMODAL_LEGACY,)
    local = {
        "kimi": SimpleNamespace(config=kimi, tokenizer=None),
    }
    cfg = SimpleNamespace(
        num_workers=1, prefetch=1, max_bytes=1 << 30, max_pixels=64 << 20,
        pinned=(), multimodal_worker_cpu_ratio=1.0,
    )
    workers = Workers(local, cfg, list(range(4)))
    try:
        assert workers.split_streams == frozenset()
        assert workers.pool is workers.multimodal_pool
        (pool,) = _SyncExecutor.instances
        monkeypatch.setattr(grain_workers, "_run", lambda local, job: ("ran", job[0]))
        result = list(workers.ordered([("kimi", (0, 1), 1, None)]))
        assert result == [("ran", "kimi")]
        assert [job[0] for _name, job in pool.submitted] == ["kimi"]
    finally:
        workers.close()


def test_admission_rejects_before_image_decode(monkeypatch):
    config = _qwen_config("fixture")
    row = _rows()[0]
    stream = SimpleNamespace(
        config=config,
        source=SimpleNamespace(windows=lambda requests, max_bytes=None: [[row]]),
        tokenizer=None,
        check_config=lambda: None,
    )
    monkeypatch.setattr(grain_workers, "_local", {"stream": stream}, raising=False)
    monkeypatch.setattr(
        grain_documents,
        "_decode",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("decode before admission")),
    )
    occurrence = Occurrence(row.digest, config.resolve_stream_id(), 0, 0, row.index)
    # The parent reads the window once and charges the budget; an exhausted
    # budget is a fatal, step-level error.
    with pytest.raises(ValueError, match="budget"):
        grain_workers._prepare_split_windows(stream, ((occurrence,),), (1, 1), 512)


@pytest.mark.skipif(len(available_cpus()) < 2, reason="needs two CPUs for split domains")
def test_real_worker_pools_split_matches_serial(tmp_path, room_for_both_pools):
    tok = _inkling_tokenizer()
    config = _inkling_rows(tmp_path / "rows.parquet")
    source = IndexedSource.from_stream(config)
    stream = Stream(config, source, tok, "assets")
    occs = tuple(Occurrence(source.digest, "mm", 0, i, i) for i in range(3))
    serial_probe = stream.probe(occs, 512)
    workers_cfg = SimpleNamespace(
        num_workers=1,
        prefetch=2,
        max_bytes=1 << 30,
        max_pixels=64 << 20,
        pinned=(),
        multimodal_worker_cpu_ratio=1.0,
    )
    cpus = available_cpus()[:4]
    workers = Workers({"mm": stream}, workers_cfg, cpus)
    try:
        assert workers.split_streams == frozenset({"mm"})
        assert (workers.normal_cpus, workers.multimodal_cpus) != ((), ())
        assert set(workers.normal_cpus).isdisjoint(workers.multimodal_cpus)
        (actual_probe,) = workers.ordered([("mm", occs, 512, None)])
        assert actual_probe == serial_probe
        ref = _materialize_job(stream, occs[0], 512)
        serial = stream.materialize(ref, 512, pad_id=0, sealed=True)
        (actual,) = workers.ordered([("mm", ref, 512, 0)])
        expected_output, expected_labels, expected_seal = serial
        actual_output, actual_labels, actual_seal = actual
        assert actual_seal == expected_seal
        assert torch.equal(actual_labels, expected_labels)
        assert set(actual_output) == set(expected_output)
        for key in actual_output:
            value, expected_value = actual_output[key], expected_output[key]
            if torch.is_tensor(value):
                assert torch.equal(value, expected_value)
            else:
                assert value == expected_value
        blocked_serial = stream.materialize(ref, 512, pad_id=0, sealed=True, blocks=True)
        (blocked_actual,) = workers.ordered([("mm", ref, 512, 0, True)])
        blocked_output, blocked_labels, blocked_seal = blocked_actual
        expected_blocked_output, expected_blocked_labels, expected_blocked_seal = blocked_serial
        assert blocked_seal == expected_blocked_seal
        assert torch.equal(blocked_labels, expected_blocked_labels)
        assert set(blocked_output) == set(expected_blocked_output)
        for key in blocked_output:
            value, expected_value = blocked_output[key], expected_blocked_output[key]
            if torch.is_tensor(value):
                assert torch.equal(value, expected_value)
            else:
                assert value == expected_value
    finally:
        workers.close()


def test_error_wire_preserves_infrastructure_errors():
    from titaninfra.data.error_wire import pack_error, unpack_error
    from titaninfra.data.sft.capabilities import EmptyAssistantError

    permission = PermissionError("denied")
    permission.add_note("stage context")
    restored = unpack_error(pack_error(permission))
    assert type(restored) is PermissionError
    assert restored.args == permission.args
    assert list(getattr(restored, "__notes__", ())) == ["stage context"]

    empty = EmptyAssistantError("family", ["image"], "sample")
    rebuilt = unpack_error(pack_error(empty))
    assert type(rebuilt) is EmptyAssistantError
    assert rebuilt.family == "family" and rebuilt.skipped_block_types == ["image"]
    assert rebuilt.sample_repr == "sample"

class _TextTokenizer:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(ord, text))


def test_mixed_text_and_vlm_streams_route_tasks_by_kind(tmp_path, monkeypatch, room_for_both_pools):
    monkeypatch.setattr(grain_workers, "ProcessPoolExecutor", _SyncExecutor)
    monkeypatch.setattr(grain_workers, "processor_key", lambda tokenizer: "key")
    _SyncExecutor.instances.clear()
    tok = _inkling_tokenizer()

    vlm_cfg = _inkling_rows(tmp_path / "mm.parquet")
    vlm_source = IndexedSource.from_stream(vlm_cfg)
    vlm_stream = Stream(vlm_cfg, vlm_source, tok, "assets")

    text_path = tmp_path / "text.jsonl"
    text_path.write_text(json.dumps({"text": "q a"}) + "\n" + json.dumps({"text": "a q"}) + "\n")
    text_cfg = StreamConfig(
        local=str(text_path),
        stream_id="text",
        tokenizer_name="qwen3_5",
        family="qwen3_5",
        add_bos_eos=False,
        pack_strategy="no_pack",
    )
    text_source = IndexedSource.from_stream(text_cfg)
    text_stream = Stream(text_cfg, text_source, _TextTokenizer(), "assets")

    local = {"text": text_stream, "mm": vlm_stream}
    monkeypatch.setattr(grain_workers, "_local", local, raising=False)
    workers_cfg = SimpleNamespace(
        num_workers=1,
        prefetch=2,
        max_bytes=1 << 30,
        max_pixels=64 << 20,
        pinned=(),
        multimodal_worker_cpu_ratio=1.0,
    )
    assert grain_workers._stream_task_kinds(text_cfg) == (grain_workers.TASK_TOKENIZE,)
    assert grain_workers._stream_task_kinds(vlm_cfg) == (
        grain_workers.TASK_TOKENIZE,
        grain_workers.TASK_DECODE,
    )
    workers = Workers(local, workers_cfg, list(range(8)))
    try:
        assert workers.normal_cpus and workers.multimodal_cpus
        assert set(workers.normal_cpus).isdisjoint(workers.multimodal_cpus)
        assert workers._pool_for(grain_workers.TASK_TOKENIZE) is workers.pool
        assert workers._pool_for(grain_workers.TASK_DECODE) is workers.multimodal_pool
        assert workers._pool_for(grain_workers.TASK_MULTIMODAL_LEGACY) is workers.multimodal_pool
        with pytest.raises(ValueError, match="unknown CPU task kind"):
            workers._pool_for("bogus")

        text_occ = Occurrence(text_source.digest, "text", 0, 0, 0)
        vlm_occs = tuple(Occurrence(vlm_source.digest, "mm", 0, i, i) for i in range(2))
        text_job = ("text", (text_occ,), 512, None)
        vlm_job = ("mm", vlm_occs, 512, None)
        expected_text = text_stream.probe((text_occ,), 512)
        expected_vlm = vlm_stream.probe(vlm_occs, 512)

        decode_pool = workers.multimodal_pool
        decode_pools = []
        original_decode = grain_documents._decode

        def record_decode(raw, cfg, size=None):
            if _SyncExecutor.active is not None:
                decode_pools.append(_SyncExecutor.active)
            return original_decode(raw, cfg, size)

        monkeypatch.setattr(grain_documents, "_decode", record_decode)
        result = list(workers.ordered([text_job, vlm_job]))
        assert result == [expected_text, expected_vlm]
        assert decode_pools and all(pool is decode_pool for pool in decode_pools)

        normal_pool = next(p for p in _SyncExecutor.instances if p.initargs[1] == workers.normal_cpus)
        multimodal_pool = next(p for p in _SyncExecutor.instances if p.initargs[1] == workers.multimodal_cpus)
        assert normal_pool is not multimodal_pool
        text_tasks = [(name, job[0]) for name, job in normal_pool.submitted]
        decode_tasks = [(name, task.occurrence.stream_id) for name, task in multimodal_pool.submitted]
        assert ("_run", "text") in text_tasks
        assert ("_split_text_run", "mm") in text_tasks
        assert ("_split_finish_run", "mm") in text_tasks
        assert decode_tasks == [("_split_image_run", "mm")]
        assert all(sid == "mm" for _name, sid in decode_tasks)
    finally:
        workers.close()
    assert all(pool.closed for pool in _SyncExecutor.instances)

def test_workers_dispatch_by_task_kind_not_by_stream(monkeypatch, room_for_both_pools):
    monkeypatch.setattr(grain_workers, "ProcessPoolExecutor", _SyncExecutor)
    monkeypatch.setattr(grain_workers, "processor_key", lambda tokenizer: "key")
    _SyncExecutor.instances.clear()
    text_cfg = SimpleNamespace(resolution_policy=None)
    vlm_cfg = SimpleNamespace(
        resolution_policy=object(),
        data_type="messages",
        family="qwen3_5",
        pack_strategy=SimpleNamespace(value="full_sample"),
    )
    reads = []

    class _Source:
        def windows(self, requests, max_bytes=None):
            reads.append((requests, max_bytes))
            return ([], [], 0, 0)

    local = {
        "text": SimpleNamespace(config=text_cfg, tokenizer=None, source=_Source()),
        "mm": SimpleNamespace(config=vlm_cfg, tokenizer=None, source=_Source()),
    }
    def _run(local, job):
        return ("tokenize", job[0])

    def _split_text_run(local, job, windows):
        return ("text_side", job[0])

    def _split_finish_run(local, job, text_result, image_result):
        return ("join", text_result, image_result)

    for name, fn in {
        "_run": _run,
        "_split_text_run": _split_text_run,
        "_split_finish_run": _split_finish_run,
    }.items():
        monkeypatch.setattr(grain_workers, name, fn)
    cfg = SimpleNamespace(
        num_workers=1,
        prefetch=2,
        max_bytes=1 << 20,
        max_pixels=1 << 20,
        pinned=(),
        multimodal_worker_cpu_ratio=1.0,
    )
    workers = Workers(local, cfg, list(range(8)))
    try:
        assert workers.split_enabled
        assert workers._pool_for(grain_workers.TASK_TOKENIZE) is workers.pool
        assert workers._pool_for(grain_workers.TASK_DECODE) is workers.multimodal_pool
        results = list(
            workers.ordered(
                [
                    ("text", (), 1, None),
                    ("mm", (), 1, None),
                ]
            )
        )
        assert results == [
            ("tokenize", "text"),
            ("join", ("text_side", "mm"), [[]]),
        ]
        # The parent reads the multimodal window once; both stages share it.
        assert len(reads) == 1, reads
        normal_pool = next(p for p in _SyncExecutor.instances if p.initargs[1] == workers.normal_cpus)
        multimodal_pool = next(p for p in _SyncExecutor.instances if p.initargs[1] == workers.multimodal_cpus)
        assert [name for name, _job in normal_pool.submitted] == [
            "_run",
            "_split_text_run",
            "_split_finish_run",
        ]
        assert [job[0] for _name, job in normal_pool.submitted] == ["text", "mm", "mm"]
        assert multimodal_pool.submitted == []  # Empty windows have no image task.
    finally:
        workers.close()
    assert all(pool.closed for pool in _SyncExecutor.instances)


def _encoded_media_row():
    """A row whose message carries an encoded medium this family cannot decode."""
    return RawRow(
        "snap",
        0,
        {
            "id": "encoded-media",
            "messages": [
                {
                    "role": "user",
                    "blocks": [
                        {"type": "text", "text": "q"},
                        {"type": "image", "image_base64": "AAAA"},
                    ],
                },
                {"role": "assistant", "blocks": [{"type": "text", "text": "a"}]},
            ],
        },
    )


def test_encoded_media_rejects_one_sample_without_aborting_the_step():
    """A sample-level admission problem must not kill the whole step.

    The serial path turns an unsupported encoded medium into a per-sample
    reason and keeps processing the remaining samples; the split path must
    behave the same way.
    """
    config = _qwen_config("fixture")
    row = _encoded_media_row()
    good = _rows()[1]
    stream = SimpleNamespace(
        config=config,
        source=SimpleNamespace(windows=lambda requests, max_bytes=None: ([row, good], [], 0, 0)),
        tokenizer=_vision_tokenizer(),
        check_config=lambda: None,
    )
    occurrence = Occurrence(row.digest, config.resolve_stream_id(), 0, 0, row.index)
    good_occurrence = Occurrence(good.digest, config.resolve_stream_id(), 0, 1, good.index)

    windows = grain_workers._prepare_split_windows(stream, ((occurrence, good_occurrence),), (1 << 20, 1 << 20), 512)
    assert len(windows) == 1
    _occs, rows, _epoch, _start, rejected = windows[0]
    assert len(rows) == 2
    # The unsupported medium is rejected per sample; the other row is kept.
    assert rejected.get(row.index) == "unsupported encoded message media"
    assert good.index not in rejected

    job = ("stream", (occurrence, good_occurrence), 512, None, (1, 1), (1 << 20, 1 << 20))
    text_results = grain_workers._split_text_run({"stream": stream}, job, windows)
    image_results = _window_images({"stream": stream}, job, windows)
    outcomes = grain_documents.split_finish_window(
        config, _vision_tokenizer(), [(occurrence, good_occurrence)], text_results, image_results, 512
    )
    reasons = [o.reason for o in outcomes[0]]
    assert reasons[0] == "unsupported encoded message media"
    assert reasons[1] is None


def test_split_reads_each_window_once_for_both_stages():
    """The parent reads the window once; both stages share the rows."""
    config = _qwen_config("fixture")
    row = _rows()[0]
    reads = []

    class _Source:
        def windows(self, requests, max_bytes=None):
            reads.append(requests)
            return ([row], [], 0, 0)

    stream = SimpleNamespace(
        config=config,
        source=_Source(),
        tokenizer=_vision_tokenizer(),
        check_config=lambda: None,
    )
    occurrence = Occurrence(row.digest, config.resolve_stream_id(), 0, 0, row.index)
    job = ("stream", (occurrence,), 512, None, (1, 1), (1 << 20, 1 << 20))
    windows = grain_workers._prepare_split_windows(stream, ((occurrence,),), (1 << 20, 1 << 20), 512)
    grain_workers._split_text_run({"stream": stream}, job, windows)
    _window_images({"stream": stream}, job, windows)
    assert len(reads) == 1, reads


def _interleaved_config():
    """A structured interleaved stream: text segments, media and insert points."""
    from titaninfra.config import ResolutionPolicy, StreamConfig

    return StreamConfig(
        local="fixture",
        data_type="text",
        tokenizer_name="qwen3_5",
        family="qwen3_5",
        pack_strategy="full_sample",
        resolution_policy=ResolutionPolicy(min_pixels=1),
        add_bos_eos=False,
    )


def _interleaved_rows():
    from titaninfra.data.grain_sources import RawRow

    return [
        RawRow(
            "snap",
            0,
            {
                "id": "il-0",
                "text_segments": ["q", "a"],
                "images": [_jpeg("red")],
                "image_positions": [1],
            },
        )
    ]


def test_interleaved_split_matches_serial_bitwise():
    """Structured interleaved rows split into text and image sides.

    The text segments, the media bytes and the insertion points are stored
    apart, so the text side does not wait for the decoded images. The merged
    result must equal the serial path bit for bit.
    """
    from titaninfra.data.grain_documents import (
        split_interleaved_finish,
        split_interleaved_image_row,
        split_interleaved_text_row,
    )

    config = _interleaved_config()
    tok = _vision_tokenizer()
    rows = _interleaved_rows()
    seq_len = 512

    serial = process_window(rows, config, tok, seq_len=seq_len, epoch=0, start_ordinal=0)
    occurrence = Occurrence(rows[0].digest, config.resolve_stream_id(), 0, 0, rows[0].index)

    text_result = split_interleaved_text_row(rows[0], occurrence, config)
    image_result = split_interleaved_image_row(rows[0], occurrence, config)
    assert text_result.error is None and text_result.segments == ["q", "a"]
    assert text_result.positions == [1]
    assert image_result.error is None and image_result.decoded

    merged = split_interleaved_finish(
        config, tok, occurrence, text_result.business_id, text_result, image_result
    )
    _assert_outcome_equal(merged, serial[0])
