"""Bounded SFT document reuse at the real probe and materialization boundary."""

import json
import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from titaninfra.config import StreamConfig
from titaninfra.data import grain_documents, grain_workers
from titaninfra.data.cpu_affinity import available_cpus
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_packing import Span, Stream
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.data.grain_workers import Workers
from titaninfra.engine.grain import Processor

WIDTH = 192
ASSETS = Path(__file__).parent / "fixtures/tokenizers/qwen3"


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
    source = tmp_path / "chat.jsonl"
    with source.open("w") as f:
        for index, count in enumerate((1, 1, 1, WIDTH * 2, WIDTH // 2)):
            messages = [
                dict(role="user", blocks=[dict(type="text", text=f"question {index}")]),
                dict(role="assistant", blocks=[dict(type="text", text=" answer" * count)], weight=0.5),
            ]
            f.write(json.dumps(dict(id=index, messages=messages)) + "\n")
    config = StreamConfig(
        local=str(source),
        stream_id="sft",
        data_type="messages",
        tokenizer_name="qwen3",
        family="qwen3",
        sft_mask_mode="manual",
        pack_strategy="full_sample",
        repeat=2,
    )
    return Stream(config, IndexedSource.from_stream(config), Processor(str(ASSETS), True)(), "verified-assets")


def _workers(stream, workers=0, **kwargs):
    cfg = GrainLoader.Config(
        streams=[stream.config],
        processors=[Processor(str(ASSETS), True)],
        asset_files=[(str(ASSETS / "tokenizer.json"),)],
        label_vocab_size=152064,
        num_workers=workers,
        **kwargs,
    )
    return closing(Workers({stream.sid: stream}, cfg, available_cpus()[:1]))


def _probe(pool, stream, indices=(0,), *, epoch=0, start=0, width=WIDTH):
    req = tuple(Occurrence(stream.source.digest, stream.sid, epoch, start + i, j) for i, j in enumerate(indices))
    (probes,) = pool.ordered([(stream.sid, req, width, None)])
    return probes


def _worker_thread_masks():
    """Observe the actual pool after tokenization, including native helpers."""
    masks = []
    for tid in Path("/proc/self/task").iterdir():
        try:
            masks.append(os.sched_getaffinity(int(tid.name)))
        except ProcessLookupError:
            continue
    return masks


@pytest.mark.parametrize("workers", [0, 1])
def test_residency_rebinds_draws_and_keeps_native_packing(chat, workers):
    with _workers(chat, workers) as pool:
        first = _probe(pool, chat, (0, 1), epoch=0)
        second = _probe(pool, chat, (1, 0), epoch=2, start=9)
        assert first[0].digest != second[1].digest
        assert second == chat.probe(tuple(item.occurrence for item in second), WIDTH)
        spans = tuple(Span(item.occurrence, item.digest, 0, item.length) for item in second)
        ref = chat.reference(2, spans, WIDTH, sum(d.labels for d in second) - second[0].first, 0)
        for blocks in (False, True):
            (actual,) = pool.ordered([(chat.sid, ref, WIDTH, 0, blocks)])
            expected = chat.materialize(ref, WIDTH, pad_id=0, sealed=True, blocks=blocks)
            assert expected[2] == actual[2]
            assert torch.equal(expected[1], actual[1])
            assert expected[0].keys() == actual[0].keys()
            assert all(torch.equal(value, actual[0][key]) for key, value in expected[0].items())
            assert (actual[0]["loss_weights"] == 0.5).any()
            assert (actual[0]["positions"] == 0).sum() == 2
        stats = pool.stats()["budget"]
        assert stats["cache_misses"] == 2 and stats["cache_hits"] == 4
        assert 0 < stats["cache_resident_bytes"] <= stats["cache_capacity_bytes"]
        if workers and hasattr(os, "sched_getaffinity") and Path("/proc/self/task").exists():
            masks = pool.pool.submit(_worker_thread_masks).result(timeout=30)
            assert masks and all(mask == set(pool.normal_cpus) for mask in masks)
            coverage = pool.stats()["pools"]["tokenize"]
            assert coverage["started_workers"] == 1
            assert coverage["observed_threads"] == coverage["verified_threads"] >= 1
    assert pool.stats()["budget"]["cache_resident_bytes"] == 0


def test_eviction_skips_oversized_and_rejected_rows(chat, monkeypatch):
    encoded = []
    native = grain_documents._document

    def count(data, *args, **kwargs):
        encoded.append(data["id"])
        return native(data, *args, **kwargs)

    with _workers(chat) as calibration:
        _probe(calibration, chat, (0, 1))
        capacity = calibration.stats()["budget"]["cache_resident_bytes"]
    monkeypatch.setattr(grain_workers, "_record_capacity", lambda *_: capacity)
    monkeypatch.setattr(grain_documents, "_document", count)
    with _workers(chat) as pool:
        _probe(pool, chat, (0, 1))
        _probe(pool, chat, (0, 2, 0))  # Refresh row zero. Only one should leave.
        assert encoded == [0, 1, 2]
        assert pool.stats()["budget"]["cache_evictions"] == 1
        status = pool.stats()["cache"][chat.sid]
        assert (status["coverage"], status["reason"]) == ("partial", "evicted")
        _probe(pool, chat, (1,))
        assert encoded == [0, 1, 2, 1]
        for _ in range(2):
            (rejected,) = _probe(pool, chat, (3,))
            assert rejected.reason == "overlength"
        assert encoded[-2:] == [3, 3]
    monkeypatch.setattr(grain_workers, "_record_capacity", lambda *_: capacity // 2)
    with _workers(chat) as pool:
        for _ in range(2):
            (oversized,) = _probe(pool, chat, (4,))
            assert oversized.reason is None
        assert encoded[-2:] == [4, 4]
        assert pool.stats()["budget"]["cache_resident_bytes"] == 0
        status = pool.stats()["cache"][chat.sid]
        assert (status["coverage"], status["reason"]) == ("none", "entry_too_large")


def test_warm_reads_revalidate_template_tokenizer_and_width(chat):
    with _workers(chat) as pool:
        _probe(pool, chat)
        _probe(pool, chat)
        assert pool.stats()["budget"]["cache_hits"] == 1
        chat.tokenizer.chat_template = "{{ messages }}"
        _probe(pool, chat)
        chat.tokenizer.add_tokens(["question 0"])
        current = _probe(pool, chat)
        assert current == chat.probe((current[0].occurrence,), WIDTH)
        assert _probe(pool, chat, width=4)[0].reason == "overlength"
        assert pool.stats()["budget"]["cache_misses"] == 4


@pytest.mark.parametrize("fault", ["source", "recipe", "decoded", "raw", "ordinal"])
def test_hits_keep_native_failure_checks(chat, fault):
    with _workers(chat) as pool:
        (item,) = _probe(pool, chat)
        req = (item.occurrence,)
        if fault == "source":
            source = Path(chat.config.local)
            source.write_bytes(source.read_bytes().replace(b"question 0", b"question 9"))
            error = "drift"
        elif fault == "recipe":
            chat.config.max_turns = 1
            error = "stream config drift"
        elif fault == "ordinal":
            req += (item.occurrence._replace(ordinal=9),)
            error = "native occurrence drift"
        else:
            first_raw = len(Path(chat.config.local).read_bytes().splitlines(keepends=True)[0])
            pool.max_bytes = WIDTH * 64 + 256 + (first_raw if fault == "decoded" else 1)
            error = "raw bytes or pixels budget" if fault == "decoded" else "raw JSONL bytes budget"
        with pytest.raises(ValueError, match=error):
            list(pool.ordered([(chat.sid, req, WIDTH, None)]))


def test_one_pass_alignment_and_pressure_use_native_reader(chat, monkeypatch):
    for changes, reason in (
        ({"repeat": 1}, "single_pass"),
        ({"repeat": 0.5}, "single_pass"),
        ({"repeat": None, "choose": 3}, "single_pass"),
        ({"validate_template_alignment": True}, "requires_live_processing"),
    ):
        stream = replace(chat, config=chat.config.model_copy(update=changes))
        with _workers(stream) as pool:
            assert pool.stats()["budget"]["cache_capacity_bytes"] == 0
            assert pool.stats()["cache"][stream.sid]["reason"] == reason
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1)
    with _workers(chat) as pool:
        assert _probe(pool, chat) == _probe(pool, chat)
        assert pool.stats()["budget"]["cache_capacity_bytes"] == 0


def test_host_budget_partitions_capacity_and_reserves_inflight_memory(chat, monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "2")
    room = 1 << 40
    with _workers(chat, prefetch=3, device_memory_budget=4096) as first:
        reserve = 3 * first.max_bytes + 8192 + grain_workers._INLINE_TEXT_BYTES
        cap = first.stats()["budget"]["cache_capacity_bytes"]
        assert cap == (room // 4 - reserve) // 4 > 8 << 20
        with _workers(chat, prefetch=3, device_memory_budget=4096) as second:
            a = first.stats()["budget"]["cache_capacity_bytes"]
            b = second.stats()["budget"]["cache_capacity_bytes"]
            assert a == b == (room // 4 - 2 * reserve) // 8
            assert 4 * (a + b) <= room // 4
        assert first.stats()["budget"]["cache_capacity_bytes"] == cap
        _probe(first, chat, (0, 1, 2))
        assert first.stats()["budget"]["cache_records"] == 1  # only slot two belongs to this rank
        monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: reserve * 4)
        first._last_budget_check = 0
        _probe(first, chat, (2,))
        budget = first.stats()["budget"]
        assert budget["cache_capacity_bytes"] == budget["cache_resident_bytes"] == 0
        assert budget["cache_evictions"] == 1
    monkeypatch.setenv("LOCAL_RANK", "4")
    assert grain_workers._host_partition() == (0, 0)


@pytest.mark.parametrize("num_workers", [0, 1])
def test_idle_reader_reports_excess_then_any_job_trims_all_its_streams(chat, monkeypatch, num_workers):
    other = replace(chat, config=chat.config.model_copy(update={"stream_id": "other"}))
    streams = {stream.sid: stream for stream in (chat, other)}
    cfg = GrainLoader.Config(
        streams=[stream.config for stream in streams.values()],
        processors=[Processor(str(ASSETS), True)] * 2,
        asset_files=[(str(ASSETS / "tokenizer.json"),)] * 2,
        label_vocab_size=152064,
        num_workers=num_workers,
    )
    with closing(Workers(streams, cfg, available_cpus()[:1])) as pool:
        for stream in streams.values():
            gold = _probe(pool, stream, (0, 1))
            assert _probe(pool, stream, (0, 1)) == gold
        before = pool.stats()
        assert all(row["records"] == row["hits"] == 2 for row in before["cache"].values())
        monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 0)
        # Opening a second reader changes the allowance without scheduling
        # any work on the first one. Its bytes are still live.
        with _workers(chat):
            idle = pool.stats()
            assert idle["budget"]["cache_capacity_bytes"] == 0
            assert idle["budget"]["cache_pending_eviction_bytes"] == before["budget"]["cache_resident_bytes"] > 0
            for sid, row in idle["cache"].items():
                assert row["records"] == 2 and row["evictions"] == 0
                assert row["pending_eviction_bytes"] == row["resident_bytes"] == before["cache"][sid]["resident_bytes"]
                assert row["coverage"] == "partial" and row["reason"] == "pending_eviction"

            # Only A is requested again. B must release its share too.
            (current,) = _probe(pool, chat)
            assert (current,) == chat.probe((current.occurrence,), WIDTH)
            trimmed = pool.stats()
            assert trimmed["budget"]["cache_pending_eviction_bytes"] == trimmed["budget"]["cache_resident_bytes"] == 0
            for row in trimmed["cache"].values():
                assert row["records"] == row["resident_bytes"] == row["pending_eviction_bytes"] == 0
                assert row["evictions"] == 2 and row["hits"] == 2
                assert row["coverage"] == "none" and row["reason"] == "no_headroom"


@pytest.mark.parametrize("legacy", [False, True])
def test_container_and_parent_slice_limits(tmp_path, legacy):
    root = tmp_path / "cgroup"
    membership = tmp_path / "self"
    if legacy:
        mount = root / "memory"
        membership.write_text("7:cpu:/other\n5:memory:/jobs/worker\n")
        limit, used = "memory.limit_in_bytes", "memory.usage_in_bytes"
    else:
        mount = root
        membership.write_text("0::/jobs/worker\n")
        limit, used = "memory.max", "memory.current"
    parent = mount / "jobs"
    child = parent / "worker"
    child.mkdir(parents=True)
    (parent / limit).write_text("5000")
    (parent / used).write_text("4900")
    (child / limit).write_text("1000")
    (child / used).write_text("100")
    assert grain_workers._available_host_bytes(root, membership) == 100
    (child / used).write_text("990")
    assert grain_workers._available_host_bytes(root, membership) == 10
    (child / used).unlink()
    assert grain_workers._available_host_bytes(root, membership) == 0


@pytest.mark.parametrize("legacy", [False, True], ids=["v2", "v1"])
def test_cgroup_clean_file_allowance_is_bounded_at_every_level(tmp_path, monkeypatch, legacy):
    from types import SimpleNamespace

    import psutil

    host = SimpleNamespace(available=197 << 30)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: host)
    root = tmp_path / "cgroup"
    membership = tmp_path / "self"
    if legacy:
        membership.write_text("5:memory:/jobs/worker\n")
        parent = root / "memory/jobs"
        limit, used = "memory.limit_in_bytes", "memory.usage_in_bytes"
        keys = ("total_inactive_file", "total_cache", "total_shmem", "total_dirty", "total_writeback")
    else:
        membership.write_text("0::/jobs/worker\n")
        parent = root / "jobs"
        limit, used = "memory.max", "memory.current"
        keys = ("inactive_file", "file", "shmem", "file_dirty", "file_writeback")
    child = parent / "worker"
    child.mkdir(parents=True)

    def write_group(group, maximum, usage, counters, *, omit=None):
        (group / limit).write_text(str(maximum << 30))
        (group / used).write_text(str(usage << 30))
        rows = [f"{key} {value << 30}\n" for key, value in zip(keys, counters, strict=True) if key != omit]
        if legacy:
            # Local counters must not be mixed with the hierarchical totals.
            rows.extend(("cache 0\n", "dirty 0\n", "writeback 0\n"))
        (group / "memory.stat").write_text("".join(rows))

    def check(expected):
        assert grain_workers._available_host_bytes(root, membership) == expected << 30

    # All figures are GiB. The first case is limited by inactive file pages,
    # the second by non-shmem file pages, the third by the sampled usage.
    write_group(child, 1600, 1542, (135, 1537, 1396, 3, 2))
    check(188)
    write_group(child, 1600, 1542, (135, 1501, 1396, 3, 2))
    check(158)
    write_group(child, 175, 90, (160, 168, 0, 2, 3))
    check(170)
    write_group(child, 1600, 1542, (135, 1501, 1396, 102, 5))
    check(58)
    write_group(child, 1600, 1542, (135, 1396, 1396, 0, 0))
    check(58)

    stats = (135, 1537, 1396, 3, 2)
    for omit in keys:
        write_group(child, 1600, 1542, stats, omit=omit)
        check(58)
    write_group(child, 1600, 1599, stats)
    check(4)
    write_group(child, 1600, 1600, stats)
    check(0)

    write_group(child, 1600, 1542, stats)
    write_group(parent, 2000, 1900, (61, 1560, 1490, 4, 2))
    check(155)
    host.available = 120 << 30
    check(120)
    (parent / "memory.stat").unlink()
    check(100)


@pytest.mark.parametrize("kind", ["text", "messages"])
@pytest.mark.parametrize("available", [0, 1 << 40])
def test_repeated_records_with_and_without_headroom(chat, tmp_path, monkeypatch, kind, available):
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: available)
    if kind == "text":
        source = tmp_path / "text.jsonl"
        source.write_text("".join(json.dumps(dict(text=f"test {i}", id=i)) + "\n" for i in range(3)))
        cfg = StreamConfig(
            local=str(source),
            stream_id="plain",
            tokenizer_name="qwen3",
            add_bos_eos=False,
            repeat=2,
            pack_strategy="full_sample",
        )
        tok = Processor(str(ASSETS), False, add_bos_eos=False)()
        stream = Stream(cfg, IndexedSource.from_stream(cfg), tok, "text")
    else:
        stream = chat
    with _workers(stream, window=2) as pool:
        first = _probe(pool, stream, (0, 1, 2))
        second = _probe(pool, stream, (2, 1, 0), epoch=1)
        assert [d.labels for d in first] == [d.labels for d in reversed(second)]
        assert second == stream.probe(tuple(d.occurrence for d in second), WIDTH)
        stats = pool.stats()["cache"][stream.sid]
        assert "requested" not in stats and "effective" not in stats
        if not available:
            assert (stats["coverage"], stats["reason"]) == ("none", "no_headroom")
            assert stats["records"] == stats["hits"] == stats["resident_bytes"] == 0
        else:
            assert stats["coverage"] == ("full" if kind == "text" else "partial")
            assert stats["records"] == stats["hits"] == 3
            assert stats["evictions"] == 0


@pytest.mark.parametrize("num_workers", [0, 1])
def test_mixed_reuse_and_coverage_share_one_pool(chat, tmp_path, num_workers):
    streams = {}
    for sid in ("math", "coding", "dialogue", "once"):
        path = tmp_path / f"{sid}.jsonl"
        with path.open("w") as f:
            for index in range(4 if sid == "dialogue" else 3):
                messages = [
                    dict(role="user", blocks=[dict(type="text", text=f"{sid} question {index}")]),
                    dict(role="assistant", blocks=[dict(type="text", text=f"{sid} answer {index}")], weight=0.5),
                ]
                f.write(json.dumps(dict(id=index, messages=messages)) + "\n")
        cfg = chat.config.model_copy(update=dict(local=str(path), stream_id=sid, repeat=1 if sid == "once" else 2))
        streams[sid] = Stream(cfg, IndexedSource.from_stream(cfg), chat.tokenizer, chat.assets)
    cfg = GrainLoader.Config(
        streams=[stream.config for stream in streams.values()],
        processors=[Processor(str(ASSETS), True)] * 4,
        asset_files=[(str(ASSETS / "tokenizer.json"),)] * 4,
        label_vocab_size=152064,
        num_workers=num_workers,
        window=2,
    )
    with closing(Workers(streams, cfg, available_cpus()[:1])) as pool:
        for epoch, order in enumerate(((0, 1, 2), (2, 1, 0))):
            for ordinal, index in enumerate(order):
                # The same source index and business ID refer to different text in every stream.
                probes = [
                    (sid, (Occurrence(stream.source.digest, sid, epoch, ordinal, index),), WIDTH, None)
                    for sid, stream in streams.items()
                ]
                jobs = []
                for job, (probe,) in zip(probes, pool.ordered(probes), strict=True):
                    sid, req, *_ = job
                    assert (probe,) == streams[sid].probe(req, WIDTH)
                    span = Span(probe.occurrence, probe.digest, 0, probe.length)
                    ref = streams[sid].reference(ordinal, (span,), WIDTH, probe.labels - probe.first, 0)
                    jobs.append((sid, ref, WIDTH, 0, False))
                for job, (features, labels, seal) in zip(jobs, pool.ordered(jobs), strict=True):
                    sid, ref, *_ = job
                    gold, expected, stamp = streams[sid].materialize(ref, WIDTH, pad_id=0, sealed=True)
                    assert seal == stamp and torch.equal(labels, expected)
                    assert features.keys() == gold.keys()
                    assert all(torch.equal(features[key], value) for key, value in gold.items())
                    assert (features["loss_weights"] == 0.5).any()

            stats = pool.stats()
            cache, budget = stats["cache"], stats["budget"]
            assert set(cache) == set(streams)
            for key in ("hits", "misses", "evictions", "records", "resident_bytes", "capacity_bytes"):
                assert sum(row[key] for row in cache.values()) == budget["cache_" + key]
            assert 0 < budget["cache_resident_bytes"] <= budget["cache_capacity_bytes"] <= (1 << 40) // 4
            for sid in ("math", "coding", "dialogue"):
                row = cache[sid]
                assert 0 < row["resident_bytes"] <= row["capacity_bytes"] == budget["cache_capacity_bytes"] // 3
                assert row["hits"] + row["misses"] == (epoch + 1) * 6
                assert row["coverage"] == ("partial" if sid == "dialogue" else "full")
                assert row["records"] == 3 and row["evictions"] == 0 and row["hits"] == (3, 9)[epoch]
            streamed = cache["once"]
            assert streamed["coverage"] == "none" and streamed["reason"] == "single_pass"
            assert streamed["hits"] == streamed["evictions"] == 0
            assert streamed["records"] == streamed["resident_bytes"] == streamed["capacity_bytes"] == 0


def test_no_pack_probe_handoff_is_consumed_once_without_headroom(tmp_path, monkeypatch):
    from tests.test_grain_inline_reuse import _config, _deliver, _loader, _observe, _ref

    cfg = _config(tmp_path / "records")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 0)
    with _loader(cfg) as loader:
        reads, encoded = _observe(monkeypatch)
        ref = _ref(loader)
        _deliver(loader, ref)
        assert reads == encoded == [0]
        _deliver(loader, ref)
        assert reads == encoded == [0, 0]
        assert loader.worker_stats["cache"]["x"]["records"] == 0


def test_mixed_process_pool_limits_record_ownership_and_skips_single_pass(chat, tmp_path):
    cpus = available_cpus()[:2]
    path = tmp_path / "plain.jsonl"
    path.write_text('{"text":"one two three"}\n{"text":"four five six"}\n')
    plain = StreamConfig(local=str(path), stream_id="plain", tokenizer_name="qwen3", add_bos_eos=False, repeat=4)
    tok = Processor(str(ASSETS), False, add_bos_eos=False)
    text = Stream(plain, IndexedSource.from_stream(plain), tok(), "plain")
    streamed = replace(chat, config=chat.config.model_copy(update={"repeat": 1}))
    cfg = GrainLoader.Config(
        streams=[plain, streamed.config],
        processors=[tok, Processor(str(ASSETS), True)],
        asset_files=[(str(ASSETS / "tokenizer.json"),)] * 2,
        label_vocab_size=152064,
        num_workers=len(cpus),
    )
    with closing(Workers({text.sid: text, streamed.sid: streamed}, cfg, cpus)) as pool:
        # Every job contains both indices. Irrespective of which worker
        # receives each job, each index can live in only one process.
        for epoch in range(4):
            for stream in (text, streamed):
                actual = _probe(pool, stream, (0, 1), epoch=epoch)
                assert actual == stream.probe(tuple(d.occurrence for d in actual), WIDTH)
        stats = pool.stats()["cache"]
        assert 0 < stats[text.sid]["records"] <= 2
        assert stats[text.sid]["hits"] >= 2
        assert stats[streamed.sid]["records"] == stats[streamed.sid]["hits"] == 0


def test_waits_for_observed_text_reuse_and_ignores_unverified_wrappers(tmp_path, monkeypatch):
    from titaninfra.engine.grain import Text

    class AugmentingText(Text):
        def encode(self, text, *, add_bos, add_eos):
            return super().encode(text[::-1], add_bos=add_bos, add_eos=add_eos)

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
    path = tmp_path / "plain.jsonl"
    path.write_text('{"text":"one two three"}\n')
    cfg = StreamConfig(local=str(path), stream_id="plain", tokenizer_name="qwen3", add_bos_eos=False)
    hf = Processor(str(ASSETS), True)()
    text = Stream(cfg, IndexedSource.from_stream(cfg), Text(hf), "plain")
    with _workers(text) as pool:
        _probe(pool, text)
        assert pool.stats()["budget"]["cache_records"] == 0
        _probe(pool, text, epoch=1)
        _probe(pool, text, epoch=2)
        assert pool.stats()["budget"]["cache_hits"] == 1
    wrapper = replace(text, tokenizer=AugmentingText(hf))
    with _workers(wrapper) as pool:
        assert pool.stats()["cache"]["plain"]["reason"] == "unsupported_encoder"
