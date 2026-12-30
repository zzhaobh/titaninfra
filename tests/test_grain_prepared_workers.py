"""Offline Grain delivery through the real CPU workers and live bindings."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from tests.data.test_split_decode import _window_images
from tests.test_grain_cache_mutation import _encoder
from tests.test_grain_cache_mutation import plain as plain
from tests.test_grain_prepared_rows import _stream
from tests.test_grain_record_workers import _config as image_config
from tests.test_grain_record_workers import _png
from tests.test_grain_worker_residency import ASSETS, WIDTH, _probe, _workers
from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data import grain_documents, grain_prepare, grain_workers
from titaninfra.data.cpu_affinity import available_cpus
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_packing import Span
from titaninfra.data.grain_processors import Processor


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def _ref(stream, probes, width):
    spans = tuple(Span(p.occurrence, p.digest, 0, p.length) for p in probes)
    return stream.reference(0, spans, width, sum(p.labels for p in probes) - probes[0].first, 0)


def test_live_image_handoff_is_single_use_and_checks_payload_scope(tmp_path):
    cfg = image_config(tmp_path / "images.parquet", "choose", image=_png)
    stream = grain_workers.streams(cfg)["diagrams"]
    row = stream.source.windows(((0,),))[0][0]
    occ = Occurrence(row.digest, stream.sid, 0, 0, row.index)
    counts = [1 << 20, 0, 0, 0, 0, 0, 0]
    window = grain_workers._TextWindow(0, counters=counts)
    with patch.object(grain_documents, "preprocess_image", wraps=grain_documents.preprocess_image) as decode:
        def observe(source=stream, raw=row, occurrence=occ, *, probe=False):
            job = source.sid, (occurrence,), 512, None if probe else 0
            rows = [((occurrence,), [raw], occurrence.epoch, occurrence.ordinal, {})]
            [[result]] = _window_images({source.sid: source}, job, rows, window)
            assert result.occurrence == occurrence and result.error is None
            return result.decoded[0][0]

        original = observe(probe=True)
        expected = original.clone()
        original.zero_()  # The join's live IPC tensor cannot back a later delivery.
        assert torch.equal(observe(), expected) and decode.call_count == 1
        assert not window.rows and not counts[grain_workers._USED]
        assert torch.equal(observe(), expected) and decode.call_count == 2

        observe(probe=True)
        # Keep the physical index, snapshot and all text unchanged.
        changed = stream.source.windows(((0,),))[0][0]
        changed.data["messages"][0]["blocks"][0]["source"]["data"] = _png("purple")
        assert not torch.equal(observe(raw=changed), expected)
        assert decode.call_count == 4
        other = replace(stream, config=stream.config.model_copy(update={
            "resolution_policy": ResolutionPolicy(min_pixels=100),
        }))
        observe(other)
        observe(occurrence=occ._replace(epoch=1))
        assert decode.call_count == 6 and counts[grain_workers._HITS] == 1
        counts[grain_workers._LIMIT] = 0
        grain_workers._trim_windows({stream.sid: window}, [1])
        assert not window.rows and not counts[grain_workers._USED]
        assert torch.equal(observe(), expected) and decode.call_count == 7
        counts[grain_workers._LIMIT] = 1024
        assert torch.equal(observe(probe=True), expected)
        assert counts[grain_workers._OVERSIZED] == 1 and not window.rows


@pytest.mark.skipif(len(available_cpus()) < 2, reason="two distinct worker CPU domains required")
def test_live_images_and_text_split_one_host_allowance(tmp_path, plain, monkeypatch):
    cfg = image_config(tmp_path / "images.parquet", "choose", image=_png)
    image = grain_workers.streams(cfg)["diagrams"]
    local = {image.sid: image, plain.sid: plain}
    monkeypatch.setattr(grain_workers, "_record_capacity", lambda *_: 1 << 20)
    with closing(grain_workers.Workers(local, replace(cfg, num_workers=1), available_cpus()[:2])) as pool:
        report = pool.stats()
        assert report["budget"]["cache_capacity_bytes"] == 1 << 20
        assert report["cache"][plain.sid]["capacity_bytes"] == report["cache"][image.sid]["capacity_bytes"] == 1 << 19


def test_process_pool_consumes_text_and_prepacked_sft_with_shared_counters(tmp_path, monkeypatch):
    path = tmp_path / "text.jsonl"
    path.write_text('{"text":"one two three"}\n{"text":"four five six"}\n')
    text = StreamConfig(
        local=str(path), stream_id="plain", tokenizer_name="qwen3", add_bos_eos=False,
        pack_strategy="full_sample", repeat=2,
    )
    processor = Processor(str(ASSETS), True)
    chat, width = _stream(tmp_path, processor(), repeat=2, count=2)
    cpus = available_cpus()[:2]
    cfg = GrainLoader.Config(
        streams=[text, chat.config],
        processors=[Processor(str(ASSETS), False, add_bos_eos=False), processor],
        asset_files=[(str(ASSETS / "tokenizer.json"),)] * 2,
        label_vocab_size=152064,
        num_workers=len(cpus),
        shuffle=False,
    )
    local = grain_workers.streams(cfg)
    for stream in local.values():
        grain_prepare.prepare(stream, width, 0, prepack=stream.config.data_type == "messages")

    # No resident record cache. Worker processes must discover the published
    # data themselves and expose counts to their parent after returning rows.
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
    monkeypatch.setattr(grain_workers, "_record_capacity", lambda *_: 0)
    with closing(grain_workers.Workers(local, cfg, cpus)) as pool:
        assert pool.worker_counts["tokenize"] == len(cpus) > 0
        for epoch in range(2):
            probes = []
            for sid, stream in local.items():
                req = tuple(Occurrence(stream.source.digest, sid, epoch, i, i) for i in range(2))
                probes.append((sid, req, width, None))
            jobs = []
            for (sid, req, *_), docs in zip(probes, pool.ordered(probes), strict=True):
                assert docs == local[sid].probe(req, width)
                jobs.append((sid, _ref(local[sid], docs, width), width, 0, False))
            for (sid, ref, *_), actual in zip(jobs, pool.ordered(jobs), strict=True):
                expected = local[sid].materialize(ref, width, pad_id=0, sealed=True)
                assert actual[2] == expected[2]
                torch.testing.assert_close(actual[:2], expected[:2], atol=0, rtol=0)
        stats = pool.stats()
        assert stats["budget"]["cache_offline_records"] == 16
        assert stats["budget"]["cache_offline_rows"] == 2
        for sid, cached in stats["cache"].items():
            assert cached["offline_records"] == 8  # two documents in each probe and each row
            assert cached["offline_rows"] == (2 if sid == chat.sid else 0)
            assert cached["row_deliveries"] == 2
            assert cached["row_hits"] == cached["capacity_bytes"] == cached["offline_media_checks"] == 0


@pytest.mark.skipif(len(available_cpus()) < 2, reason="automatic tokenization requires a spare CPU")
@pytest.mark.parametrize("case", ["published", "different_pad", "tokens_only", "shuffled", "explicit"])
def test_only_published_natural_rows_skip_the_automatic_pool(tmp_path, monkeypatch, case):
    processor = Processor(str(ASSETS), True)
    chat, width = _stream(tmp_path, processor(), repeat=2, count=2)
    cfg = GrainLoader.Config(
        streams=[chat.config], processors=[processor], asset_files=[(str(ASSETS / "tokenizer.json"),)],
        label_vocab_size=152064, num_workers=1 if case == "explicit" else None,
        pad_id=1 if case == "different_pad" else 0, shuffle=case == "shuffled",
    )
    local = grain_workers.streams(cfg)
    stream = local[chat.sid]
    grain_prepare.prepare(stream, width, 0, prepack=case != "tokens_only")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
    with patch.object(grain_prepare, "discover_prepared", wraps=grain_prepare.discover_prepared) as discover:
        with closing(grain_workers.Workers(local, cfg, available_cpus()[:2], seq_len=width)) as pool:
            with patch.object(type(stream.source), "windows", side_effect=AssertionError("unexpected scan")):
                pool.prepare_rows(cfg, width, target=width)
            allocation = pool.stats()["pools"]["tokenize"]
            assert allocation["workers"] == (0 if case == "published" else 1)
            assert (allocation["reason"] == "published_rows") == (case == "published")
            docs = _probe(pool, stream, (0, 1), width=width)
            ref = _ref(stream, docs, width)
            (actual,) = pool.ordered([(stream.sid, ref, width, cfg.pad_id, False)])
            expected = stream.materialize(ref, width, pad_id=cfg.pad_id, sealed=True)
            assert actual[2] == expected[2]
            torch.testing.assert_close(actual[:2], expected[:2], atol=0, rtol=0)
            cache = pool.stats()["cache"][stream.sid]
            assert cache["offline_records"] == 4
            assert cache["offline_rows"] == int(case not in ("different_pad", "tokens_only"))
            assert cache["prepared_rows"] == 0
            if case in ("explicit", "shuffled"):
                discover.assert_not_called()  # Only the spawned reader discovers this layout.
            else:
                discover.assert_called_once_with(stream, width, cfg.pad_id)


def test_fresh_single_pass_checks_once_without_extra_processor_hashes(plain, monkeypatch):
    stream = replace(plain, config=plain.config.model_copy(update={"repeat": 1}))

    def unwanted(*args, **kwargs):
        pytest.fail("a missing offline cache must not require another fingerprint")

    with _workers(stream) as pool, patch.object(
        grain_prepare, "discover_prepared", wraps=grain_prepare.discover_prepared
    ) as discover:
        monkeypatch.setattr(grain_prepare, "_key", unwanted)
        monkeypatch.setattr(grain_workers, "_record_binding", unwanted)
        monkeypatch.setattr(grain_workers, "processor_key", unwanted)
        for _ in range(3):
            probes = _probe(pool, stream)
            ref = _ref(stream, probes, WIDTH)
            (actual,) = pool.ordered([(stream.sid, ref, WIDTH, 0, False)])
            assert actual[2] == stream.materialize(ref, WIDTH, pad_id=0, sealed=True)[2]
        discover.assert_called_once_with(stream, WIDTH, 0)
        stats = pool.stats()["cache"][stream.sid]
        assert stats["offline_records"] == stats["offline_rows"] == 0
        assert stats["row_deliveries"] == 3


@pytest.mark.parametrize("repeat", [1, 2])
def test_live_added_token_rule_invalidates_prepared_document(plain, repeat):
    stream = replace(plain, config=plain.config.model_copy(update={"repeat": repeat}))
    grain_prepare.prepare(stream, WIDTH, 0)
    with _workers(stream) as pool:
        original = _probe(pool, stream)
        ref = _ref(stream, original, WIDTH)
        assert pool.stats()["cache"][stream.sid]["offline_records"] == 1
        encoder = stream.tokenizer.encoder
        count = encoder.get_vocab_size()
        encoder.__setstate__(_encoder(False).__getstate__())
        assert encoder.get_vocab_size() == count
        with pytest.raises(ValueError, match="native content drift"):
            list(pool.ordered([(stream.sid, ref, WIDTH, 0, False)]))
        current = _probe(pool, stream)
        assert current != original and current == stream.probe((original[0].occurrence,), WIDTH)
        assert pool.stats()["cache"][stream.sid]["offline_records"] == 1


def test_offline_read_falls_back_only_for_derived_payload_size(plain):
    grain_prepare.prepare(plain, WIDTH, 0)
    with _workers(plain) as pool:
        expected = _probe(pool, plain)
        assert pool.stats()["cache"][plain.sid]["offline_records"] == 1
        # The projected text fits. A prepared record including its original
        # source and content digests cannot fit under this byte allowance.
        payload = grain_workers._payload_bytes(1, WIDTH)
        pool.max_bytes = payload + 64
        assert _probe(pool, plain) == expected
        assert pool.stats()["cache"][plain.sid]["offline_records"] == 1
        pool.max_bytes = payload + 1
        with pytest.raises(ValueError, match="raw JSONL bytes budget"):
            _probe(pool, plain)
