"""Worker dispatch keeps one native read and materialization contract."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests.test_grain_cache_mutation import plain as plain
from tests.test_grain_prepared_rows import _compare, _stream
from tests.test_grain_prepared_workers import _ref
from tests.test_grain_worker_residency import ASSETS, WIDTH, _probe, _workers
from titaninfra.data import grain_documents, grain_workers
from titaninfra.data.cpu_affinity import available_cpus
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_packing import Stream, row_seal
from titaninfra.data.grain_processors import Processor
from titaninfra.data.grain_sources import RawRow


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


@pytest.mark.parametrize("mode", ["raw", "records", "preload"])
def test_one_window_decision_and_native_row_builder(tmp_path, monkeypatch, mode):
    processor = Processor(str(ASSETS), True)
    stream, width = _stream(tmp_path, processor(), repeat=2, count=2)
    cfg = GrainLoader.Config(
        streams=[stream.config], processors=[processor], asset_files=[(str(ASSETS / "tokenizer.json"),)],
        label_vocab_size=152064, shuffle=mode == "records",
    )
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 0 if mode == "raw" else 1 << 40)
    req = tuple(Occurrence(stream.source.digest, stream.sid, 0, i, i) for i in range(2))
    docs = stream.probe(req, width)
    ref = _ref(stream, docs, width)
    expected = stream.materialize(ref, width, pad_id=0, sealed=True)
    built = []
    materialize = Stream.materialize

    def observe(self, row, *args, **kwargs):
        built.append((self, row))
        return materialize(self, row, *args, **kwargs)

    monkeypatch.setattr(Stream, "materialize", observe)
    with closing(grain_workers.Workers({stream.sid: stream}, cfg, available_cpus()[:1])) as pool:
        pool.prepare_rows(cfg, width, target=width)
        assert len(built) == int(mode == "preload")
        with (
            patch.object(grain_workers, "_reuse_now", wraps=grain_workers._reuse_now) as eligibility,
            patch.object(grain_workers, "_record_binding", wraps=grain_workers._record_binding) as binding,
        ):
            assert _probe(pool, stream, (0, 1), width=width) == docs
            (actual,) = pool.ordered([(stream.sid, ref, width, 0, False)])
            assert eligibility.call_count == binding.call_count == (0 if mode == "raw" else 2)
        _compare(ref, actual, expected)
        assert len(built) == 1 and built[0][0] is stream and built[0][1] == ref
        # Block IDs cannot be synthesized from retained token pairs or a prebuilt row.
        (blocked,) = pool.ordered([(stream.sid, ref, width, 0, True)])
        assert "block_type_ids" in blocked[0] and len(built) == 2
        assert blocked[2] == materialize(stream, ref, width, pad_id=0, sealed=True, blocks=True)[2]
        stats = pool.stats()["cache"][stream.sid]
        assert stats["row_deliveries"] == 2 and stats["row_hits"] == int(mode == "preload")


def test_process_pool_sends_short_text_rows_in_one_result(tmp_path, monkeypatch):
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
    stream, _ = _stream(tmp_path, Processor(str(ASSETS), True)(), repeat=2, count=2)
    width = 512
    with _workers(stream, workers=1) as pool:
        assert pool.worker_counts["tokenize"] == 1
        probes = _probe(pool, stream, (0, 1), width=width)
        ref = _ref(stream, probes, width)
        expected = stream.materialize(ref, width, pad_id=0, sealed=True)
        job = (stream.sid, ref, width, 0, False)
        received = []
        resolve = pool._resolve_pending

        def observe(item):
            output, labels, seal = resolve(item)
            received.append({type(t) for t in (*output.values(), labels)})
            return output, labels, seal

        monkeypatch.setattr(pool, "_resolve_pending", observe)
        first, second = pool.ordered([job, job])
        assert received == [{np.ndarray}, {np.ndarray}]
        _compare(ref, first, expected)
        _compare(ref, second, expected)
        for field in (*first[0].values(), first[1]):
            assert field.device.type == "cpu" and field.numpy().flags.writeable
            field.zero_()
        assert row_seal(ref, first[0], first[1]) != first[2]
        _compare(ref, second, expected)
        stats = pool.stats()
        assert stats["budget"]["bytes_charged"] == 3 * grain_workers._payload_bytes(2, width)
        assert stats["stages"]["_run"]["completed"] == 3
        cache = stats["cache"][stream.sid]
        assert (cache["misses"], cache["hits"], cache["row_deliveries"], cache["row_hits"]) == (2, 4, 2, 0)

        large = _ref(stream, probes, 4096)
        blocked, wide = pool.ordered([(*job[:4], True), (stream.sid, large, 4096, 0, False)])
        assert received[2:] == [{torch.Tensor}, {torch.Tensor}]
        assert "block_type_ids" in blocked[0]
        _compare(large, wide, stream.materialize(large, 4096, pad_id=0, sealed=True))
        pool.max_bytes = grain_workers._payload_bytes(2, width) - 1
        with pytest.raises(ValueError, match="worker payload budget"):
            list(pool.ordered([job]))
        assert len(received) == pool.stats()["cache"][stream.sid]["row_deliveries"] == 4


def test_inline_handoff_is_stream_local_and_consumed_once(plain):
    streams = {
        sid: replace(plain, config=plain.config.model_copy(update={"stream_id": sid, "repeat": 1}))
        for sid in ("first", "second")
    }
    cfg = GrainLoader.Config(
        streams=[s.config for s in streams.values()], processors=[], asset_files=[], label_vocab_size=16,
    )
    probes = [(sid, (Occurrence(s.source.digest, sid, 0, 0, 0),), WIDTH, None) for sid, s in streams.items()]
    with (
        closing(grain_workers.Workers(streams, cfg, available_cpus()[:1])) as pool,
        patch.object(grain_documents, "_document", wraps=grain_documents._document) as encode,
    ):
        first, second = (
            (sid, _ref(streams[sid], docs, WIDTH), WIDTH, 0, False)
            for sid, docs in zip(streams, pool.ordered(probes), strict=True)
        )
        assert encode.call_count == 2
        other, cached, rebuilt = pool.ordered([second, first, first])
        assert encode.call_count == 4
        assert other[2] != cached[2] == rebuilt[2]
        assert pool.stats()["cache"]["first"]["row_deliveries"] == 2


@pytest.mark.parametrize("data,fields", [({}, {"rl_replay"}), ({"rl_replay": None}, set()), ({"images": [1]}, set())])
def test_live_projection_bypasses_an_existing_record_and_preparation(plain, data, fields):
    with _workers(plain) as pool:
        _probe(pool, plain)
        window = pool._inline_records[plain.sid]
        assert len(window.rows) == 1
        # The same physical coordinate already has a different cached payload.
        row = RawRow(plain.source.digest, 0, {"text": "x x", **data}, frozenset({"text"} | fields))
        args = ([row], plain.config, plain.tokenizer)
        options = dict(seq_len=WIDTH, epoch=0, start_ordinal=0)
        expected = grain_documents.process_window(*args, **options)
        assert window.records(*args, **options) == expected
        assert pool.stats()["cache"][plain.sid]["hits"] == 0
        with pytest.raises(grain_workers._CannotPrepare, match="requires_live_processing"):
            grain_workers._prepare_document(window, plain, 4096, None, *args, **options)


def test_raw_delivery_retains_the_streams_original_configuration(tmp_path, monkeypatch):
    stream, width = _stream(tmp_path, Processor(str(ASSETS), True)(), repeat=1, count=2)
    with _workers(stream) as pool:
        ref = _ref(stream, _probe(pool, stream, (0, 1), width=width), width)
        monkeypatch.setattr(stream.config, "max_turns", 1)
        with pytest.raises(ValueError, match="stream config drift"):
            list(pool.ordered([(stream.sid, ref, width, 0, False)]))
        assert pool.stats()["cache"][stream.sid]["row_deliveries"] == 0
