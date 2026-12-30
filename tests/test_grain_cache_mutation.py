"""Live tokenizer and host allowance changes on the inline Grain worker."""

from types import SimpleNamespace

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

from tests.test_grain_worker_residency import WIDTH, _probe, _workers
from titaninfra.config import StreamConfig
from titaninfra.data import grain_workers
from titaninfra.data.grain_packing import Span, Stream
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.engine.grain import Text


def _encoder(single_word):
    encoder = Tokenizer(models.WordLevel({"?": 0, "x": 1, "xfoox": 2}, unk_token="?"))
    encoder.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    encoder.add_tokens([AddedToken("foo", single_word=single_word)])
    return encoder


@pytest.fixture
def plain(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
    source = tmp_path / "rows.jsonl"
    source.write_text('{"text":"xfoox x"}\n')
    cfg = StreamConfig(local=str(source), tokenizer_name="test", pack_strategy="no_pack", add_bos_eos=False, repeat=2)
    tokenizer = Text(SimpleNamespace(backend_tokenizer=_encoder(True), bos_token_id=None, eos_token_id=None))
    return Stream(cfg, IndexedSource.from_stream(cfg), tokenizer, "assets")


@pytest.mark.parametrize("available", [0, 1 << 40])
def test_equal_size_added_token_change_invalidates_probe_and_resident_row(plain, monkeypatch, available):
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: available)
    with _workers(plain) as pool:
        (probe,) = _probe(pool, plain)
        assert pool.stats()["cache"][plain.sid]["records"] == int(bool(available))
        span = Span(probe.occurrence, probe.digest, 0, probe.length)
        ref = plain.reference(0, (span,), WIDTH, probe.labels - probe.first, 0)
        encoder = plain.tokenizer.encoder
        size = encoder.get_vocab_size()
        assert encoder.encode("xfoox x").ids == [2, 1]
        # Change the match rule in place without replacing the backend or growing its tables.
        encoder.__setstate__(_encoder(False).__getstate__())
        assert encoder.get_vocab_size() == size and len(encoder.get_added_tokens_decoder()) == 1
        assert encoder.encode("xfoox x").ids == [1, 3, 1, 1]
        with pytest.raises(ValueError, match="native content drift"):
            list(pool.ordered([(plain.sid, ref, WIDTH, 0, False)]))


def test_full_refill_reports_current_coverage_without_erasing_evictions(plain, monkeypatch):
    with _workers(plain) as pool:
        _probe(pool, plain)
        assert pool.stats()["cache"][plain.sid]["records"] == 1
        with monkeypatch.context() as pressure:
            pressure.setattr(grain_workers, "_available_host_bytes", lambda: 0)
            pool._last_budget_check = 0
            _probe(pool, plain)
            assert pool.stats()["cache"][plain.sid]["reason"] == "no_headroom"
        pool._last_budget_check = 0
        _probe(pool, plain)
        stats = pool.stats()["cache"][plain.sid]
        assert stats["records"] == stats["source_records"] == stats["evictions"] == 1
        assert (stats["coverage"], stats["reason"]) == ("full", "full_coverage")
