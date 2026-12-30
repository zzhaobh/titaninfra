"""A verified offset index and a logical RecordV1 audit have different lifetimes."""

import json
import os
import pickle
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from tests.test_grain_loader import Text, config
from titaninfra.config import StreamConfig
from titaninfra.data import grain_index, grain_records, grain_workers
from titaninfra.data.grain_index import IndexSession
from titaninfra.data.grain_workers import _open_stream


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(grain_index, "storage_scope", lambda: "3" * 64)
    cache = tmp_path.resolve() / "private"
    cache.mkdir(mode=0o700)
    path = tmp_path / "raw.jsonl"
    path.write_text('{"text":"abc"}\n{"text":"def"}\n')
    stream = StreamConfig(local=str(path), stream_id="train", pack_strategy="no_pack", add_bos_eos=False)
    return path, stream, cache


def count_audits(monkeypatch):
    calls = []
    inspect = grain_records.inspect

    def audit(view, *args, **kwargs):
        calls.append((view.source_id, view.stream_id))
        return inspect(view, *args, **kwargs)

    monkeypatch.setattr(grain_records, "inspect", audit)
    return calls


def test_origin_cache_and_physical_revalidation(source, monkeypatch):
    path, cfg, cache = source
    reference = _open_stream(cfg)
    calls = count_audits(monkeypatch)
    parent = IndexSession(cache)
    loaded = _open_stream(cfg, index=parent)
    assert (loaded.digest, loaded.logical) == (reference.digest, reference.logical)
    for refs in (parent.refs, ()):
        worker = _open_stream(cfg, index=IndexSession(cache, refs))
        assert worker.logical == loaded.logical and worker[1].data == {"text": "def"}
    assert not calls
    alias = _open_stream(cfg.model_copy(update={"stream_id": "val"}), index=IndexSession(cache))
    assert alias.digest == loaded.digest and alias.logical != loaded.logical
    assert calls == [(alias.digest, "val")]
    # A reused pin cannot mask a replacement, even with identical length and mtime.
    stamp = path.stat()
    new = path.with_suffix(".replacement")
    new.write_text(path.read_text().replace("def", "ghi"))
    os.utime(new, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    os.replace(new, path)
    with pytest.raises(ValueError, match="drift"):
        _open_stream(cfg, index=IndexSession(cache, parent.refs))
    changed = _open_stream(cfg, index=IndexSession(cache))
    assert changed.logical != loaded.logical and changed[1].data == {"text": "ghi"}
    assert calls == [(alias.digest, "val")]


def test_corrupt_logical_entry_rebuilt_without_serializing_payload(source, monkeypatch):
    _, cfg, cache = source
    calls = count_audits(monkeypatch)
    session = IndexSession(cache)
    expected = _open_stream(cfg, index=session)
    (entry,) = (p for p in cache.iterdir() if expected.logical.encode() in p.read_bytes())
    assert b'{"text":"abc"}' not in entry.read_bytes()
    entry.write_bytes(b"partial")
    for _ in range(2):
        actual = _open_stream(cfg, index=IndexSession(cache, session.refs))
        assert actual.logical == expected.logical
    assert calls == [(expected.digest, cfg.stream_id)]


def test_cold_jsonl_keeps_typed_content_and_ordered_record_hashes(source, monkeypatch):
    path, cfg, cache = source
    items = [
        {"text": "几何", "id": 2**80, "extra": [False, 1.0, -0.0, None, {"b": 2, "a": 1}]},
        {"id": -7, "text": "two"},
    ]
    path.write_bytes(b"\r\n".join(json.dumps(item, ensure_ascii=False).encode() for item in items))
    reference = grain_records.inspect(path, stream_id=cfg.stream_id)
    calls = count_audits(monkeypatch)
    session = IndexSession(cache)
    actual = _open_stream(cfg, index=session)
    assert not calls and actual.logical == reference.digest
    entry, = (p for p in cache.iterdir() if reference.digest.encode() in p.read_bytes())
    assert reference.content_digest.encode() in entry.read_bytes()
    assert _open_stream(cfg, index=IndexSession(cache, session.refs)).logical == reference.digest
    assert not calls


@pytest.mark.parametrize("fallback", ["partial", "file_limit", "multiple"])
def test_cold_index_never_publishes_a_partial_audit(source, monkeypatch, fallback):
    from titaninfra.data import grain_sources

    path, cfg, cache = source
    if fallback == "partial":
        monkeypatch.setattr(grain_records, "_MAX_INDEX_DIGEST_BYTES", 32)
    elif fallback == "file_limit":
        monkeypatch.setattr(grain_sources, "DEFAULT_RECORD_WINDOW_BYTES", path.stat().st_size - 1)
    else:
        folder = path.parent / "parts"
        folder.mkdir()
        path.rename(folder / "a.jsonl")
        (folder / "b.jsonl").write_text('{"text":"last"}')
        cfg = cfg.model_copy(update={"local": str(folder)})
    reference = _open_stream(cfg)
    calls = count_audits(monkeypatch)
    session = IndexSession(cache)
    actual = _open_stream(cfg, index=session)
    assert actual.logical == reference.logical
    assert _open_stream(cfg, index=IndexSession(cache, session.refs)).logical == actual.logical
    assert calls == [(actual.digest, cfg.stream_id)]


def test_cold_jsonl_does_not_bypass_media_reference_validation(source):
    path, cfg, cache = source
    path.write_text('{"text":"invalid","image_refs":["missing"]}')
    with pytest.raises(ValueError, match="image_refs requires media_root"):
        _open_stream(cfg, index=IndexSession(cache))


def test_logical_hit_does_not_override_bundle_manifest(source, tmp_path, monkeypatch):
    raw, cfg, cache = source
    bundle = tmp_path / "copy.parquet"
    report = grain_records.convert(raw, bundle, stream_id=cfg.stream_id)
    config = cfg.model_copy(update={"local": str(bundle)})
    calls = count_audits(monkeypatch)
    opened = _open_stream(config, index=IndexSession(cache))
    assert opened.logical == report.digest
    assert _open_stream(config, index=IndexSession(cache)).logical == opened.logical
    assert len(calls) == 1
    manifest = bundle / "manifest.json"
    obj = json.loads(manifest.read_text())
    obj.pop("checksum")
    obj["digest"] = "f" * 64
    obj["checksum"] = sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="bundle logical digest mismatch"):
        _open_stream(config, index=IndexSession(cache))


def test_worker_reopens_pinned_source_instead_of_serializing_offsets(source, monkeypatch):
    _, stream, cache = source
    calls = count_audits(monkeypatch)
    cfg = config(stream, num_workers=1, index_directory=str(cache), processors=[lambda: Text()])
    session = IndexSession(cache)
    local = grain_workers.streams(cfg, index=session)
    cfg.index_refs = session.refs
    starts = []

    class Pool:
        def __init__(self, workers, *, mp_context, initializer, initargs):
            starts.append((initializer, initargs))

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(grain_workers, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(grain_workers, "bind_current_thread", lambda cpus: None)
    monkeypatch.setattr(grain_workers, "_local", None, raising=False)
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("RAYON_NUM_THREADS", "1")
    monkeypatch.setattr(grain_workers, "torch", SimpleNamespace(set_num_threads=int, set_num_interop_threads=int))
    monkeypatch.setattr(grain_workers, "pa", SimpleNamespace(set_cpu_count=int, set_io_thread_count=int))
    workers = grain_workers.Workers(local, cfg, (0, 1))
    try:
        ((start, args),) = starts
        assert args[0] is None and args[3].index_refs
        bound = pickle.loads(pickle.dumps(args[3]))
        start(*args[:3], bound, args[4])
        fresh = grain_workers._local["train"]
        assert fresh.source is not local["train"].source and fresh.identity == local["train"].identity
        assert fresh.source[0].data == {"text": "abc"}
        for field, match in (("pinned", "identity drift"), ("pinned_logical", "logical source drift")):
            bad = replace(args[3], **{field: ("0" * 64,)})
            with pytest.raises(ValueError, match=match):
                start(*args[:3], bad, args[4])
        assert not calls
    finally:
        workers.close()
