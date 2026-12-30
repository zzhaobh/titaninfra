"""Exercise pre-PG Grain coordination without creating a default process group."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from titaninfra.config import StreamConfig
from titaninfra.data import grain_index, grain_startup
from titaninfra.data.grain_sources import _stamp


def config(path):
    stream = StreamConfig(local=str(path), tokenizer_name="qwen3")
    return SimpleNamespace(streams=[stream], index_refs=(), index_directory=None)


def run_round(store, configs, opener):
    def worker(rank):
        launcher = SimpleNamespace(
            PrefixStore=dist.PrefixStore,
            rendezvous=lambda *args, **kwargs: iter([(store, rank, len(configs))]),
        )
        return grain_startup._before_process_group(configs[rank], opener, launcher)

    with ThreadPoolExecutor(max_workers=len(configs)) as pool:
        futures = [pool.submit(worker, i) for i in range(len(configs))]
        return [future.exception() or future.result() for future in futures]


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(grain_index, "storage_scope", lambda: "a" * 64)
    store = dist.HashStore()
    store.set_timeout(timedelta(seconds=10))
    return store


@pytest.mark.parametrize("trusted", [True, False])
def test_verify_once_per_replica_and_reverify_on_next_launch(tmp_path, launch, monkeypatch, trusted):
    if not trusted:
        monkeypatch.setattr(grain_index, "storage_scope", lambda: None)
    paths = [tmp_path / f"replica-{i}.jsonl" for i in range(2)]
    for path in paths:
        path.write_text('{"text":"same"}\n')
    scanned = []

    def opener(cfg, *, index):
        path = Path(cfg.streams[0].local)

        def scan(handle, algorithm):
            scanned.append(path)
            return file_digest(handle, algorithm)

        with path.open("rb") as handle:
            return index.file_hash(path, handle, _stamp(path.stat()), scan)

    for n in (1, 2):
        configs = [config(path) for path in paths * 2]
        results = run_round(launch, configs, opener)
        assert all(isinstance(result, str) and result == results[0] for result in results)
        assert all(bool(cfg.index_refs) == trusted and cfg.index_directory for cfg in configs)
        for cfg in configs:
            assert grain_startup.resolve_sources(cfg, opener) == results[0]
        # Without a verifiable mount identity every rank and reopen rehashes.
        assert sorted(scanned) == sorted(paths * (n if trusted else 4 * n))

    if not trusted:
        return
    paths[0].write_text('{"text":"changed"}\n')
    with pytest.raises(ValueError, match="drift"):
        grain_startup.resolve_sources(configs[0], opener)


@pytest.mark.parametrize("failed_rank", [0, 1])
def test_preflight_failure_reaches_all_ranks_and_retry_is_fresh(tmp_path, launch, failed_rank):
    configs = [config(tmp_path / "train.jsonl") for _ in range(2)]

    def fail(cfg, *, index):
        if cfg is configs[failed_rank]:
            raise ValueError("source failed")

    errors = run_round(launch, configs, fail)
    assert all(isinstance(e, ValueError) and f"rank {failed_rank}:" in str(e) for e in errors)
    assert run_round(launch, configs, lambda cfg, *, index: "ok") == ["ok", "ok"]


def test_standalone_does_not_join_launcher_or_require_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setattr(grain_startup, "cache_directory", lambda *_: None)
    cfg = config(tmp_path / "train.jsonl")
    assert grain_startup.resolve_sources(cfg, lambda c: c) is cfg
    assert cfg.index_directory is None and cfg.index_refs == ()
