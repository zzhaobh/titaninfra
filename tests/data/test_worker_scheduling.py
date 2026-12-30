"""Worker pool trimming, per-worker CPU slicing and stats snapshot tests."""

from __future__ import annotations

import threading
import time
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from titaninfra.config import StreamConfig
from titaninfra.data import grain_loader, grain_workers
from titaninfra.data.cpu_affinity import slice_for_worker
from titaninfra.data.grain_workers import Admission, Workers, _worker_binding

_NATIVE_LIBRARIES = (
    "TOKENIZERS_PARALLELISM", "RAYON_NUM_THREADS", "OMP_NUM_THREADS",
    "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OPJ_NUM_THREADS",
)


class _Future:
    def __init__(self, value=None, exc=None, delay=0.0):
        self._value = value
        self._exc = exc
        self._delay = delay

    def result(self):
        if self._delay:
            time.sleep(self._delay)
        if self._exc is not None:
            raise self._exc
        return self._value

    def cancel(self):
        return False


class _FakeExecutor:
    instances: list[_FakeExecutor] = []

    def __init__(self, max_workers, *, mp_context=None, initializer=None, initargs=()):
        self.max_workers = max_workers
        self.mp_context = mp_context
        self.initializer = initializer
        self.initargs = initargs
        self.results: list[_Future] = []
        self.submitted = []
        self.closed = False
        self.__class__.instances.append(self)

    def submit(self, fn, *args):
        self.submitted.append((fn, args))
        if self.results:
            return self.results.pop(0)
        return _Future(("result", args[1][0] if args[1] else None))

    def shutdown(self, cancel_futures=False):
        self.closed = True


def _cfg(
    *,
    num_workers=2,
    prefetch=2,
    max_bytes=1 << 20,
    max_pixels=1 << 20,
    pinned=(),
    ratio=1.0,
):
    return SimpleNamespace(
        num_workers=num_workers,
        prefetch=prefetch,
        max_bytes=max_bytes,
        max_pixels=max_pixels,
        pinned=pinned,
        multimodal_worker_cpu_ratio=ratio,
    )


def _patch_workers(monkeypatch):
    _FakeExecutor.instances.clear()
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
    monkeypatch.setattr(grain_workers, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(grain_workers, "processor_key", lambda tokenizer: "key")


def _stream(config):
    return SimpleNamespace(config=config, tokenizer=None)


def test_slice_for_worker_partitions_pool_domain():
    cpus = list(range(10))
    slices = [slice_for_worker(cpus, index, 4) for index in range(4)]
    assert slices == [(0, 1), (2, 3, 4), (5, 6), (7, 8, 9)]
    seen = []
    for part in slices:
        assert part
        assert set(part).isdisjoint(seen)
        seen.extend(part)
    assert seen == cpus
    assert slice_for_worker(cpus, 0, 1) == tuple(cpus)
    assert [slice_for_worker(cpus, index, 10) for index in range(10)] == [(cpu,) for cpu in cpus]
    for args, match in (
        ((cpus, 0, 0), "positive integer"),
        ((cpus, -1, 4), "out of range"),
        ((cpus, 4, 4), "out of range"),
        ((cpus, 0, 11), "exceeds CPU domain"),
        (([0, 0], 0, 1), "invalid CPU list"),
    ):
        with pytest.raises(ValueError, match=match):
            slice_for_worker(*args)


def test_worker_binding_claims_disjoint_bundles():
    cpus = tuple(range(12))
    slot = (threading.Lock(), SimpleNamespace(value=0), 4)
    bound = [_worker_binding(cpus, slot) for _ in range(4)]
    assert [tuple(part) for part in bound] == [slice_for_worker(cpus, index, 4) for index in range(4)]
    assert len({tuple(part) for part in bound}) == 4
    assert sorted(cpu for part in bound for cpu in part) == list(cpus)
    assert _worker_binding(cpus) == cpus


def test_init_binds_worker_slice_from_shared_slot(monkeypatch):
    # _init mutates the child environment; this test invokes it inline.
    for key in _NATIVE_LIBRARIES:
        monkeypatch.setenv(key, "8")
    bound = []
    monkeypatch.setattr(grain_workers, "bind_current_thread", lambda cpus: bound.append(tuple(cpus)))
    monkeypatch.setattr(grain_workers, "processor_key", lambda tokenizer: "key")
    monkeypatch.setattr(
        grain_workers,
        "torch",
        SimpleNamespace(set_num_threads=lambda threads: None, set_num_interop_threads=lambda threads: None),
    )
    monkeypatch.setattr(
        grain_workers,
        "pa",
        SimpleNamespace(set_cpu_count=lambda count: None, set_io_thread_count=lambda count: None),
    )
    local = {"text": _stream(SimpleNamespace(resolution_policy=None))}
    slot = (threading.Lock(), SimpleNamespace(value=0), 2)
    grain_workers._init(local, (0, 1, 2, 3), ["key"], None, slot)
    grain_workers._init(local, (0, 1, 2, 3), ["key"], None, slot)
    assert bound == [(0, 1), (2, 3)]


def test_isolated_worker_binds_spawned_helpers_and_reports_partial_coverage(monkeypatch):
    from titaninfra.data.cpu_affinity import RankCpuBudget

    _patch_workers(monkeypatch)
    launch = tuple(range(8))
    budget = RankCpuBudget((0, 1), launch[2:], training_cores=2)
    calls = []
    expected = {"launcher_cpus": launch, "inherited_cpus": budget.training_cpus}

    def bind(cpus, **kwargs):
        assert kwargs == expected
        calls.append(("main", cpus))
        return True

    def helpers(cpus, **kwargs):
        assert kwargs == expected
        calls.append(("helpers", cpus))
        return 2, 3

    def limit(count):
        assert count == 1
        calls.append(("limit", count))

    monkeypatch.setattr(grain_workers, "bind_current_thread", bind)
    monkeypatch.setattr(grain_workers, "bind_process_threads", helpers)
    monkeypatch.setattr(grain_workers, "torch", SimpleNamespace(set_num_threads=limit, set_num_interop_threads=limit))
    monkeypatch.setattr(grain_workers, "pa", SimpleNamespace(set_cpu_count=limit, set_io_thread_count=limit))
    monkeypatch.setattr(grain_workers, "_local", None, raising=False)
    monkeypatch.setattr(grain_workers, "_worker_windows", {})
    monkeypatch.setattr(grain_workers, "_worker_trim", None)
    for name in _NATIVE_LIBRARIES:
        monkeypatch.setenv(name, "8")
    local = {
        "text": _stream(SimpleNamespace(resolution_policy=None)),
        "mm": _stream(SimpleNamespace(resolution_policy=object())),
    }
    with closing(Workers(
        local, _cfg(num_workers=None), budget.worker_cpus, budget=budget, launcher_cpus=launch,
    )) as workers:
        assert workers.worker_counts == {"tokenize": 1, "multimodal": 4}
        assert workers.training_cpus == budget.training_cpus
        assert workers.launcher_cpus == launch
        assert workers.stats()["pools"]["multimodal"]["started_workers"] == 0
        decoder = _FakeExecutor.instances[1]
        # Emulate lazy spawn after the trainer has already narrowed to (0, 1).
        decoder.initializer(*decoder.initargs)
        assert calls == [("main", (4,)), *[("limit", 1)] * 4, ("helpers", (4,))]
        assert grain_workers.os.environ["TOKENIZERS_PARALLELISM"] == "false"
        assert all(grain_workers.os.environ[name] == "1" for name in _NATIVE_LIBRARIES[1:])
        stats = workers.stats()["pools"]["multimodal"]
        assert (stats["started_workers"], stats["verified_threads"], stats["observed_threads"]) == (1, 2, 3)


def test_pool_worker_counts_trim_to_bound_cpu_domains(monkeypatch):
    _patch_workers(monkeypatch)
    local = {
        "text": _stream(SimpleNamespace(resolution_policy=None)),
        "mm": _stream(SimpleNamespace(resolution_policy=object())),
    }
    workers = Workers(local, _cfg(num_workers=6), list(range(8)))
    try:
        assert workers.normal_cpus == (0, 1, 2, 3)
        assert workers.multimodal_cpus == (4, 5, 6, 7)
        normal_pool, multimodal_pool = _FakeExecutor.instances
        assert normal_pool.max_workers == 4 and multimodal_pool.max_workers == 4
        assert normal_pool.initargs[1] == workers.normal_cpus
        assert multimodal_pool.initargs[1] == workers.multimodal_cpus
        assert normal_pool.initargs[4][2] == 4
        assert multimodal_pool.initargs[4][2] == 4
        stats = workers.stats()
        tokenize = stats["pools"]["tokenize"]
        multimodal = stats["pools"]["multimodal"]
        assert tokenize["requested_workers"] == 6 and multimodal["requested_workers"] == 6
        assert tokenize["workers"] == 4 and multimodal["workers"] == 4
        assert tokenize["trimmed"] is True and multimodal["trimmed"] is True
        assert tokenize["cores"] == 4 and multimodal["cores"] == 4
        assert tokenize["cpus"] == [0, 1, 2, 3]
        assert multimodal["cpus"] == [4, 5, 6, 7]
    finally:
        workers.close()


@pytest.mark.parametrize(
    "cores,cap,producer,room,expected,reason",
    [
        (8, None, True, 1 << 40, (1, 4), "auto_split"),
        (3, None, True, 1 << 40, (1, 1), "auto_split"),
        (2, None, True, 1 << 40, (0, 0), "cpu_limit"),
        (1, 1, True, 1 << 40, (0, 0), "cpu_limit"),
        (2, 1, True, 1 << 40, (1, 1), "explicit_cap"),
        (8, 0, True, 1 << 40, (0, 0), "explicit_inline"),
        (8, 1, False, 1 << 40, (0, 0), "non_producer"),
        (8, None, False, 1 << 40, (0, 0), "non_producer"),
        (8, None, True, 9 << 30, (0, 0), "memory_limit"),
        (8, 4, True, 17 << 30, (1, 1), "memory_limit"),
    ],
)
def test_worker_allocation_uses_one_rank_budget(monkeypatch, cores, cap, producer, room, expected, reason):
    _patch_workers(monkeypatch)
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: room)
    local = {
        "text": _stream(SimpleNamespace(resolution_policy=None)),
        "mm": _stream(SimpleNamespace(resolution_policy=object())),
    }
    with closing(Workers(local, _cfg(num_workers=cap), list(range(cores)), producer=producer)) as workers:
        pools = workers.stats()["pools"]
        assert tuple(pools[name]["workers"] for name in ("tokenize", "multimodal")) == expected
        assert [pool.max_workers for pool in _FakeExecutor.instances] == [n for n in expected if n]
        assert all(p["requested_workers"] == cap and p["reason"] == reason for p in pools.values())
        assert set(pools["tokenize"]["cpus"]).isdisjoint(pools["multimodal"]["cpus"])
        assert sum(p["cores"] for p in pools.values()) == cores


def test_pool_topology_and_process_allowance_come_from_host_binding(monkeypatch):
    from titaninfra.data.cpu_affinity import CpuTopology

    _patch_workers(monkeypatch)
    local = {
        "text": _stream(SimpleNamespace(resolution_policy=None)),
        "mm": _stream(SimpleNamespace(resolution_policy=object())),
    }
    topology = CpuTopology(quota=8, numa_node=1, preferred_cpus=(2, 3), physical_cores=(0, 1, 2, 3))
    with closing(Workers(
        local, _cfg(num_workers=None), [0, 1, 2, 3],
        host_partition=(1, 2), host_bytes=34 << 30, topology=topology,
    )) as workers:
        pools = workers.stats()["pools"]
        assert workers.worker_counts == {"tokenize": 1, "multimodal": 1}
        assert pools["tokenize"]["reason"] == "memory_limit"
        assert not pools["tokenize"]["gpu_proximity"] and pools["multimodal"]["gpu_proximity"]
        assert all(p["quota"] == 8 and p["numa_node"] == 1 and p["physical_cores"] for p in pools.values())


def test_auto_text_accounts_for_local_peers_and_live_pools(monkeypatch):
    _patch_workers(monkeypatch)
    local = {"text": _stream(SimpleNamespace(resolution_policy=None))}
    cfg = _cfg(num_workers=None)
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 18 << 30)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    with closing(Workers(local, cfg, list(range(4)))) as first:
        assert first.stats()["pools"]["tokenize"]["reason"] == "memory_limit"
        assert first.stats()["pools"]["multimodal"]["reason"] == "inactive"
        assert first.worker_counts == {"tokenize": 1, "multimodal": 0}
        with closing(Workers(local, cfg, list(range(4)))) as second:
            assert second.stats()["pools"]["tokenize"]["reason"] == "memory_limit"
            assert second.pool is None
    with closing(Workers(local, cfg, list(range(4)))) as rebound:
        assert rebound.worker_counts["tokenize"] == 1


def test_worker_count_and_worker_cpu_cores_validation(monkeypatch):
    _patch_workers(monkeypatch)
    local = {"text": _stream(SimpleNamespace(resolution_policy=None))}
    with closing(Workers(local, _cfg(num_workers=5), list(range(4)))) as workers:
        assert workers.worker_counts == {"tokenize": 4, "multimodal": 0}
        assert workers.stats()["pools"]["tokenize"]["reason"] == "cpu_limit"
    for value in (-1, 65, False, "2"):
        with pytest.raises(ValueError, match="num_workers"):
            Workers(local, _cfg(num_workers=value), list(range(4)))
    monkeypatch.setattr(grain_loader, "affinity", lambda: ("host", list(range(16))))
    config = grain_loader.GrainLoader.Config(
        streams=[
            StreamConfig(
                local="fixture",
                stream_id="x",
                tokenizer_name="test",
                add_bos_eos=False,
                pack_strategy="no_pack",
            )
        ],
        processors=[lambda: None],
        asset_files=[(__file__,)],
        label_vocab_size=256,
        steps=1,
        shuffle=False,
        lookahead=1,
        num_workers=65,
        worker_cpu_cores=2,
    )
    with pytest.raises(ValueError, match="worker limits"):
        config.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            max_context_length=5,
            num_tokens_per_microbatch=5,
        )
    monkeypatch.setattr(grain_loader, "affinity", lambda: ("host", list(range(3))))
    config = replace(config, worker_cpu_cores=4, num_workers=None)
    with pytest.raises(ValueError, match="worker CPU cores exceed available CPU domain"):
        config.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            max_context_length=5,
            num_tokens_per_microbatch=5,
        )


def test_admission_tracks_charge_and_rejection_reasons(monkeypatch):
    budget = Admission(4, 1 << 20)
    budget.charge(b"abc")
    assert budget.remaining == 1
    assert budget.bytes_charged == 3 and budget.pixels_charged == 0
    with pytest.raises(ValueError, match="raw bytes or pixels budget"):
        budget.charge(b"01")
    assert budget.bytes_charged == 5
    monkeypatch.setattr(grain_workers, "image_dimensions", lambda raw: (10, 10))
    monkeypatch.setattr(grain_workers, "estimate_image_tokens", lambda *args, **kwargs: 4)
    monkeypatch.setattr(grain_workers, "image_family", lambda config: "qwen3_5")
    config = SimpleNamespace(resolution_policy=SimpleNamespace(min_pixels=0, max_pixels=None))
    from titaninfra.data.budget import PATCH_BYTES, PATCH_PIXELS, PATCHES_PER_TOKEN

    image_budget = Admission(1 << 20, 1 << 20)
    image_budget._charge_images([b"raw"], config)
    patches = 4 * PATCHES_PER_TOKEN
    assert image_budget.pixels_charged == patches * PATCH_PIXELS
    assert image_budget.bytes_charged == patches * PATCH_BYTES
    tiny = Admission(1 << 20, 10)
    verdict = tiny._charge_images([b"raw"], config)
    assert not verdict.admitted and verdict.fatal
    assert verdict.reason == "raw or resized media budget"
    assert budget.stats()["rejections"] == {"raw bytes or pixels budget": 1}
    assert tiny.stats()["rejections"] == {"raw or resized media budget": 1}
    assert tiny.stats()["pixels_charged"] == patches * PATCH_PIXELS


@pytest.mark.parametrize("cap", [None, 2])
def test_workers_stats_tracks_timing_inflight_rejections_and_budget(monkeypatch, cap):
    _patch_workers(monkeypatch)
    local = {"text": _stream(SimpleNamespace(resolution_policy=None))}
    cfg = _cfg(num_workers=cap, prefetch=2)
    workers = Workers(local, cfg, list(range(4)))
    try:
        (pool,) = _FakeExecutor.instances
        assert pool.max_workers == 2
        pool.results = [
            _Future(("result", "a"), delay=0.005),
            _Future(("result", "b"), delay=0.005),
            _Future(exc=ValueError("raw bytes or pixels budget")),
        ]
        jobs = [("text", (0,), 1, None) for _ in range(3)]
        delivered = workers.ordered(jobs)
        assert next(delivered) == ("result", "a")
        assert next(delivered) == ("result", "b")
        with pytest.raises(ValueError, match="raw bytes or pixels budget"):
            next(delivered)
        stats = workers.stats()
        task = stats["tasks"]["tokenize"]
        assert task["submitted"] == 3
        assert task["completed"] == 2
        assert task["failed"] == 1
        assert task["cancelled"] == 0
        assert task["in_flight"] == 0
        assert task["peak_in_flight"] == 2
        assert task["total_seconds"] > 0
        assert task["max_seconds"] > 0
        assert task["mean_seconds"] == pytest.approx(task["total_seconds"] / 3)
        assert task["rejections"] == {"raw bytes or pixels budget": 1}
        assert stats["stages"]["_run"]["submitted"] == 3
        assert stats["stages"]["_run"]["completed"] == 2
        assert stats["stages"]["_run"]["failed"] == 1
        assert stats["rejections"]["raw bytes or pixels budget"] == 1
        assert stats["rejection_rate"] == pytest.approx(1 / 3)
        assert stats["prefetch"] == {"depth": 2, "pending": 0, "peak_pending": 2}
        assert stats["wait"]["calls"] == 3
        assert stats["wait"]["total_seconds"] > 0
        assert stats["wait"]["mean_seconds"] > 0
        pool_stat = stats["pools"]["tokenize"]
        assert pool_stat["workers"] == 2 and pool_stat["cores"] == 4
        assert pool_stat["in_flight"] == 0 and pool_stat["peak_in_flight"] == 2
        assert stats["budget"]["jobs_admitted"] == 3
        assert stats["budget"]["jobs_rejected"] == 0
        assert stats["budget"]["bytes_charged"] == 3 * (256 + 64)
        assert stats["budget"]["pixels_charged"] == 0
    finally:
        workers.close()


def test_workers_budget_rejection_stats(monkeypatch):
    _patch_workers(monkeypatch)
    local = {"text": _stream(SimpleNamespace(resolution_policy=None))}
    cfg = _cfg(num_workers=1, prefetch=1, max_bytes=1 << 10)
    workers = Workers(local, cfg, list(range(2)))
    try:
        job = ("text", (0, 1), 100, None)
        with pytest.raises(ValueError, match="worker payload budget"):
            list(workers.ordered([job]))
        stats = workers.stats()
        assert stats["budget"]["jobs_admitted"] == 0
        assert stats["budget"]["jobs_rejected"] == 1
        assert stats["budget"]["bytes_charged"] == 0
        assert stats["rejections"] == {"worker payload budget": 1}
        assert stats["tasks"]["tokenize"]["submitted"] == 0
        assert stats["tasks"]["tokenize"]["in_flight"] == 0
    finally:
        workers.close()
