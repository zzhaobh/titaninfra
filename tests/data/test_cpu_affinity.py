"""CPU-domain derivation, pinning and pipeline prefetch configuration tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from titaninfra.config import StreamConfig
from titaninfra.data.cpu_affinity import (
    is_multimodal_stream,
    partition,
    plan_worker_cpu,
    split_worker_cpus,
)


def test_auto_cpu_quota_from_cpus_gpus_ratio():
    expected = {
        0.5: (14, 7),
        1.0: (11, 10),
        2.0: (7, 14),
    }
    for ratio, (normal, multimodal) in expected.items():
        for rank in range(4):
            plan = plan_worker_cpu(
                84,
                dp_size=4,
                rank=rank,
                has_text=True,
                has_multimodal=True,
                multimodal_ratio=ratio,
            )
            assert len(plan.rank_cpus) == 21
            assert plan.normal_cores == normal
            assert plan.multimodal_cores == multimodal
            assert set(plan.normal_cpus).isdisjoint(plan.multimodal_cpus)
            assert set(plan.normal_cpus) | set(plan.multimodal_cpus) == set(plan.rank_cpus)


def test_single_modality_keeps_full_rank_domain():
    text_only = plan_worker_cpu(84, dp_size=4, rank=2, has_text=True, has_multimodal=False)
    assert text_only.rank_cpus == tuple(range(42, 63))
    assert text_only.normal_cpus == text_only.rank_cpus
    assert text_only.multimodal_cpus == ()
    multimodal_only = plan_worker_cpu(
        84, dp_size=4, rank=2, has_text=False, has_multimodal=True, multimodal_ratio=3.0
    )
    assert multimodal_only.normal_cpus == ()
    assert multimodal_only.multimodal_cpus == multimodal_only.rank_cpus


def test_rank_domains_are_disjoint_across_gpus():
    for cpu_count, dp_size in ((84, 4), (86, 4), (8, 4)):
        plans = [
            plan_worker_cpu(
                cpu_count,
                dp_size=dp_size,
                rank=rank,
                has_text=True,
                has_multimodal=True,
                multimodal_ratio=1.5,
            )
            for rank in range(dp_size)
        ]
        all_normal = [cpu for plan in plans for cpu in plan.normal_cpus]
        all_multimodal = [cpu for plan in plans for cpu in plan.multimodal_cpus]
        assert len(set(all_normal) | set(all_multimodal)) == cpu_count
        assert set(all_normal).isdisjoint(all_multimodal)
        for left in range(dp_size):
            for right in range(left + 1, dp_size):
                assert set(plans[left].rank_cpus).isdisjoint(plans[right].rank_cpus)


def test_multiple_multimodal_streams_share_disjoint_domain():
    streams = {
        "text": SimpleNamespace(resolution_policy=None),
        "vision-text": SimpleNamespace(resolution_policy=object()),
        "vision-messages": SimpleNamespace(resolution_policy=object()),
    }
    roles = {sid: is_multimodal_stream(config) for sid, config in streams.items()}
    assert roles == {"text": False, "vision-text": True, "vision-messages": True}
    normal, multimodal = split_worker_cpus(
        list(range(21)),
        has_text=any(not role for role in roles.values()),
        has_multimodal=any(roles.values()),
        multimodal_ratio=1.0,
    )
    assert set(normal).isdisjoint(multimodal)
    assert set(normal) | set(multimodal) == set(range(21))
    assert len(normal) == 11 and len(multimodal) == 10


def test_explicit_cores_override_auto_derivation():
    plans = [
        plan_worker_cpu(
            84,
            dp_size=4,
            rank=rank,
            has_text=True,
            has_multimodal=True,
            multimodal_ratio=1.0,
            cores_per_rank=8,
        )
        for rank in range(4)
    ]
    assert [plan.rank_cpus for plan in plans] == [
        tuple(range(0, 8)),
        tuple(range(8, 16)),
        tuple(range(16, 24)),
        tuple(range(24, 32)),
    ]
    assert all(plan.normal_cores == 4 and plan.multimodal_cores == 4 for plan in plans)
    domains = [list(range(84))] * 4
    assert partition(domains, 2, cores_per_rank=8) == list(range(16, 24))
    assert partition([[0, 1], [2, 3]], 1) == [2, 3]
    assert partition([[0, 1], [0, 1]], 1) == [1]


def test_cpu_ratio_validation_and_min_class_floor():
    normal, multimodal = split_worker_cpus(
        list(range(21)),
        has_text=True,
        has_multimodal=True,
        multimodal_ratio=10.0,
        min_per_class=4,
    )
    assert len(normal) == 4 and len(multimodal) == 17
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            split_worker_cpus(list(range(4)), has_text=True, has_multimodal=True, multimodal_ratio=bad)
    with pytest.raises(ValueError, match="two CPUs"):
        split_worker_cpus([0], has_text=True, has_multimodal=True)
    with pytest.raises(ValueError, match="exceed"):
        plan_worker_cpu(84, dp_size=4, rank=0, cores_per_rank=22)
    with pytest.raises(ValueError, match="geometry"):
        plan_worker_cpu(8, dp_size=4, rank=4)


class _Future:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value

    def cancel(self):
        return None


class _FakeExecutor:
    instances: list[_FakeExecutor] = []

    def __init__(self, max_workers, *, mp_context=None, initializer=None, initargs=()):
        self.max_workers = max_workers
        self.mp_context = mp_context
        self.initializer = initializer
        self.initargs = initargs
        self.submitted = []
        self.closed = False
        self.__class__.instances.append(self)

    def submit(self, fn, *args):
        self.submitted.append(args)
        return _Future(("result", args[1][0]))

    def shutdown(self, cancel_futures=False):
        self.closed = True


def test_workers_route_multimodal_streams_to_shared_pinned_pool(monkeypatch):
    from titaninfra.data import grain_workers

    _FakeExecutor.instances.clear()
    monkeypatch.setattr(grain_workers, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(grain_workers, "processor_key", lambda tokenizer: "key")
    local = {
        "text": SimpleNamespace(config=SimpleNamespace(resolution_policy=None), tokenizer=None),
        "mm-a": SimpleNamespace(config=SimpleNamespace(resolution_policy=object()), tokenizer=None),
        "mm-b": SimpleNamespace(config=SimpleNamespace(resolution_policy=object()), tokenizer=None),
    }
    cfg = SimpleNamespace(
        num_workers=2,
        prefetch=3,
        max_bytes=1 << 20,
        max_pixels=1 << 20,
        pinned=(),
        multimodal_worker_cpu_ratio=1.0,
    )
    workers = grain_workers.Workers(local, cfg, list(range(16)))
    normal_pool, multimodal_pool = _FakeExecutor.instances
    assert workers.pool is normal_pool and workers.multimodal_pool is multimodal_pool
    assert workers.depth == 3
    assert workers.normal_cpus == tuple(range(8))
    assert workers.multimodal_cpus == tuple(range(8, 16))
    assert normal_pool.initargs[1] == tuple(range(8))
    assert multimodal_pool.initargs[1] == tuple(range(8, 16))
    assert workers.multimodal == frozenset({"mm-a", "mm-b"})

    jobs = [
        ("text", (0, 1), 1, None),
        ("mm-a", (0, 1), 1, None),
        ("mm-b", (0, 1), 1, None),
    ]
    assert list(workers.ordered(jobs)) == [("result", "text"), ("result", "mm-a"), ("result", "mm-b")]
    assert [args[1][0] for args in normal_pool.submitted] == ["text"]
    assert [args[1][0] for args in multimodal_pool.submitted] == ["mm-a", "mm-b"]
    workers.close()
    assert normal_pool.closed and multimodal_pool.closed


@pytest.mark.parametrize(
    "config, expected_normal, expected_multimodal",
    [
        ({"resolution_policy": None}, (0, 1, 2, 3), ()),
        ({"resolution_policy": object()}, (), (0, 1, 2, 3)),
    ],
)
def test_workers_single_modality_keeps_shared_pool(monkeypatch, config, expected_normal, expected_multimodal):
    from titaninfra.data import grain_workers

    _FakeExecutor.instances.clear()
    monkeypatch.setattr(grain_workers, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(grain_workers, "processor_key", lambda tokenizer: "key")
    local = {"s": SimpleNamespace(config=SimpleNamespace(**config), tokenizer=None)}
    cfg = SimpleNamespace(
        num_workers=1,
        prefetch=2,
        max_bytes=1 << 20,
        max_pixels=1 << 20,
        pinned=(),
        multimodal_worker_cpu_ratio=2.0,
    )
    workers = grain_workers.Workers(local, cfg, list(range(4)))
    assert workers.normal_cpus == expected_normal
    assert workers.multimodal_cpus == expected_multimodal
    (pool,) = _FakeExecutor.instances
    assert workers.pool is pool
    assert pool.initargs[1] == tuple(range(4))
    workers.close()


def test_train_config_prefetch_and_cpu_fields():
    from tests.conftest import make_test_train_config
    from titaninfra.config.train import resolve_prefetch_depth

    cfg = make_test_train_config()
    assert cfg.prefetch_depth == 2
    assert cfg.multimodal_worker_cpu_ratio == 1.0
    assert cfg.worker_cpu_cores is None
    assert resolve_prefetch_depth(cfg) == 2

    explicit = make_test_train_config(prefetch_depth=8)
    assert resolve_prefetch_depth(explicit) == 8
    legacy = make_test_train_config(prefetch_factor=5)
    assert resolve_prefetch_depth(legacy) == 5
    both = make_test_train_config(prefetch_factor=5, prefetch_depth=5)
    assert resolve_prefetch_depth(both) == 5
    with pytest.raises(ValidationError, match="prefetch_depth=9.*prefetch_factor=5"):
        make_test_train_config(prefetch_factor=5, prefetch_depth=9)
    with pytest.raises(ValidationError, match="prefetch_factor=65"):
        make_test_train_config(prefetch_factor=65)
    assert resolve_prefetch_depth(make_test_train_config(prefetch_factor=64)) == 64
    for bad in (0, 65):
        with pytest.raises(ValidationError):
            make_test_train_config(prefetch_depth=bad)
    with pytest.raises(ValidationError):
        make_test_train_config(multimodal_worker_cpu_ratio=0)
    with pytest.raises(ValidationError):
        make_test_train_config(worker_cpu_cores=0)


class _Text:
    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        return list(map(ord, text))


def _grain_config(tmp_path, **kwargs):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from titaninfra.data.grain_loader import GrainLoader

    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({"text": ["abcd", "xyz", "abc", "wxyz"] * 2}), path)
    stream = StreamConfig(
        local=str(path),
        stream_id="x",
        tokenizer_name="test",
        add_bos_eos=False,
        pack_strategy="no_pack",
    )
    return GrainLoader.Config(
        streams=[stream],
        processors=[_Text],
        asset_files=[(__file__,)],
        label_vocab_size=256,
        steps=1,
        shuffle=False,
        lookahead=1,
        num_workers=0,
        **kwargs,
    )


def test_grain_loader_cpu_override_and_prefetch_bounds(tmp_path, monkeypatch):
    from titaninfra.data import grain_loader

    monkeypatch.setattr(grain_loader, "affinity", lambda: ("host", list(range(16))))
    cfg = _grain_config(tmp_path, worker_cpu_cores=6)
    assert cfg.prefetch == 2
    dl = cfg.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        max_context_length=5,
        num_tokens_per_microbatch=5,
    )
    try:
        assert list(dl.cpus) == list(range(6))
        assert dl.workers.normal_cpus == tuple(range(6))
        assert dl.workers.multimodal_cpus == ()
    finally:
        dl.close()

    with pytest.raises(ValueError, match="invalid worker limits"):
        _grain_config(tmp_path, prefetch=65).build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            max_context_length=5,
            num_tokens_per_microbatch=5,
        )
    with pytest.raises(ValueError, match="invalid multimodal worker cpu ratio"):
        _grain_config(tmp_path, multimodal_worker_cpu_ratio=0).build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            max_context_length=5,
            num_tokens_per_microbatch=5,
        )
    with pytest.raises(ValueError, match="exceed"):
        _grain_config(tmp_path, worker_cpu_cores=17).build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            max_context_length=5,
            num_tokens_per_microbatch=5,
        )


def test_image_decode_pool_optional_cpu_binding_and_prefetch(monkeypatch):
    from titaninfra.data.multimodal import decode_pool

    bound = []
    monkeypatch.setattr(decode_pool, "bind_current_thread", lambda cpus: bound.append(tuple(cpus)))
    monkeypatch.setattr(decode_pool, "preprocess_image", lambda raw, **kwargs: (raw, None))
    assert decode_pool.default_workers(list(range(21))) == 8
    assert decode_pool.default_workers(list(range(4))) == 2
    pool = decode_pool.ImageDecodePool(workers=2, prefetch=3, cpus=[4, 5])
    with pool:
        assert pool._submit_one(b"x").result() == (b"x", None)
    assert bound and all(cpus == (4, 5) for cpus in bound)
    assert pool._prefetch == 3
    with pytest.raises(ValueError):
        decode_pool.ImageDecodePool(prefetch=0)
    with pytest.raises(ValueError):
        decode_pool.ImageDecodePool(cpus=[])
