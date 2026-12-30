"""CPU-domain derivation, pinning and pipeline prefetch configuration tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from titaninfra.config import StreamConfig
from titaninfra.data import cpu_affinity
from titaninfra.data.cpu_affinity import (
    WORKER_PROCESS_BYTES,
    CpuTopology,
    _cpu_quota,
    allocate_workers,
    bind_current_thread,
    bind_process_threads,
    cpu_topology,
    is_multimodal_stream,
    partition,
    plan_worker_cpu,
    rank_cpu_budget,
    restore_process_threads,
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
    multimodal_only = plan_worker_cpu(84, dp_size=4, rank=2, has_text=False, has_multimodal=True, multimodal_ratio=3.0)
    assert multimodal_only.normal_cpus == ()
    assert multimodal_only.multimodal_cpus == multimodal_only.rank_cpus


@pytest.mark.parametrize("depth", [1, 64])
def test_worker_allocation_uses_local_task_domains_and_leaves_trainer_headroom(depth):
    def automatic(plan):
        return allocate_workers(plan, num_workers=None, prefetch=depth, available_bytes=64 << 30)

    assert automatic(plan_worker_cpu(16)) == (min(depth, 15), 0, "auto_text")
    assert automatic(plan_worker_cpu(16, has_text=False, has_multimodal=True)) == (0, 15, "auto_decode")
    assert automatic(plan_worker_cpu(1)) == (0, 0, "cpu_limit")
    # The same recipe sees two cores on the first rank and three on the second.
    first, second = (plan_worker_cpu(5, dp_size=2, rank=r, has_multimodal=True) for r in range(2))
    assert automatic(first) == (0, 0, "cpu_limit")
    assert automatic(second) == (1, 1, "auto_split")
    assert automatic(plan_worker_cpu(16, has_multimodal=True)) == (1, 8, "auto_split")


def test_auto_text_uses_only_its_local_quota_and_available_memory():
    domains = [list(range(16))] * 2
    facts = [CpuTopology(quota=8, preferred_cpus=tuple(range(8, 16))), CpuTopology(quota=8)]
    local = partition(domains, 0, topology=facts)
    assert local == [8, 9, 10, 11]
    plan = plan_worker_cpu(local)

    def bind(slots):
        return allocate_workers(plan, num_workers=None, prefetch=4, available_bytes=slots * WORKER_PROCESS_BYTES)

    assert bind(4) == (3, 0, "auto_text")
    assert bind(2) == (2, 0, "memory_limit")
    assert bind(0) == (0, 0, "memory_limit")


def test_host_quota_respects_nested_and_namespaced_cgroups(tmp_path):
    membership = tmp_path / "membership"
    membership.write_text("0::/jobs/grain\n")
    job = tmp_path / "jobs"
    (job / "grain").mkdir(parents=True)
    (tmp_path / "cpu.max").write_text("max 100000")
    assert _cpu_quota(tmp_path, membership) is None
    (job / "cpu.max").write_text("350000 100000")
    (job / "grain/cpu.max").write_text("800000 100000")
    assert _cpu_quota(tmp_path, membership) == 3
    (job / "grain/cpu.max").write_text("50000 100000")
    assert _cpu_quota(tmp_path, membership) == 0

    membership.write_text("4:cpu,cpuacct:/jobs/grain\n")
    cpu = tmp_path / "cpu"
    cpu.mkdir()
    (cpu / "cpu.cfs_period_us").write_text("50000")
    (cpu / "cpu.cfs_quota_us").write_text("200000")
    assert _cpu_quota(tmp_path, membership) == 4
    (cpu / "cpu.cfs_period_us").write_text("0")
    assert _cpu_quota(tmp_path, membership) == 0


def test_cpu_topology_uses_selected_gpu_and_intersects_launcher_mask(monkeypatch):
    from torch import cuda
    from torch.numa import binding

    monkeypatch.setattr(cpu_affinity, "_cpu_quota", lambda: 5)
    monkeypatch.setattr(cpu_affinity.os, "sched_getaffinity", lambda rank: {1, 5, 6}, raising=False)
    monkeypatch.setattr(cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(cuda, "current_device", lambda: 3)
    monkeypatch.setattr(binding, "_get_numa_node_index_for_device_index", lambda device_index: {3: 1}[device_index])
    monkeypatch.setattr(binding, "_get_allowed_logical_cpu_indices_for_numa_node", lambda numa_node_index: {5, 6, 7})
    monkeypatch.setattr(
        binding,
        "_get_logical_cpu_indices_sharing_same_physical_core_as",
        lambda logical_cpu_index: {logical_cpu_index % 4},
    )
    assert cpu_topology([1, 5, 6]) == CpuTopology(5, 1, (5, 6), (1, 1, 2))

    def missing(**kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(binding, "_get_numa_node_index_for_device_index", missing)
    monkeypatch.setattr(binding, "_get_logical_cpu_indices_sharing_same_physical_core_as", missing)
    assert cpu_topology([1, 5, 6]) == CpuTopology(quota=5)


def test_cpu_only_topology_requires_one_verified_node_across_the_affinity_mask(monkeypatch, tmp_path):
    from torch import cuda
    from torch.numa import binding

    monkeypatch.setattr(cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        binding, "_get_logical_cpu_indices_sharing_same_physical_core_as", lambda logical_cpu_index: {logical_cpu_index}
    )
    monkeypatch.setattr(cpu_affinity, "_CPU_SYSFS", tmp_path)
    monkeypatch.setattr(cpu_affinity.os, "sched_getaffinity", lambda rank: {1, 5, 6}, raising=False)
    for cpu, node in ((1, 2), (5, 2), (6, 3)):
        (tmp_path / f"cpu{cpu}" / f"node{node}").mkdir(parents=True)
    assert cpu_topology([1, 5]).numa_node == 2
    assert cpu_topology([1, 6]).numa_node is None
    assert cpu_topology([1, 7]).numa_node is None
    (tmp_path / "cpu5" / "node3").mkdir()
    assert cpu_topology([1, 5]).numa_node is None


def test_shared_quota_is_split_once_across_distinct_domains_and_resize():
    domains = [[0, 1, 2, 3], [4, 5, 6, 7]]
    facts = [CpuTopology(quota=5), CpuTopology(quota=5)]
    assert partition(domains, 0, topology=facts) == [0, 1]
    assert partition(domains, 1, topology=facts) == [4, 5, 6]
    assert partition(domains[:1], 0, topology=facts[:1]) == domains[0]
    assert partition(domains, 0, topology=[CpuTopology(quota=1)] * 2) == []
    assert partition(domains, 1, topology=[CpuTopology()] * 2) == domains[1]
    shared = [list(range(6))] * 4
    for rank, expected in enumerate(([0], [1, 2], [3], [4, 5])):
        assert partition(shared, rank, topology=[CpuTopology()] * 4) == partition(shared, rank) == expected


def test_physical_core_owners_prefer_gpu_local_cpus_within_narrow_launcher_masks():
    siblings = (0, 1, 2, 3, 0, 1, 2, 3)
    domains = [list(range(8))] * 2
    facts = [CpuTopology(4, 1, (2, 3, 6, 7), siblings), CpuTopology(4, 0, (0, 1, 4, 5), siblings)]
    assert partition(domains, 0, topology=facts) == [2, 3]
    assert partition(domains, 1, topology=facts) == [0, 1]
    assert partition(domains, 0, cores_per_rank=3, topology=facts) == [2, 3]
    # Rank 1 can use only a sibling of CPU 2. It owns that physical core
    # even though rank 0 also prefers it.
    domains[1] = [6]
    facts[1] = CpuTopology(4, 1, (6,), (2,))
    assert partition(domains, 1, topology=facts) == [6]
    assert partition(domains, 0, topology=facts) == [3, 0]


def test_physical_budget_keeps_training_siblings_and_worker_slots_local_across_ranks():
    masks = [list(range(16))] * 2
    siblings = tuple(range(8)) * 2
    facts = [
        CpuTopology(12, 1, (4, 5, 6, 7, 12, 13, 14, 15), siblings),
        CpuTopology(8, 0, (0, 1, 2, 3, 8, 9, 10, 11), siblings),
    ]
    first, second = [rank_cpu_budget(masks, rank, topology=facts) for rank in (0, 1)]
    assert first.training_cpus == (4, 5, 12, 13) and first.worker_cpus == (6, 7)
    assert second.training_cpus == (0, 1, 8, 9) and second.worker_cpus == (2, 3)
    assert first.reason is second.reason is None
    assert first.training_cores == second.training_cores == 2
    # A lower-numbered sibling outside the external mask is never a binding target.
    masks[1] = [12, 13, 14, 15]
    facts[1] = CpuTopology(8, 1, tuple(masks[1]), (4, 5, 6, 7))
    narrow = rank_cpu_budget(masks, 1, topology=facts)
    assert narrow.training_cpus == (12, 13) and narrow.worker_cpus == (14, 15)
    other = rank_cpu_budget(masks, 0, topology=facts)
    assert {cpu % 8 for cpu in other.training_cpus + other.worker_cpus} == {0, 1, 2, 3}


@pytest.mark.parametrize(("cores", "reserved", "decode"), [(4, 2, 1), (8, 2, 4), (16, 4, 8)])
def test_physical_isolation_leaves_text_capacity_and_charges_trainer_only_once(cores, reserved, decode):
    domain = tuple(range(cores))
    budget = rank_cpu_budget([domain], 0, topology=[CpuTopology(physical_cores=domain)])
    assert budget.reason is None and budget.training_cores == reserved
    normal, images = split_worker_cpus(
        budget.worker_cpus, has_text=True, has_multimodal=True, reserved=budget.training_cores,
    )
    plan = cpu_affinity.RankCpuPlan(budget.worker_cpus, normal, images)
    assert allocate_workers(
        plan, num_workers=None, prefetch=1, available_bytes=64 << 30, isolated=True,
    ) == (1, decode, "auto_split")
    assert set(normal).isdisjoint(images)
    assert set(normal + images).isdisjoint(budget.training_cpus)
    assert set(normal + images + budget.training_cpus) == set(domain)


def test_shared_fallback_keeps_launch_affinity_under_quota_unknown_smt_and_inconsistent_siblings():
    launch = tuple(range(12))
    masks = [launch, launch]
    for facts, reason in (
        ([CpuTopology(7, physical_cores=launch)] * 2, "limited_cores"),
        ([CpuTopology(9), CpuTopology(9, physical_cores=launch)], "unknown_topology"),
        ([CpuTopology(9, physical_cores=(0, 1))] * 2, "unknown_topology"),
        ([CpuTopology(12, physical_cores=launch), CpuTopology(12, physical_cores=launch[::-1])], "inconsistent_topology"),
    ):
        for rank in (0, 1):
            budget = rank_cpu_budget(masks, rank, topology=facts)
            assert budget.reason == reason and budget.training_cores == 0
            assert budget.training_cpus == launch
            assert budget.worker_cpus == tuple(partition(masks, rank, topology=facts))
    assert not rank_cpu_budget([launch], 0, topology=[CpuTopology(0, physical_cores=launch)]).worker_cpus


def test_bind_helpers_preserves_external_pins_and_only_restores_owned_changes(monkeypatch):
    launch = {0, 1, 2, 3}
    external = {2: {1, 2}, 3: {0}, 4: {3}, 5: {0, 7}, 6: {7}}
    masks = {1: launch, **external, 7: launch, 8: launch}
    attempts = []

    def set_mask(tid, cpus):
        attempts.append(tid)
        if tid == 8:
            raise PermissionError
        masks[tid] = set(cpus)

    monkeypatch.setattr(cpu_affinity, "_thread_ids", lambda: tuple(masks))
    monkeypatch.setattr(cpu_affinity.os, "sched_getaffinity", lambda tid: masks[tid], raising=False)
    monkeypatch.setattr(cpu_affinity.os, "sched_setaffinity", set_mask, raising=False)
    changed = {}
    assert bind_process_threads([0, 1], launcher_cpus=range(4), changed=changed) == (3, 8)
    # A pre-bound subset counts as verified. Partial overlaps and foreign
    # masks remain untouched, even if intersecting the new compute cores.
    assert attempts == [1, 7, 8]
    assert masks == {1: {0, 1}, **external, 7: {0, 1}, 8: launch}
    assert changed == {1: (0, 1, 2, 3), 7: (0, 1, 2, 3)}
    masks[1] = {0}  # Another owner narrowed the mask after setup.
    assert restore_process_threads(changed, cpus=(0, 1)) == (1, 2)
    assert masks[1] == {0} and masks[7] == launch
    assert attempts == [1, 7, 8, 7]


def test_lazy_worker_may_switch_only_the_inherited_training_mask_inside_launch_domain(monkeypatch):
    masks = {0: {0, 1}, 1: {0}, 2: {1, 2}}
    monkeypatch.setattr(cpu_affinity, "_thread_ids", lambda: tuple(masks))
    monkeypatch.setattr(cpu_affinity.os, "sched_getaffinity", lambda tid: masks[tid], raising=False)
    monkeypatch.setattr(cpu_affinity.os, "sched_setaffinity", lambda tid, cpus: masks.update({tid: set(cpus)}), raising=False)
    assert bind_process_threads([2, 3], launcher_cpus=range(4), inherited_cpus=(0, 1)) == (2, 3)
    assert masks == {0: {2, 3}, 1: {0}, 2: {2}}
    assert not bind_current_thread([0, 1])
    assert bind_current_thread([0, 1], launcher_cpus=range(4), inherited_cpus=[2, 3])
    with pytest.raises(ValueError, match="launcher"):
        bind_process_threads([4], launcher_cpus=range(4), inherited_cpus=(0, 1))
    monkeypatch.delattr(cpu_affinity.os, "sched_setaffinity")
    assert bind_process_threads([0], launcher_cpus=range(4)) == (0, 0)
    assert not bind_current_thread([0])


def test_worker_allocation_preserves_explicit_caps_per_active_pool():
    plan = plan_worker_cpu(8, has_multimodal=True)
    assert allocate_workers(plan, num_workers=0, prefetch=2, available_bytes=0) == (0, 0, "explicit_inline")
    assert allocate_workers(plan, num_workers=3, prefetch=1, available_bytes=16 << 30) == (3, 3, "explicit_cap")
    assert allocate_workers(plan, num_workers=64, prefetch=1, available_bytes=16 << 30) == (4, 4, "cpu_limit")
    single = plan_worker_cpu(1)
    assert allocate_workers(single, num_workers=1, prefetch=2, available_bytes=2 << 30) == (1, 0, "explicit_cap")
    for invalid in (False, -1, 1.5, 65):
        with pytest.raises(ValueError, match="num_workers"):
            allocate_workers(plan, num_workers=invalid, prefetch=2, available_bytes=16 << 30)
    for depth in (True, 0, 65):
        with pytest.raises(ValueError, match="prefetch"):
            allocate_workers(plan, num_workers=None, prefetch=depth, available_bytes=16 << 30)


@pytest.mark.parametrize("limit", [None, 4])
def test_worker_allocation_shares_memory_across_pools_and_rebinds(limit):
    plan = plan_worker_cpu(8, has_multimodal=True)

    def bind(available):
        return allocate_workers(plan, num_workers=limit, prefetch=4, available_bytes=available)

    assert bind(2 * WORKER_PROCESS_BYTES - 1) == (0, 0, "memory_limit")
    assert bind(2 * WORKER_PROCESS_BYTES) == (1, 1, "memory_limit")
    text, decode, reason = bind(3 * WORKER_PROCESS_BYTES)
    assert text and decode and text + decode == 3 and reason == "memory_limit"
    assert bind(0) == (0, 0, "memory_limit")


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
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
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
    monkeypatch.setattr(grain_workers, "_available_host_bytes", lambda: 1 << 40)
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
    from titaninfra.config import TrainConfig

    cfg = make_test_train_config()
    assert cfg.prefetch_depth == 2
    retired = {"num_workers": 1, "worker_cpu_cores": 4, "multimodal_worker_cpu_ratio": 1.0}
    assert retired.keys().isdisjoint(TrainConfig.model_fields)
    assert retired.keys().isdisjoint(cfg.model_dump())
    for key, value in retired.items():
        with pytest.raises(ValidationError, match=rf"Remove train\.{key}"):
            make_test_train_config(**{key: value})
    restored = TrainConfig.from_manifest(cfg.model_dump() | retired | {"prefetch_depth": 8})
    assert restored.prefetch_depth == 8
    assert retired.keys().isdisjoint(restored.model_dump())

    for depth in (1, 8, 64):
        assert make_test_train_config(prefetch_depth=depth).prefetch_depth == depth
    for bad in (0, 65):
        with pytest.raises(ValidationError):
            make_test_train_config(prefetch_depth=bad)


def test_prefetch_factor_only_in_archived_train_sections():
    from tests.conftest import make_test_train_config
    from titaninfra.config import TrainConfig

    cfg = make_test_train_config()
    assert "prefetch_factor" not in TrainConfig.model_fields
    assert "prefetch_factor" not in cfg.model_dump()
    for stale in ({"prefetch_factor": None}, {"prefetch_factor": 5}, {"prefetch_factor": 5, "prefetch_depth": 5}):
        with pytest.raises(ValidationError, match="prefetch_factor.*prefetch_depth"):
            make_test_train_config(**stale)
    saved = cfg.model_dump() | {"prefetch_factor": 5}
    assert TrainConfig.from_manifest(saved).prefetch_depth == 5
    assert TrainConfig.from_manifest(saved | {"prefetch_depth": 5}).prefetch_depth == 5
    assert TrainConfig.from_manifest(saved | {"prefetch_factor": 64}).prefetch_depth == 64
    with pytest.raises(ValueError, match="prefetch"):
        TrainConfig.from_manifest(saved | {"prefetch_depth": 9})
    with pytest.raises(ValueError, match="prefetch"):
        TrainConfig.from_manifest(saved | {"prefetch_factor": 65})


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
    monkeypatch.setattr(grain_loader, "cpu_topology", lambda cpus: CpuTopology())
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
