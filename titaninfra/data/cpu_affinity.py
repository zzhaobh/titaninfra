"""Shared CPU-domain partition and worker affinity allocation by CPU task type.

CPU domains are allocated by the two compute-heavy task classes rather than by
data stream: tokenization tasks (text rendering, template/label construction,
packing) and multimodal decode tasks (raw image/video bytes to preprocessed
pixels and grids). Host CPUs are divided into disjoint rank domains (one per
local DP rank / GPU). A rank that has both task classes splits its domain
between the tokenization pool and the shared multimodal decode pool according
to a configurable core ratio; a pure tokenization rank keeps the whole domain.
"""

from __future__ import annotations

import math
import os
import socket
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MULTIMODAL_WORKER_CPU_RATIO = 1.0
_CPU_SYSFS = Path("/sys/devices/system/cpu")
# Spawned Grain workers peaked near 1.6 GiB RSS in the CPU startup checks.
# Round up for process admission. Read and decode windows have separate limits.
WORKER_PROCESS_BYTES = 2 << 30


def available_cpus() -> list[int]:
    """Return the sorted CPUs available to the current process."""
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def affinity() -> tuple[str, list[int]]:
    """Return the host name and usable CPUs for CPU-domain partitioning."""
    return socket.gethostname(), available_cpus()


@dataclass(frozen=True)
class CpuTopology:
    """Host observations in affinity order. Physical IDs identify siblings, never binding targets."""

    quota: int | None = None
    numa_node: int | None = None
    preferred_cpus: tuple[int, ...] = ()
    physical_cores: tuple[int, ...] = ()


def _cpu_quota(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")) -> int | None:
    """Whole CPU equivalents allowed by the tightest visible cgroup, including parents."""
    limits = []
    try:
        if not membership.is_file():
            return None
        for line in membership.read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            if not controllers:
                mount, filename = root, "cpu.max"
            elif "cpu" in controllers.split(","):
                mount = root / "cpu" if (root / "cpu").is_dir() else root / controllers
                filename = "cpu.cfs_quota_us"
            else:
                continue
            # A cgroup namespace may expose only the mount root.
            group = mount / path.lstrip("/")
            if ".." in group.parts:
                group = mount
            while True:
                limit = group / filename
                if limit.is_file():
                    if controllers:
                        quota = limit.read_text().strip()
                        period = (group / "cpu.cfs_period_us").read_text()
                    else:
                        quota, period = limit.read_text().split()
                    if quota not in ("-1", "max"):
                        limits.append(max(0, int(quota) // int(period)))
                if group == mount:
                    break
                group = group.parent
    except (OSError, ValueError, ZeroDivisionError):
        return 0
    return min(limits, default=None)


def _affinity_numa_node(cpus: Sequence[int]) -> int | None:
    """Return the sole NUMA node proven by every CPU in the launcher's mask."""
    node = None
    try:
        for cpu in cpus:
            (entry,) = (_CPU_SYSFS / f"cpu{cpu}").glob("node[0-9]*")
            current = int(entry.name[4:])
            if not entry.is_dir() or (node is not None and current != node):
                return None
            node = current
    except (OSError, ValueError):
        return None
    return node


def cpu_topology(cpus: Sequence[int]) -> CpuTopology:
    """Observe TorchTitan's existing device placement without changing process affinity."""
    quota = _cpu_quota()
    if not cpus or not hasattr(os, "sched_getaffinity"):
        return CpuTopology(quota)
    # Use the same NUMA discovery as torchrun. Loader startup can also run
    # on a CPU-only host or before the training engine has selected a GPU.
    try:
        from torch import cuda
        from torch.numa import binding
    except ImportError:
        return CpuTopology(quota, _affinity_numa_node(cpus))
    try:
        siblings = binding._get_logical_cpu_indices_sharing_same_physical_core_as
        cores = tuple(min(siblings(logical_cpu_index=c)) for c in cpus)
    except (AttributeError, OSError, RuntimeError, ValueError):
        cores = ()
    if not cuda.is_initialized():
        return CpuTopology(quota, _affinity_numa_node(cpus), physical_cores=cores)
    try:
        node = binding._get_numa_node_index_for_device_index(device_index=cuda.current_device())
        local = binding._get_allowed_logical_cpu_indices_for_numa_node(numa_node_index=node)
        return CpuTopology(quota, node, tuple(c for c in cpus if c in local), cores)
    except (AttributeError, OSError, RuntimeError, ValueError):
        return CpuTopology(quota, physical_cores=cores)


def _bind_thread(
    tid: int, target: set[int], inherited: set[int], changed: dict[int, tuple[int, ...]] | None = None,
    *, launch: set[int] | None = None,
) -> bool:
    """Preserve trainer helper pins. Only a known inherited training mask may change domains."""
    current = os.sched_getaffinity(tid)
    if changed is not None and current != launch:
        # The training process also owns externally placed communication
        # helpers. A partial overlap does not authorize taking any CPUs away.
        return current <= target
    if launch is not None and not current <= launch:
        return False
    allowed = target if current == inherited else current & target
    if not allowed:
        return False
    if current != allowed:
        os.sched_setaffinity(tid, allowed)
        if changed is not None:
            changed.setdefault(tid, tuple(sorted(current)))
    return os.sched_getaffinity(tid) == allowed


def bind_current_thread(
    cpus: Sequence[int], *, launcher_cpus: Sequence[int] | None = None, inherited_cpus: Sequence[int] = (),
) -> bool:
    """Bind the calling thread inside its launcher mask, preserving narrower external pins."""
    target = set(cpus)
    if not target:
        raise ValueError("empty CPU binding set")
    if not hasattr(os, "sched_setaffinity") or not hasattr(os, "sched_getaffinity"):
        return False
    launch = None if launcher_cpus is None else set(launcher_cpus)
    inherited = set(inherited_cpus)
    if launch is not None and (not target <= launch or not inherited <= launch):
        raise ValueError("CPU binding exceeds launcher affinity")
    if inherited and launch is None:
        raise ValueError("switching an inherited binding requires launcher affinity")
    try:
        return _bind_thread(0, target, inherited, launch=launch)
    except OSError:
        return False


def _thread_ids() -> tuple[int, ...]:
    """Enumerate only this Linux process. Threads can disappear during a snapshot."""
    try:
        return tuple(int(entry.name) for entry in Path("/proc/self/task").iterdir() if entry.name.isdecimal())
    except OSError:
        return ()


def bind_process_threads(
    cpus: Sequence[int],
    *,
    launcher_cpus: Sequence[int],
    inherited_cpus: Sequence[int] = (),
    changed: dict[int, tuple[int, ...]] | None = None,
) -> tuple[int, int]:
    """Return verified and observed TID counts. Empty observations leave coverage unknown."""
    target, inherited, launch = set(cpus), set(inherited_cpus), set(launcher_cpus)
    if not target or not target <= launch or not inherited <= launch:
        raise ValueError("invalid CPU binding inside launcher affinity")
    if not hasattr(os, "sched_setaffinity") or not hasattr(os, "sched_getaffinity"):
        return 0, 0
    tids = _thread_ids()
    bound = 0
    for tid in tids:
        try:
            bound += _bind_thread(tid, target, inherited, changed, launch=launch)
        except OSError:
            # Keep an unavailable or disappearing helper in the coverage denominator.
            continue
    return bound, len(tids)


def restore_process_threads(
    changed: dict[int, tuple[int, ...]], *, cpus: Sequence[int],
) -> tuple[int, int]:
    """Restore only surviving helpers that still have the masks assigned here."""
    eligible = set(_thread_ids()).intersection(changed)
    restored = 0
    for tid in eligible:
        previous = set(changed[tid])
        try:
            if os.sched_getaffinity(tid) == previous.intersection(cpus):
                os.sched_setaffinity(tid, previous)
                restored += os.sched_getaffinity(tid) == previous
        except OSError:
            continue
    return restored, len(eligible)


def is_multimodal_stream(config: object) -> bool:
    """Return whether a stream config produces multimodal decode tasks."""
    return getattr(config, "resolution_policy", None) is not None


def _validate_ratio(ratio: float) -> None:
    if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("multimodal_worker_cpu_ratio must be a positive finite number")


def _share(total: int, rank: int, peers: int) -> int:
    """Number of items in the rank's proportional slice, including any remainder."""
    return total * (rank + 1) // peers - total * rank // peers


def _rank_domains(
    domains: Sequence[Sequence[int]],
    rank: int,
    *,
    cores_per_rank: int | None = None,
    topology: Sequence[CpuTopology] | None = None,
) -> tuple[list[list[int]], dict[int, int], str | None]:
    """Slice one host's CPU domains into disjoint per-rank CPU lists.

    Equal domains share a slice by rank index. With host observations,
    respect narrower masks first, then prefer distinct GPU-local cores.
    """
    if not 0 <= rank < len(domains):
        raise ValueError("invalid CPU rank")
    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for peer, domain in enumerate(domains):
        groups[tuple(domain)].append(peer)
    cpus = domains[rank]
    peers = groups[tuple(cpus)]
    if cores_per_rank is not None:
        if type(cores_per_rank) is not int or cores_per_rank < 1:
            raise ValueError("invalid worker CPU core override")
        if cores_per_rank * len(peers) > len(cpus):
            raise ValueError("worker CPU cores exceed available CPU domain")
    if topology is None:
        if any(set(value).intersection(cpus) and value != cpus for value in domains):
            raise ValueError("overlapping CPU domains")
        topology = [CpuTopology()] * len(domains)

    quota = min((t.quota for t in topology if t.quota is not None), default=None)
    physical: dict[int, int] = {}
    reason = None
    for domain, facts in zip(domains, topology, strict=True):
        if not facts.physical_cores or len(domain) != len(facts.physical_cores):
            reason = "unknown_topology"
            continue
        for cpu, core in zip(domain, facts.physical_cores, strict=True):
            if cpu in physical and physical[cpu] != core:
                reason = "inconsistent_topology"
            physical[cpu] = core
    assigned: list[list[int]] = [[] for _ in domains]
    used: set[int] = set()
    for mask in sorted(groups, key=len):
        # Store an allowed logical CPU for each physical core, even when
        # the lower numbered sibling is outside this launcher's mask.
        choices: dict[int, int] = {}
        for cpu in mask:
            core = physical.get(cpu, cpu)
            if core not in used:
                choices.setdefault(core, cpu)
        capacity = len(choices)
        for i, peer in enumerate(groups[mask]):
            count = _share(capacity, i, len(groups[mask]))
            if cores_per_rank is not None:
                count = min(count, cores_per_rank)
            if quota is not None:
                count = min(count, _share(quota, peer, len(domains)))
            local = set(topology[peer].preferred_cpus)
            selected = sorted(choices, key=lambda core: choices[core] not in local)[:count]
            assigned[peer] = [choices[core] for core in selected]
            used.update(selected)
            for core in selected:
                del choices[core]
    return assigned, physical, reason


def partition(
    domains: Sequence[Sequence[int]],
    rank: int,
    *,
    cores_per_rank: int | None = None,
    topology: Sequence[CpuTopology] | None = None,
) -> Sequence[int]:
    """Return this rank's bounded domain, using one allowed logical CPU per physical core."""
    assigned, _, _ = _rank_domains(domains, rank, cores_per_rank=cores_per_rank, topology=topology)
    return assigned[rank]


@dataclass(frozen=True, slots=True)
class RankCpuBudget:
    """Separate trainer and worker masks. A reason marks bounded shared placement."""

    training_cpus: tuple[int, ...]
    worker_cpus: tuple[int, ...]
    reason: str | None = None
    training_cores: int = 0


def rank_cpu_budget(
    domains: Sequence[Sequence[int]],
    rank: int,
    *,
    cores_per_rank: int | None = None,
    topology: Sequence[CpuTopology] | None = None,
) -> RankCpuBudget:
    """Reserve training and communication cores with no cross-rank SMT overlap."""
    assigned, physical, reason = _rank_domains(domains, rank, cores_per_rank=cores_per_rank, topology=topology)
    launch = tuple(domains[rank])
    slots = tuple(assigned[rank])
    # A peer retaining its inherited mask can overlap another rank's workers.
    # Every rank on the host must have verified, consistent sibling identities.
    if reason:
        return RankCpuBudget(launch, slots, reason)
    # Budget two physical cores each for compute/communication and mixed
    # preparation. Keep the old inline and single-pool behavior on tight hosts.
    if any(len(part) < 4 for part in assigned):
        return RankCpuBudget(launch, slots, "limited_cores")
    reserve = max(2, (len(slots) + 3) // 4)
    training = {physical[cpu] for cpu in slots[:reserve]}
    # Expand SMT only inside the observed launch domain. Data workers each
    # receive a single logical CPU, so extra siblings never create extra slots.
    trainer = tuple(cpu for cpu in launch if physical[cpu] in training)
    return RankCpuBudget(trainer, slots[reserve:], training_cores=reserve)


def split_worker_cpus(
    cpus: Sequence[int],
    *,
    has_text: bool,
    has_multimodal: bool,
    multimodal_ratio: float = DEFAULT_MULTIMODAL_WORKER_CPU_RATIO,
    min_per_class: int = 1,
    reserved: int = 0,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Split one rank CPU domain into tokenization and decode task domains.

    Returns ``(normal_cpus, multimodal_cpus)``. ``has_text`` states that the
    rank has tokenization tasks and ``has_multimodal`` that it has multimodal
    decode tasks; a rank with only one task class keeps the whole domain.
    Ranks with both classes split it so that
    ``len(multimodal_cpus) / len(normal_cpus)`` approximates
    ``multimodal_ratio`` while each class keeps at least ``min_per_class``
    cores.
    """
    _validate_ratio(multimodal_ratio)
    if type(min_per_class) is not int or min_per_class < 1:
        raise ValueError("min_per_class must be a positive integer")
    if type(reserved) is not int or reserved < 0:
        raise ValueError("reserved training cores must be a nonnegative integer")
    ordered = tuple(cpus)
    if any(type(cpu) is not int for cpu in ordered) or len(set(ordered)) != len(ordered):
        raise ValueError("invalid CPU list")
    if not has_text and not has_multimodal:
        raise ValueError("at least one worker class is required")
    if not has_multimodal:
        return ordered, ()
    if not has_text:
        return (), ordered
    total = len(ordered)
    if total < 2:
        raise ValueError("mixed text and multimodal workers require at least two CPUs per rank")
    floor = min(min_per_class, total // 2)
    # The automatic tokenizer has one runnable slot for a mixed window.
    # Deduct reserved trainer cores from surplus text capacity first.
    multimodal = int((total + reserved) * multimodal_ratio / (1.0 + multimodal_ratio))
    multimodal = max(floor, min(total - floor, multimodal))
    normal = total - multimodal
    return ordered[:normal], ordered[normal:]


def slice_for_worker(cpus: Sequence[int], index: int, count: int) -> tuple[int, ...]:
    """Slice a pool CPU domain into ``count`` disjoint per-worker CPU bundles.

    Worker ``index`` receives the contiguous slice
    ``cpus[len(cpus) * index // count : len(cpus) * (index + 1) // count]``.
    The slices are pairwise disjoint, non-empty and their union is the full
    ordered ``cpus`` domain when ``1 <= count <= len(cpus)``.
    """
    ordered = tuple(cpus)
    if any(type(cpu) is not int for cpu in ordered) or len(set(ordered)) != len(ordered):
        raise ValueError("invalid CPU list")
    if type(count) is not int or count < 1:
        raise ValueError("worker count must be a positive integer")
    if type(index) is not int or not 0 <= index < count:
        raise ValueError("worker index out of range")
    if count > len(ordered):
        raise ValueError("worker count exceeds CPU domain")
    start = len(ordered) * index // count
    stop = len(ordered) * (index + 1) // count
    return ordered[start:stop]


@dataclass(frozen=True)
class RankCpuPlan:
    """Disjoint CPU domains allocated to one rank's tokenization and decode tasks."""

    rank_cpus: tuple[int, ...]
    normal_cpus: tuple[int, ...]
    multimodal_cpus: tuple[int, ...]

    @property
    def normal_cores(self) -> int:
        return len(self.normal_cpus)

    @property
    def multimodal_cores(self) -> int:
        return len(self.multimodal_cpus)


def validate_worker_limits(num_workers: int | None, prefetch: int) -> None:
    """Check the process and window limits before resolving rank-local resources."""
    if num_workers is not None and (type(num_workers) is not int or not 0 <= num_workers <= 64):
        raise ValueError("invalid worker limits: num_workers must be omitted or an integer from 0 to 64")
    if type(prefetch) is not int or not 1 <= prefetch <= 64:
        raise ValueError("invalid worker limits: prefetch must be an integer from 1 to 64")


def allocate_workers(
    plan: RankCpuPlan, *, num_workers: int | None, prefetch: int, available_bytes: int, isolated: bool = False
) -> tuple[int, int, str]:
    """Size tokenization and decode pools from one rank's remaining process budget."""
    validate_worker_limits(num_workers, prefetch)
    if num_workers == 0:
        return 0, 0, "explicit_inline"

    cpus = len(plan.rank_cpus)
    if num_workers is None:
        # A shared domain needs training headroom. An isolated domain has
        # already reserved its physical training cores. A text window
        # submits one job, whereas a media window can feed many decode slots.
        if not isolated:
            cpus = max(0, cpus - 1)
        decode = min(plan.multimodal_cores, cpus)
        text = min(plan.normal_cores, cpus, 1 if decode else prefetch)
        reason = "auto_text" if text else "auto_decode"
        if text and decode:
            reason = "auto_split"
    else:
        text = min(num_workers, plan.normal_cores)
        decode = min(num_workers, plan.multimodal_cores)
        reason = "cpu_limit" if any(0 < n < num_workers for n in (text, decode)) else "explicit_cap"

    pools = int(text > 0) + int(decode > 0)
    if not pools or cpus < pools:
        return 0, 0, "cpu_limit"
    slots = available_bytes // WORKER_PROCESS_BYTES
    if slots < pools:
        return 0, 0, "memory_limit"
    total = text + decode
    if total <= min(slots, cpus):
        return text, decode, reason
    # Share the tighter limit in proportion to demand. A split job needs
    # at least one process in each pool for its two stages to rejoin.
    count = min(slots, cpus)
    normal = max(1, count * text // total) if text else 0
    return normal, count - normal, "memory_limit" if slots < cpus else "cpu_limit"


def plan_worker_cpu(
    cpu_count: int | Sequence[int],
    *,
    dp_size: int = 1,
    rank: int = 0,
    has_text: bool = True,
    has_multimodal: bool = False,
    multimodal_ratio: float = DEFAULT_MULTIMODAL_WORKER_CPU_RATIO,
    cores_per_rank: int | None = None,
    min_per_class: int = 1,
) -> RankCpuPlan:
    """Derive one rank's disjoint CPU domain and split it by CPU task class.

    ``cpu_count`` is either the host usable CPU count or its explicit CPU
    list. The host domain is partitioned evenly across ``dp_size`` local DP
    ranks (one per GPU) with the same integer slice as ``partition``. An
    explicit ``cores_per_rank`` overrides the automatic rank size while
    keeping every rank slice disjoint.
    """
    _validate_ratio(multimodal_ratio)
    if type(cpu_count) is int:
        if cpu_count < 1:
            raise ValueError("cpu_count must be positive")
        cpus = tuple(range(cpu_count))
    else:
        cpus = tuple(cpu_count)
    if any(type(cpu) is not int for cpu in cpus) or len(set(cpus)) != len(cpus):
        raise ValueError("invalid CPU list")
    if type(dp_size) is not int or dp_size < 1 or type(rank) is not int or not 0 <= rank < dp_size:
        raise ValueError("invalid rank geometry")
    if cores_per_rank is not None:
        if type(cores_per_rank) is not int or cores_per_rank < 1:
            raise ValueError("invalid worker CPU core override")
        if cores_per_rank * dp_size > len(cpus):
            raise ValueError("worker CPU cores exceed available CPU domain")
        start = rank * cores_per_rank
        domain = cpus[start : start + cores_per_rank]
    else:
        start = len(cpus) * rank // dp_size
        stop = len(cpus) * (rank + 1) // dp_size
        domain = cpus[start:stop]
    if not domain:
        raise ValueError("empty rank CPU domain")
    normal, multimodal = split_worker_cpus(
        domain,
        has_text=has_text,
        has_multimodal=has_multimodal,
        multimodal_ratio=multimodal_ratio,
        min_per_class=min_per_class,
    )
    return RankCpuPlan(domain, normal, multimodal)
