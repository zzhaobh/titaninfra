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
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_MULTIMODAL_WORKER_CPU_RATIO = 1.0


def available_cpus() -> list[int]:
    """Return the sorted CPUs available to the current process."""
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def affinity() -> tuple[str, list[int]]:
    """Return the host name and usable CPUs for CPU-domain partitioning."""
    return socket.gethostname(), available_cpus()


def bind_current_thread(cpus: Sequence[int]) -> None:
    """Bind the calling thread to ``cpus`` when the OS supports affinity."""
    bound = tuple(int(cpu) for cpu in cpus)
    if not bound:
        raise ValueError("empty CPU binding set")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, bound)


def is_multimodal_stream(config: object) -> bool:
    """Return whether a stream config produces multimodal decode tasks."""
    return getattr(config, "resolution_policy", None) is not None


def _validate_ratio(ratio: float) -> None:
    if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("multimodal_worker_cpu_ratio must be a positive finite number")


def partition(
    domains: Sequence[Sequence[int]],
    rank: int,
    *,
    cores_per_rank: int | None = None,
) -> Sequence[int]:
    """Slice one host's CPU domains into disjoint per-rank CPU lists.

    Equal domains are peers sharing a host and are split evenly by rank index.
    An explicit ``cores_per_rank`` overrides the automatic slice size while
    keeping every rank's slice contiguous and disjoint.
    """
    cpus = domains[rank]
    peers = [i for i, value in enumerate(domains) if value == cpus]
    if any(set(value).intersection(cpus) and value != cpus for value in domains):
        raise ValueError("overlapping CPU domains")
    i = peers.index(rank)
    if cores_per_rank is None:
        return cpus[len(cpus) * i // len(peers) : len(cpus) * (i + 1) // len(peers)]
    if type(cores_per_rank) is not int or cores_per_rank < 1:
        raise ValueError("invalid worker CPU core override")
    if cores_per_rank * len(peers) > len(cpus):
        raise ValueError("worker CPU cores exceed available CPU domain")
    start = i * cores_per_rank
    return cpus[start : start + cores_per_rank]


def split_worker_cpus(
    cpus: Sequence[int],
    *,
    has_text: bool,
    has_multimodal: bool,
    multimodal_ratio: float = DEFAULT_MULTIMODAL_WORKER_CPU_RATIO,
    min_per_class: int = 1,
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
    multimodal = int(total * multimodal_ratio / (1.0 + multimodal_ratio))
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
