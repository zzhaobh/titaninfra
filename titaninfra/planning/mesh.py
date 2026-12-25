"""Compact row-major groups matching TorchTitan's dense and expert mesh views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from titaninfra.config import VectorEnvironmentConfig
from titaninfra.config._pipeline import training_mesh, validate_rl_mesh
from titaninfra.config.gpu import plan_device_partition

if TYPE_CHECKING:
    from titaninfra.config import ClusterConfig, ModelConfig, RLConfig


@dataclass(frozen=True, slots=True)
class Mesh:
    dp: int
    dp_replicate: int
    dp_shard: int
    cp: int
    tp: int
    pp: int
    ep: int
    edp_shard: int

    @property
    def world_size(self) -> int:
        return self.dp * self.cp * self.tp * self.pp

    def _stride(self, axis: str) -> tuple[int, int]:
        # (members per group, rank stride) for TorchTitan's three mesh views.
        if axis == "loss":
            return self.dp * self.cp, self.tp
        if axis in {"ep", "edp_shard"}:
            order = ("pp", "dp_replicate", "edp_shard", "ep")
        elif axis == "dp":
            order = ("pp", "dp", "cp", "tp")
        else:
            order = ("pp", "dp_replicate", "dp_shard", "cp", "tp")
        if axis not in order:
            raise ValueError(f"Unknown trainer mesh axis {axis!r}")
        stride = 1
        for name in order[order.index(axis) + 1:]:
            stride *= getattr(self, name)
        return getattr(self, axis), stride

    def group(self, axis: str, rank: int) -> tuple[int, ...]:
        """Return this rank's group without building groups for the other ranks."""
        if type(rank) is not int or not 0 <= rank < self.world_size:
            raise ValueError(f"rank={rank!r} is outside the trainer world of {self.world_size}")
        size, stride = self._stride(axis)
        width = size * stride
        start = rank // width * width + rank % stride
        return tuple(range(start, start + width, stride))

    def groups(self, axis: str) -> tuple[tuple[int, ...], ...]:
        """Materialize rank lists only when requested."""
        size, stride = self._stride(axis)
        return tuple(
            self.group(axis, start + offset)
            for start in range(0, self.world_size, size * stride)
            for offset in range(stride)
        )


@dataclass(frozen=True, slots=True)
class Allocation:
    placement: str
    trainer_device_ids: tuple[int, ...]
    generator_device_ids: tuple[int, ...] = ()
    gpu_memory_utilization: tuple[float, ...] = ()
    physical_schedule: str | None = None
    sleep_level: int | None = None
    max_policy_age: int = 0
    environment_device_ids: tuple[int, ...] = ()
    num_envs_per_worker: int | None = None

    @property
    def allocated_gpu_count(self) -> int:
        return len(set(self.trainer_device_ids).union(self.generator_device_ids, self.environment_device_ids))

    @property
    def environment_slots(self) -> int | None:
        """Bound simulator sessions independently of the number of requested rollouts."""
        if self.num_envs_per_worker is None:
            return None
        return len(self.environment_device_ids) * self.num_envs_per_worker


def allocate(cluster: ClusterConfig, rl: RLConfig | None) -> Allocation:
    """Assign global logical device ordinals before applying any local CUDA mask."""
    if rl is None:
        return Allocation("training", tuple(range(cluster.nodes * cluster.gpus_per_node)))
    if cluster.nodes != 1:
        raise ValueError(f"RL needs cluster.nodes=1 for its single-host controller, got {cluster.nodes}")
    resources = rl.resources
    ids = resources.device_ids or tuple(map(str, range(resources.allocated_gpu_count)))
    if any(int(device) >= cluster.gpus_per_node for device in ids):
        raise ValueError(
            f"resources.device_ids={ids} must fit cluster.gpus_per_node={cluster.gpus_per_node}. "
            f"Use zero-based indices or allocate at least {max(map(int, ids)) + 1} GPUs."
        )
    trainers, generators, environments = plan_device_partition(ids, resources)
    environment = rl.environment
    slots = environment.num_envs_per_worker if isinstance(environment, VectorEnvironmentConfig) else None
    if bool(environments) != (slots is not None):
        raise ValueError("resources.environment_gpus must be positive for VectorEnvironmentConfig only")
    return Allocation(
        resources.placement,
        tuple(map(int, trainers)),
        tuple(map(int, generators)),
        tuple(resources.gpu_memory_for_replica(i) for i in range(len(generators))),
        rl.physical_schedule.value,
        getattr(resources, "sleep_level", None),
        getattr(rl.schedule, "max_policy_age", 0),
        environment_device_ids=tuple(map(int, environments)),
        num_envs_per_worker=slots,
    )


def resolve_mesh(model: ModelConfig, rl: RLConfig | None, world_size: int) -> Mesh:
    if rl is None:
        return Mesh(**training_mesh(model, world_size))
    return Mesh(**validate_rl_mesh(rl, worker_world_size=world_size))
