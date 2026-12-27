"""Ordered RL GPU ownership requests and CPU-only allocation resolution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import ConfigDict, Field, StrictInt, field_validator

from ._base import ConfigModel
from .cluster import ClusterConfig

type GPURef = tuple[int, int]
type _GPUSetSelector = GPUSet | tuple[GPUSet, ...]


class GPUSet(ConfigModel):
    """A node-ordered set of local GPU slots. Omit ``gpus`` to select all slots."""

    model_config = ConfigDict(frozen=True)

    nodes: tuple[StrictInt, ...] = Field(
        min_length=1,
        description="Ordered zero-based node indices. Each node contributes slots in GPU order.",
    )
    gpus: tuple[StrictInt, ...] | None = Field(
        default=None,
        min_length=1,
        description="Ordered local GPU slots, or all granted slots on each listed node when omitted.",
    )

    @field_validator("nodes", "gpus")
    @classmethod
    def _unique_nonnegative_indices(cls, value: tuple[StrictInt, ...] | None, info) -> tuple[StrictInt, ...] | None:
        if value is None:
            return None
        if any(type(index) is not int or index < 0 for index in value):
            raise ValueError(f"{info.field_name} must contain non-negative integer indices")
        if len(set(value)) != len(value):
            raise ValueError(f"{info.field_name} indices must be unique")
        return value


class PlacementConfig(ConfigModel):
    """Exclusive ownership classes used to derive trainer and generator views.

    T, G, S and E are deliberately exclusive selectors. A shared GPU appears
    once in ``shared`` and is included in both derived role views.
    """

    model_config = ConfigDict(frozen=True)

    placement: Literal["explicit"] = "explicit"
    trainer_only: _GPUSetSelector | None = None
    generator_only: _GPUSetSelector | None = None
    shared: _GPUSetSelector | None = None
    environment_only: _GPUSetSelector | None = None

    @field_validator("trainer_only", "generator_only", "shared", "environment_only", mode="before")
    @classmethod
    def _selector_shape(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(value)
        return value


@dataclass(frozen=True, slots=True)
class ResolvedPlacement:
    """Physical logical-slot ownership, with exclusive roles and idle slots."""

    trainer_only: tuple[GPURef, ...]
    generator_only: tuple[GPURef, ...]
    shared: tuple[GPURef, ...]
    environment_only: tuple[GPURef, ...]
    idle: tuple[GPURef, ...]

    @property
    def trainer(self) -> tuple[GPURef, ...]:
        """Trainer rank order, concatenating trainer-only then shared devices."""
        return self.trainer_only + self.shared

    @property
    def generator(self) -> tuple[GPURef, ...]:
        """Generator ownership order, concatenating shared then generator-only."""
        return self.shared + self.generator_only

    @property
    def unique_gpu_count(self) -> int:
        return len(self.trainer_only) + len(self.generator_only) + len(self.shared) + len(self.environment_only)


@dataclass(frozen=True, slots=True)
class PlacementResolution:
    """The caller's request alongside its fully expanded allocation result."""

    requested: PlacementConfig
    resolved: ResolvedPlacement
    source: Literal["explicit", "allocation"]

    @property
    def requested_summary(self) -> dict[str, str]:
        """Describe which parts came from selectors and which use allocation defaults."""
        return {
            name: "omitted" if selector is None else _selector_description(selector)
            for name, selector in (
                ("trainer_only", self.requested.trainer_only),
                ("generator_only", self.requested.generator_only),
                ("shared", self.requested.shared),
                ("environment_only", self.requested.environment_only),
            )
        }


def _as_sets(selector: _GPUSetSelector | None) -> tuple[GPUSet, ...]:
    if selector is None:
        return ()
    return (selector,) if isinstance(selector, GPUSet) else selector


def _selector_description(selector: _GPUSetSelector) -> str:
    sets = _as_sets(selector)
    if all(item.gpus is None for item in sets):
        return "explicit nodes, all granted GPU slots"
    if all(item.gpus is not None for item in sets):
        return "explicit nodes and GPU slots"
    return "ordered explicit node and GPU selectors"


def _expand_selector(
    selector: _GPUSetSelector | None,
    *,
    field: str,
    nodes: int,
    gpus_per_node: int,
) -> tuple[GPURef, ...]:
    expanded: list[GPURef] = []
    seen: set[GPURef] = set()
    for gpu_set in _as_sets(selector):
        for node in gpu_set.nodes:
            if node >= nodes:
                raise ValueError(f"{field} node {node} is outside cluster.nodes={nodes}")
            slots = range(gpus_per_node) if gpu_set.gpus is None else gpu_set.gpus
            for slot in slots:
                if slot >= gpus_per_node:
                    raise ValueError(f"{field} GPU slot {slot} is outside cluster.gpus_per_node={gpus_per_node}")
                ref = (node, slot)
                if ref in seen:
                    raise ValueError(f"{field} repeats node {node} GPU slot {slot}")
                seen.add(ref)
                expanded.append(ref)
    return tuple(expanded)


def resolve_placement(placement: PlacementConfig, cluster: ClusterConfig) -> PlacementResolution:
    """Expand selectors using only the proposed CPU-side cluster capacity."""
    if not isinstance(placement, PlacementConfig):
        raise TypeError("placement requires PlacementConfig")
    if not isinstance(cluster, ClusterConfig):
        raise TypeError("cluster requires ClusterConfig")

    resolved: dict[str, tuple[GPURef, ...]] = {}
    owners: dict[GPURef, str] = {}
    for field in ("trainer_only", "generator_only", "shared", "environment_only"):
        devices = _expand_selector(
            getattr(placement, field),
            field=field,
            nodes=cluster.nodes,
            gpus_per_node=cluster.gpus_per_node,
        )
        for node, slot in devices:
            previous = owners.get((node, slot))
            if previous is not None:
                raise ValueError(
                    f"repeated node {node} GPU slot {slot} across {previous} and {field}; "
                    "shared devices must be listed only in shared"
                )
            owners[node, slot] = field
        resolved[field] = devices

    if not resolved["trainer_only"] and not resolved["shared"]:
        raise ValueError("trainer role must be nonempty through trainer_only or shared")
    if not resolved["generator_only"] and not resolved["shared"]:
        raise ValueError("generator role must be nonempty through generator_only or shared")

    idle = tuple(
        (node, slot)
        for node in range(cluster.nodes)
        for slot in range(cluster.gpus_per_node)
        if (node, slot) not in owners
    )
    result = ResolvedPlacement(
        trainer_only=resolved["trainer_only"],
        generator_only=resolved["generator_only"],
        shared=resolved["shared"],
        environment_only=resolved["environment_only"],
        idle=idle,
    )
    source: Literal["explicit", "allocation"] = (
        "allocation"
        if any(gpu_set.gpus is None for name in resolved for gpu_set in _as_sets(getattr(placement, name)))
        else "explicit"
    )
    return PlacementResolution(requested=placement, resolved=result, source=source)


def normalize_legacy_placement(resources: Mapping[str, object] | object) -> PlacementConfig:
    """Translate CFG19 colocated/disjoint resource settings into exclusive sets.

    Legacy device IDs are ordered logical slots on the former single-node
    controller. Defaults retain the same prefix/suffix partitioning behavior.
    """
    if isinstance(resources, Mapping):
        values = dict(resources)
    elif hasattr(resources, "model_dump"):
        values = resources.model_dump(mode="python", exclude_unset=False)
    else:
        names = ("placement", "gpus", "trainer_gpus", "generator_gpus", "environment_gpus", "device_ids")
        values = {name: getattr(resources, name) for name in names if hasattr(resources, name)}

    kind = values.get("placement")
    if kind == "colocated":
        total = _positive_int(values.get("gpus", 8), "gpus")
        trainer_count = _positive_int(values.get("trainer_gpus", total), "trainer_gpus")
        if trainer_count > total:
            raise ValueError(f"trainer_gpus={trainer_count} exceeds colocated gpus={total}")
        generator_count = total
        environment_count = 0
    elif kind == "disjoint":
        trainer_count = _positive_int(values.get("trainer_gpus"), "trainer_gpus")
        generator_count = _positive_int(values.get("generator_gpus"), "generator_gpus")
        environment_count = _nonnegative_int(values.get("environment_gpus", 0), "environment_gpus")
        total = trainer_count + generator_count + environment_count
    else:
        raise ValueError(f"Unsupported legacy placement={kind!r}; expected 'colocated' or 'disjoint'")

    raw_ids = values.get("device_ids")
    if raw_ids is None:
        ids = tuple(range(total))
    else:
        if isinstance(raw_ids, str) or not isinstance(raw_ids, (tuple, list)):
            raise ValueError("legacy device_ids must be an ordered list or tuple of numeric strings")
        ids_list: list[int] = []
        for value in raw_ids:
            if (
                not isinstance(value, str)
                or not value.isascii()
                or not value.isdigit()
                or (len(value) > 1 and value.startswith("0"))
            ):
                raise ValueError(f"Invalid legacy device ID {value!r}")
            ids_list.append(int(value))
        ids = tuple(ids_list)
        if len(ids) != total:
            raise ValueError(f"legacy device_ids must have {total} entries, got {len(ids)}")
        if len(set(ids)) != len(ids):
            raise ValueError("legacy device_ids must be unique")

    def selector(values_: tuple[int, ...]) -> GPUSet | None:
        return GPUSet(nodes=(0,), gpus=values_) if values_ else None

    if kind == "colocated":
        return PlacementConfig(
            shared=selector(ids[:trainer_count]),
            generator_only=selector(ids[trainer_count:]),
        )
    return PlacementConfig(
        trainer_only=selector(ids[:trainer_count]),
        generator_only=selector(ids[trainer_count : trainer_count + generator_count]),
        environment_only=selector(ids[trainer_count + generator_count :]),
    )


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value
