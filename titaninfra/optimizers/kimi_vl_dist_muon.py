"""Complete-matrix DistMuon for the pinned Kimi-VL-A3B text trainer."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

import torch
from torch import Tensor
from torch.distributed import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
    _dtensor_storage_region_for_participant,
    _RedistributionBucketPlan,
)
from torchtitan.distributed.flex_shard.dist_muon import DistMuon

from titaninfra.optimizers.muon import _batched_newton_schulz_impl, _newton_schulz_impl

_KIMI = "Kimi-VL-A3B"
_REPLICATE = "dp_replicate"
_SHARD = "dp_shard"
_EXPERT_SHARD = "edp_shard"
_EP = "ep"
_VISION_PREFIX = "vision_encoder."
_ROUTED = re.compile(r"layers\.[0-9]+\.feed_forward\.routed_experts\.w(?:13|2)\.weight")
_DENSE = re.compile(
    r"layers\.[0-9]+\.(?:attention\.(?:wq|wkv_a|inner_attention\.wkv_b|wo)"
    r"|feed_forward\.(?:shared_experts\.)?w(?:13|2))\.weight"
)
_ADAMW = re.compile(
    r"(?:tok_embeddings|lm_head|norm|layers\.[0-9]+\.(?:attention_norm|ffn_norm"
    r"|attention\.kv_norm|feed_forward\.router\.gate))\.weight"
)


@dataclass(frozen=True, slots=True)
class KimiParameter:
    shape: tuple[int, ...]
    role: str

    @property
    def expert(self) -> bool:
        return self.role == "expert"

    @property
    def shard_dim(self) -> int:
        return 0 if self.expert else len(self.shape) - 2

    @property
    def local_shape(self) -> tuple[int, ...]:
        shape = list(self.shape)
        shape[self.shard_dim] //= 2
        return tuple(shape)

    def compute_layout(self) -> ComputeLayout:
        return ComputeLayout(
            shardings_by_mesh_axis={_EP: Shard(0)} if self.expert else {_SHARD: Owned()},
            compute_dtype=torch.bfloat16,
        )

    def resolved_compute_placements(self) -> dict:
        if self.expert:
            return {_REPLICATE: Replicate(), _EXPERT_SHARD: Replicate(), _EP: Shard(0)}
        return {_REPLICATE: Replicate(), _SHARD: Owned()}


def _parameter_role(fqn: str, shape: tuple[int, ...]) -> str:
    if fqn.startswith(_VISION_PREFIX):
        return "vision"
    if _ROUTED.fullmatch(fqn):
        if shape[0] != 64 or (len(shape) != 3 and (len(shape) != 4 or shape[1] != 2)):
            raise ValueError(f"Unsupported Kimi routed matrix shape for {fqn!r}: {shape}")
        return "expert"
    if _DENSE.fullmatch(fqn):
        if len(shape) != 2 and (len(shape) != 3 or shape[0] != 2):
            raise ValueError(f"Unsupported Kimi dense matrix shape for {fqn!r}: {shape}")
        return "dense"
    if _ADAMW.fullmatch(fqn):
        return "adamw"
    raise ValueError(f"Unrecognized Kimi optimizer parameter {fqn!r}")


@cache
def kimi_vl_parameter_inventory() -> MappingProxyType[str, KimiParameter]:
    """Derive global shapes from the real pinned flavor without allocating weights."""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.kimi_k2_7.flavors import build_model_config

    config = build_model_config(
        _KIMI,
        parallelism=ParallelismConfig(
            data_parallel_replicate_degree=2, data_parallel_shard_degree=2, expert_parallel_degree=2,
        ),
        seq_len=2048,
    )
    with torch.device("meta"):
        model = config.build()
    inventory = {}
    for raw, param in model.named_parameters(remove_duplicate=False):
        name, shape = canonical_fqn(raw), tuple(param.shape)
        if name in inventory:
            raise ValueError(f"Duplicate Kimi inventory FQN {name!r}")
        inventory[name] = KimiParameter(shape, _parameter_role(name, shape))
    if {entry.role for entry in inventory.values()} != {"expert", "dense", "adamw", "vision"}:
        raise ValueError("Kimi-VL-A3B inventory is missing an optimizer role")
    return MappingProxyType(inventory)


def kimi_vl_parameter_groups(
    model: torch.nn.Module, overrides: dict[str, float] | None,
) -> tuple[dict[tuple[str, float], list[tuple[str, Tensor]]], tuple[str, ...]]:
    """Verify complete ownership and apply one canonical FQN LR rule per parameter."""
    inventory = kimi_vl_parameter_inventory()
    named = {}
    seen_ids = set()
    for raw, param in model.named_parameters(remove_duplicate=False):
        fqn = canonical_fqn(raw)
        if fqn in named or id(param) in seen_ids:
            raise ValueError(f"Duplicate optimizer parameter {fqn!r}")
        named[fqn] = param
        seen_ids.add(id(param))
    if named.keys() != inventory.keys():
        raise ValueError(
            f"Kimi optimizer inventory differs; missing={sorted(inventory.keys() - named.keys())}, "
            f"extra={sorted(named.keys() - inventory.keys())}"
        )

    rules = {}
    for pattern, multiplier in (overrides or {}).items():
        if not pattern or type(multiplier) not in (int, float) or not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError(f"Invalid Kimi LR multiplier for {pattern!r}")
        try:
            rules[pattern] = (re.compile(pattern), multiplier)
        except re.error as error:
            raise ValueError(f"Invalid Kimi LR pattern {pattern!r}") from error

    groups = {}
    frozen = []
    used = set()
    for fqn, param in sorted(named.items()):
        contract = inventory[fqn]
        if tuple(param.shape) != contract.shape:
            raise ValueError(f"Kimi optimizer requires {fqn!r} to have global shape {contract.shape}")
        if contract.role == "vision" and param.requires_grad:
            raise ValueError(f"Kimi text DistMuon requires frozen vision and projector: {fqn!r}")
        if not param.requires_grad:
            if contract.role != "vision":
                raise ValueError(f"Kimi text DistMuon requires trainable language parameters: {fqn!r}")
            frozen.append(fqn)
            continue
        matches = [pattern for pattern, (regex, _) in rules.items() if regex.search(fqn)]
        if len(matches) > 1:
            raise ValueError(f"Conflicting Kimi LR patterns for {fqn!r}: {matches}")
        multiplier = 1.0
        if matches:
            (pattern,) = matches
            multiplier = rules[pattern][1]
            used.add(pattern)
        kind = "adamw" if contract.role == "adamw" else "muon"
        groups.setdefault((kind, multiplier), []).append((fqn, param))
    if unused := rules.keys() - used:
        raise ValueError(f"Kimi LR patterns matched no trainable parameter: {sorted(unused)}")
    return groups, tuple(frozen)


def _validate_storage(fqn: str, param: Tensor, contract: KimiParameter, mesh: DeviceMesh) -> None:
    if not isinstance(param, DTensor) or not param.requires_grad or tuple(param.shape) != contract.shape:
        raise ValueError(f"{fqn!r} requires a trainable DTensor of shape {contract.shape}")
    storage_mesh = param.device_mesh
    names = (_REPLICATE, _EXPERT_SHARD, _EP) if contract.expert else (_REPLICATE, _SHARD)
    degrees = (2, 1, 2) if contract.expert else (2, 2)
    if (
        storage_mesh.mesh_dim_names != names
        or tuple(storage_mesh.shape) != degrees
        or not torch.equal(storage_mesh.mesh, mesh.mesh)
    ):
        raise ValueError(f"{fqn!r} requires the Kimi storage mesh {dict(zip(names, degrees, strict=True))}")
    if contract.expert:
        replica, edp, ep = param.placements
        valid_edp = (
            type(edp) is Replicate
            or (type(edp) is Shard and edp.dim == 0)
            or (type(edp) is _StridedShard and edp.dim == 0 and edp.split_factor == 2)
        )
        valid = type(replica) is Replicate and valid_edp and type(ep) is Shard and ep.dim == 0
    else:
        replica, shard = param.placements
        valid = type(replica) is Replicate and type(shard) is Shard and shard.dim == contract.shard_dim
    if not valid or (coordinate := storage_mesh.get_coordinate()) is None:
        raise ValueError(f"{fqn!r} has unsupported Kimi placements {param.placements}")
    _validate_cuda_storage(fqn, param.to_local(), contract.local_shape)
    region = _dtensor_storage_region_for_participant(param, storage_mesh.get_rank())
    offsets = [0] * len(contract.shape)
    offsets[contract.shard_dim] = coordinate[-1] * contract.local_shape[contract.shard_dim]
    if region.shape != contract.local_shape or region.offsets != tuple(offsets):
        raise ValueError(f"{fqn!r} has the wrong global region for its Kimi storage shard")


def _validate_cuda_storage(fqn: str, local: Tensor, shape: tuple[int, ...]) -> None:
    if (
        local.device.type != "cuda" or local.device.index != torch.cuda.current_device()
        or local.dtype != torch.float32 or not local.is_contiguous() or tuple(local.shape) != shape
    ):
        raise ValueError(f"{fqn!r} requires contiguous FP32 CUDA storage of shape {shape}")


def _dense_owner(fqn, shape, partitions):
    owner = None
    for partition in partitions:
        regions = partition.logical_regions
        if not regions and partition.tensor_shape == (0, *shape[1:]):
            continue
        if (
            owner is not None or partition.tensor_shape != shape or len(regions) != 1
            or regions[0].offsets != (0,) * len(shape) or regions[0].shape != shape
        ):
            raise ValueError(f"{fqn!r} FlexShard plan divides or duplicates a Kimi matrix batch")
        owner = partition.participant
    if owner is None:
        raise ValueError(f"{fqn!r} has no complete Kimi matrix owner")
    return owner


@torch.no_grad()
def _quintic_direction_(compute: Tensor, *, expected_shape: tuple[int, ...], steps: int) -> None:
    """Run the shared eager BF16 kernel independently on every logical matrix."""
    if (
        isinstance(compute, DTensor) or not compute.is_contiguous()
        or compute.dtype not in (torch.bfloat16, torch.float32)
        or tuple(compute.shape) != expected_shape
    ):
        raise ValueError(f"Kimi DistMuon requires a contiguous complete compute view of shape {expected_shape}")
    if not compute.numel():
        return
    matrices = compute if compute.ndim == 2 else compute.reshape(-1, *compute.shape[-2:])
    transpose = matrices.shape[-2] < matrices.shape[-1]
    operand = (matrices.mT if transpose else matrices).to(torch.bfloat16)
    kernel = _newton_schulz_impl if matrices.ndim == 2 else _batched_newton_schulz_impl
    direction = kernel(operand, steps)
    compute.copy_((direction.mT if transpose else direction).reshape(compute.shape))


class KimiVLDistMuon(DistMuon):
    """Replace the direction after validating FlexShard's actual compute and transport plans."""

    def __init__(
        self,
        named_parameters: Iterable[tuple[str, Tensor]],
        *,
        dense_mesh: DeviceMesh,
        expert_mesh: DeviceMesh,
        transport_meshes: Sequence[DeviceMesh],
        lr: float,
        weight_decay: float,
        momentum: float,
        nesterov: bool,
        ns_steps: int,
    ):
        records = tuple(named_parameters)
        inventory = kimi_vl_parameter_inventory()
        self._contracts = {}
        buckets = {}
        for fqn, param in records:
            contract = inventory.get(fqn)
            if contract is None or contract.role not in ("expert", "dense") or fqn in self._contracts:
                raise ValueError(f"Kimi Muon cannot own {fqn!r}")
            _validate_storage(fqn, param, contract, expert_mesh if contract.expert else dense_mesh)
            self._contracts[fqn] = contract
            layer = ".".join(fqn.split(".")[:2])
            buckets.setdefault(f"{layer}.{contract.role}", []).append(fqn)
        names, params = zip(*records, strict=True)
        super().__init__(
            [{"params": params, "param_names": names}],
            compute_sharding_by_fqn={name: entry.compute_layout() for name, entry in self._contracts.items()},
            bucket_configs=tuple(BucketConfig(tuple(members), name=name) for name, members in buckets.items()),
            transport_meshes=transport_meshes,
            lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
            adjust_lr_fn="match_rms_adamw",
        )

    def _initialize_plan(self, compute_layouts):
        super()._initialize_plan(compute_layouts)
        compute_shapes = {}
        for item in self._parameter_compute_layouts:
            contract = self._contracts[item.fqn]
            if (
                dict(item.resolved_compute_layout_signature) != contract.resolved_compute_placements()
                or tuple(item.lr_reference_shape) != contract.shape[-2:]
                or item.storage_is_compute_ready != contract.expert
                or item.fqn in self._direction_row_scale_by_fqn
            ):
                raise ValueError(f"{item.fqn!r} does not resolve to complete Kimi matrices")
            if contract.expert:
                compute_shapes[item.fqn] = contract.local_shape
        for bucket in self._bucket_plans:
            if not isinstance(bucket, _RedistributionBucketPlan):
                continue
            participants = bucket.group.participants
            for item, plan in zip(bucket.redistributed_items, bucket.redistribution_plans, strict=True):
                contract = self._contracts[item.fqn]
                dense_ranks = tuple(item.param.device_mesh[_SHARD].mesh.tolist())
                if contract.expert or participants != dense_ranks:
                    raise ValueError(f"{item.fqn!r} has the wrong HSDP redistribution ranks")
                shape = contract.shape
                owner = _dense_owner(item.fqn, shape, (plan.compute_partition(rank) for rank in participants))
                compute_shapes[item.fqn] = shape if owner == bucket.group.local_participant else (0, *shape[1:])
        if compute_shapes.keys() != self._contracts.keys():
            raise ValueError("Kimi FlexShard plan omitted optimizer parameters")
        for fqn, shape in compute_shapes.items():
            views = self._matrix_views_by_fqn[fqn]
            if (shape[0] == 0 and views) or (
                shape[0] != 0 and (len(views) != 1 or tuple(views[0].shape) != shape or views[0].offset != 0)
            ):
                raise ValueError(f"{fqn!r} matrix views do not preserve its Kimi projection axes")
        self._compute_shapes = compute_shapes

    def _compute_update(self, compute_layout, compute: Tensor) -> None:
        _quintic_direction_(
            compute,
            expected_shape=self._compute_shapes[compute_layout.fqn],
            steps=self._group(compute_layout)["ns_steps"],
        )
