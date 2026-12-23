"""Opt-in Mini full-matrix DistMuon using pinned TorchTitan FlexShard transport."""

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributed import all_gather_object, get_world_size, is_initialized
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import _StridedShard
from torchtitan.components.optim.utils import _unflatten_optim_state_dict, get_flat_optim_state_dict, init_optim_state
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, DistMuon, Owned
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _RedistributionBucketPlan

from titaninfra.optimizers.inkling2_dist_muon_kernel import (
    inkling2_dist_muon_direction_,
    inkling2_dist_muon_native_direction_,
)
from titaninfra.optimizers.inkling2_dist_muon_preflight import _MESH, _NATIVE_DENSE, _NATIVE_EXPERT, _language_inventory

_TAG = "inkling2_mini_full_matrix_v1"
_EP8_TAG = "inkling2_mini_ep8_full_matrix_v1"
_DENSE_MESH = {
    "dp_replicate": _MESH["data_parallel_replicate_degree"],
    "dp_shard": _MESH["data_parallel_shard_degree"],
}
_EXPERT_MESH = {
    "dp_replicate": _DENSE_MESH["dp_replicate"],
    "edp_shard": _DENSE_MESH["dp_shard"] // _MESH["expert_parallel_degree"],
    "ep": _MESH["expert_parallel_degree"],
}
_EXPERT_ORDER = {0: ("ep", "edp_shard")}
_EP8_DENSE = {"dp_shard": 8}
_EP8_EXPERT = {"edp_shard": 1, "ep": 8}


@contextmanager
def _agree_ep8_validation(ep, stage, signature=None):
    """Share rank-local failures before entering upstream plan collectives."""
    if ep != 8:
        yield
        return
    failure = None
    try:
        yield
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        failure = f"{type(exc).__name__}: {exc}"
    reports = [None] * get_world_size()
    all_gather_object(reports, (failure, signature))
    for rank, (error, _) in enumerate(reports):
        if error is not None:
            raise ValueError(f"Mini EP8 DistMuon {stage} rejected rank {rank}: {error}")
    if any(reported != signature for _, reported in reports):
        raise ValueError(f"Mini EP8 DistMuon {stage} differs across ranks")


@dataclass(frozen=True, slots=True)
class _Contract:
    shape: tuple[int, ...]
    storage_shape: tuple[int, ...] | None
    expert: bool
    upstream_layout: ComputeLayout
    kernel_layout: ComputeLayout
    ep: int

    @property
    def degrees(self):
        if self.ep == 8:
            return _EP8_EXPERT if self.expert else _EP8_DENSE
        return _EXPERT_MESH if self.expert else _DENSE_MESH


def _make_contract(fqn, shape, role, *, ep=4):
    if type(ep) is not int or ep not in (4, 8):
        raise ValueError("Mini DistMuon requires EP4 or EP8")
    expert = role == _NATIVE_EXPERT
    if role not in (_NATIVE_DENSE, _NATIVE_EXPERT):
        raise ValueError(f"{fqn!r} is outside the Mini DistMuon candidate inventory")
    if (expert and (len(shape) not in (3, 4) or (len(shape) == 4 and shape[1] != 2))) or (
        not expert and len(shape) != 2
    ):
        raise ValueError(f"invalid logical matrix boundary in inventory for {fqn!r}")
    uneven_conv = (
        ep == 8
        and not expert
        and shape == (4, 1024)
        and fqn in {f"layers.{layer}.attention.{kind}_conv_weight" for layer in (5, 11, 17, 23) for kind in ("k", "v")}
    )
    if any(dim <= 0 for dim in shape) or (shape[0] % ep and not uneven_conv):
        raise ValueError(f"unsupported uneven Mini storage for {fqn!r}")
    if ep == 8:
        placements = {"ep": Shard(0)} if expert else {"dp_shard": Owned()}
        kernel_placements = {"edp_shard": Replicate(), **placements} if expert else placements
        order = {}
    else:
        placements = {"edp_shard": Shard(0), "ep": Shard(0)} if expert else {"dp_shard": Owned()}
        kernel_placements = {"dp_replicate": Replicate(), **placements}
        order = _EXPERT_ORDER if expert else {}
    # Upstream inherits replication from DTensor storage. It rejects a
    # declaration of explicit Replicate on an applicable compute axis.
    return _Contract(
        shape=shape,
        storage_shape=None if uneven_conv else (shape[0] // ep, *shape[1:]),
        expert=expert,
        upstream_layout=ComputeLayout(
            shardings_by_mesh_axis=placements, shard_order_by_tensor_dim=order, compute_dtype=torch.bfloat16
        ),
        kernel_layout=ComputeLayout(shardings_by_mesh_axis=kernel_placements, shard_order_by_tensor_dim=order),
        ep=ep,
    )


def _validate_ep8_region(fqn, contract, coordinate, local_shape, offsets):
    if type(coordinate) is not int or not 0 <= coordinate < 8:
        raise ValueError(f"{fqn!r} requires a real coordinate on the eight-rank storage axis")
    if contract.storage_shape is None:
        expected = (int(coordinate < 4), *contract.shape[1:])
        start = min(coordinate, 4)
    else:
        expected = contract.storage_shape
        start = coordinate * expected[0]
    if tuple(local_shape) != expected or tuple(offsets) != (start, *((0,) * (len(expected) - 1))):
        raise ValueError(f"{fqn!r} EP8 storage region does not match its matrix boundary at coordinate {coordinate}")
    return expected


def _validate_storage(fqn, param, contract):
    if not isinstance(param, DTensor) or not param.requires_grad or tuple(param.shape) != contract.shape:
        raise ValueError(f"{fqn!r} requires a trainable DTensor of global shape {contract.shape}")
    mesh = param.device_mesh
    if mesh.mesh_dim_names != tuple(contract.degrees) or tuple(mesh.shape) != tuple(contract.degrees.values()):
        raise ValueError(f"{fqn!r} requires the Mini storage mesh {contract.degrees}")
    placements = param.placements
    if contract.ep == 8:
        expected_placements = (_StridedShard(0, split_factor=8), Shard(0)) if contract.expert else (Shard(0),)
        if len(placements) != len(expected_placements) or any(
            type(actual) is not type(expected) or actual != expected
            for actual, expected in zip(placements, expected_placements, strict=True)
        ):
            raise ValueError(f"{fqn!r} has unsupported EP8 Mini storage placements {placements}")
        coordinate = mesh.get_coordinate()
        if coordinate is None:
            raise ValueError(f"{fqn!r} current rank does not belong to its EP8 storage mesh")
        local_shape, offsets = compute_local_shape_and_global_offset(param.shape, mesh, param.placements)
        expected_shape = _validate_ep8_region(fqn, contract, coordinate[-1], local_shape, offsets)
    elif contract.expert:
        edp = placements[1]
        # FlexShard normalizes a singleton EDP axis to Replicate. FSDP may
        # retain a dim-0 placement in the storage metadata before resolution.
        valid_edp = type(edp) is Replicate or (type(edp) in (Shard, _StridedShard) and edp.dim == 0)
        valid = valid_edp and type(placements[2]) is Shard and placements[2].dim == 0
    else:
        valid = type(placements[1]) is Shard and placements[1].dim == 0
    if contract.ep == 4:
        if type(placements[0]) is not Replicate or not valid:
            raise ValueError(f"{fqn!r} has unsupported Mini storage placements {placements}")
        expected_shape = contract.storage_shape
    local = param.to_local()
    if (
        local.device.type != "cuda"
        or local.dtype not in (torch.float32, torch.bfloat16)
        or not local.is_contiguous()
        or tuple(local.shape) != expected_shape
    ):
        raise ValueError(f"{fqn!r} requires contiguous CUDA local storage of shape {expected_shape}")


def _dense_owner(fqn, shape, partitions):
    """Accept only one full zero-offset region and empty non-owner partitions."""
    owner = None
    for partition in partitions:
        regions = partition.logical_regions
        if not regions and partition.tensor_shape == (0, shape[1]):
            continue
        if (
            owner is not None
            or partition.tensor_shape != shape
            or len(regions) != 1
            or regions[0].offsets != (0, 0)
            or regions[0].shape != shape
        ):
            raise ValueError(f"{fqn!r} FlexShard plan divides or duplicates a logical matrix")
        owner = partition.participant
    if owner is None:
        raise ValueError(f"{fqn!r} FlexShard plan has no complete matrix owner")
    return owner


class Inkling2DistMuon(DistMuon):
    """One explicit Muon group for the validated Mini text-only EP4 or EP8 layout.

    Supply canonical FQNs paired with live, fully sharded optimizer parameters.
    Construct separate instances for different scheduled LR multipliers. The
    caller owns remaining AdamW parameters and checkpoint recipe provenance.
    FlexShard retains gradient preparation, Nesterov, transport, state and
    writeback. This subclass audits its pinned private plan and replaces only
    the Newton–Schulz direction with the NVIDIA quintic kernel by default.
    The optional native reference uses the same audited full matrices.
    FP32 selects NS arithmetic only. Dense FlexShard compute buffers still
    use BF16, as required by the pinned upstream planner.
    """

    def __init__(
        self,
        named_parameters: Iterable[tuple[str, Tensor]],
        *,
        lr: float,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_dtype: torch.dtype = torch.bfloat16,
        compile_ns: bool = False,
        ns_backend: str = "titaninfra",
        ns_inductor_deterministic: bool | None = None,
        adjust_lr_fn: str = "match_rms_adamw",
        bucket_configs: Sequence[BucketConfig] | None = None,
        ep: int = 4,
    ):
        if (
            type(ns_steps) is not int
            or not 1 <= ns_steps < 100
            or ns_dtype not in (torch.float32, torch.bfloat16)
            or type(compile_ns) is not bool
            or type(nesterov) is not bool
            or not math.isfinite(lr)
            or lr < 0
            or not math.isfinite(weight_decay)
            or weight_decay < 0
            or not 0 <= momentum < 1
            or adjust_lr_fn not in ("original", "match_rms_adamw", "spectral_unclamped")
        ):
            raise ValueError("unsupported Mini DistMuon numeric configuration")
        if ns_backend not in ("titaninfra", "torchtitan"):
            raise ValueError("invalid Mini DistMuon NS backend")
        if ns_backend == "torchtitan" and (
            ns_dtype != torch.bfloat16 or compile_ns or ns_inductor_deterministic is not None
        ):
            raise ValueError("the torchtitan DistMuon reference requires eager BF16 Newton-Schulz")
        if ns_inductor_deterministic is not None and (type(ns_inductor_deterministic) is not bool or not compile_ns):
            raise ValueError("Mini DistMuon requires compile_ns=True for explicit Inductor determinism")
        if not is_initialized() or get_world_size() != 8:
            raise ValueError("Mini DistMuon requires the initialized eight-rank training world")
        if type(ep) is not int or ep not in (4, 8):
            raise ValueError("Mini DistMuon requires EP4 or EP8")
        if ep == 8 and (compile_ns or ns_dtype != torch.bfloat16):
            raise ValueError("Mini EP8 DistMuon requires eager BF16 Newton–Schulz")
        self._ep = ep
        records = tuple(named_parameters)
        inventory = _language_inventory()
        self._contracts = {}
        bucket_names = {}
        signature = (
            tuple(fqn for fqn, _ in records), lr, ns_steps, nesterov, momentum, adjust_lr_fn, weight_decay, ns_backend
        )
        with _agree_ep8_validation(ep, "storage", signature):
            if not records:
                raise ValueError("Mini DistMuon requires at least one inventory parameter")
            for fqn, param in records:
                if fqn in self._contracts or fqn not in inventory:
                    raise ValueError(f"unknown or duplicate Mini DistMuon FQN {fqn!r}")
                contract = _make_contract(fqn, *inventory[fqn], ep=ep)
                _validate_storage(fqn, param, contract)
                self._contracts[fqn] = contract
                # Keep one physical layer and role per default transport bucket.
                bucket = ".".join(fqn.split(".")[:2]) + (".experts" if contract.expert else ".dense")
                bucket_names.setdefault(bucket, []).append(fqn)
            if ep == 8 and (
                len({id(param) for _, param in records}) != len(records)
                or any(param.to_local().device.index != torch.cuda.current_device() for _, param in records)
            ):
                raise ValueError("Mini EP8 DistMuon requires unique parameters on the current rank's CUDA device")
        self._base_lr = float(lr)
        self._ns_dtype = ns_dtype
        self._ns_backend = ns_backend
        self._compile_ns = compile_ns
        self._ns_inductor_deterministic = ns_inductor_deterministic
        compile_binding = compile_ns if ns_inductor_deterministic is None else (compile_ns, ns_inductor_deterministic)
        tag = _EP8_TAG if ep == 8 else _TAG
        self._recipe_tag = (
            tag if ns_backend == "titaninfra" else f"{tag}_torchtitan_ns",
            str(ns_dtype),
            compile_binding,
            ns_steps,
            nesterov,
            momentum,
            adjust_lr_fn,
            weight_decay,
        )
        names, params = zip(*records, strict=True)
        if bucket_configs is None:
            bucket_configs = tuple(BucketConfig(tuple(items), name=bucket) for bucket, items in bucket_names.items())
        super().__init__(
            [{"params": params, "param_names": names, "inkling2_dist_muon_recipe": self._recipe_tag}],
            compute_sharding_by_fqn={name: contract.upstream_layout for name, contract in self._contracts.items()},
            bucket_configs=bucket_configs,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
        )

    def _validate_groups(self):
        super()._validate_groups()
        self._validate_recipe(self.param_groups[0])

    def _validate_recipe(self, group):
        if self._ns_backend == "torchtitan" and (
            group.get("ns_coefficients") != (3.4445, -4.7750, 2.0315)
            or group.get("eps") != 1e-7
            or getattr(self, "_normalizer", None) is not None
        ):
            raise ValueError("native DistMuon reference requires the pinned default coefficients and normalization")
        if (
            group.get("inkling2_dist_muon_recipe") != self._recipe_tag
            or (group["ns_steps"], group["nesterov"], group["momentum"], group["adjust_lr_fn"], group["weight_decay"])
            != self._recipe_tag[3:]
        ):
            raise ValueError("Mini DistMuon state requires the same full-matrix optimizer recipe")
        if tuple(group["param_names"]) != tuple(self._contracts):
            raise ValueError("Mini DistMuon state changed its canonical parameter order")

    def load_state_dict(self, state_dict):
        groups = state_dict.get("param_groups")
        if not groups or len(groups) != 1:
            raise ValueError("Mini DistMuon state requires one full-matrix optimizer group")
        self._validate_recipe(groups[0])
        return super().load_state_dict(state_dict)

    def _fqn_checkpoint_binding(self):
        names = tuple(self._contracts)
        key = f"param_groups.{names[0]}.inkling2_dist_muon_group_sha256"
        payload = json.dumps((names, self._base_lr, self._recipe_tag), separators=(",", ":"), allow_nan=False).encode()
        return key, hashlib.sha256(payload).hexdigest()

    def fqn_state_dict(self):
        """Save a FQN-flat state for TorchTitan containers with an exact group binding."""
        init_optim_state(self)
        flat = get_flat_optim_state_dict(self)
        key, digest = self._fqn_checkpoint_binding()
        flat[key] = digest
        return flat

    def load_fqn_state_dict(self, flat):
        """Restore one group from the container's merged FQN-flat checkpoint."""
        key, digest = self._fqn_checkpoint_binding()
        if flat.get(key) != digest:
            raise ValueError("Mini DistMuon FQN checkpoint requires the same group membership and base recipe")
        (group,) = self.param_groups
        names = tuple(self._contracts)
        for field in group.keys() - {"params", "param_names", "capturable"}:
            keys = [f"param_groups.{name}.{field}" for name in names]
            if any(key not in flat for key in keys):
                raise ValueError(f"Mini DistMuon FQN checkpoint is missing group field {field!r}")
            expected = flat[keys[0]]
            if any(flat[key] != expected for key in keys[1:]):
                raise ValueError(f"Mini DistMuon FQN checkpoint disagrees across group members on {field!r}")
        if any(f"state.{name}.momentum_buffer" not in flat for name in names):
            raise ValueError("Mini DistMuon FQN checkpoint is missing parameter momentum")
        init_optim_state(self)
        restored = _unflatten_optim_state_dict(self, flat)
        restored["param_groups"][0]["param_names"] = names
        return self.load_state_dict(restored)

    def _group_signature(self, compute_layout):
        return (*super()._group_signature(compute_layout), self._recipe_tag)

    def _initialize_plan(self, compute_layouts):
        with _agree_ep8_validation(self._ep, "compute plan"):
            super()._initialize_plan(compute_layouts)
            self._validate_complete_plan()

    def _validate_complete_plan(self):
        self._owns_dense_matrix = {}
        for item in self._parameter_compute_layouts:
            contract = self._contracts[item.fqn]
            expected = (
                {"dp_replicate": Replicate(), "edp_shard": Replicate(), "ep": Shard(0)}
                if contract.expert
                else {"dp_replicate": Replicate(), "dp_shard": Owned()}
            )
            if contract.ep == 8:
                expected = dict(contract.kernel_layout.shardings_by_mesh_axis)
            if (
                dict(item.resolved_compute_layout_signature) != expected
                or tuple(item.lr_reference_shape) != contract.shape[-2:]
                or item.storage_is_compute_ready != contract.expert
            ):
                raise ValueError(f"{item.fqn!r} does not resolve to the complete Mini matrix layout")
        for bucket in self._bucket_plans:
            if not isinstance(bucket, _RedistributionBucketPlan):
                continue
            participants = bucket.group.participants
            for item, plan in zip(bucket.redistributed_items, bucket.redistribution_plans, strict=True):
                contract = self._contracts[item.fqn]
                if contract.expert or len(participants) != contract.degrees["dp_shard"]:
                    raise ValueError(f"{item.fqn!r} has an unexpected Mini FlexShard transport group")
                owner = _dense_owner(item.fqn, contract.shape, (plan.compute_partition(rank) for rank in participants))
                self._owns_dense_matrix[item.fqn] = owner == bucket.group.local_participant
        if self._owns_dense_matrix.keys() != {name for name, c in self._contracts.items() if not c.expert}:
            raise ValueError("incomplete Mini dense FlexShard ownership plan")

    def _compute_update(self, compute_layout, compute):
        fqn = compute_layout.fqn
        contract = self._contracts[fqn]
        direction = {
            "titaninfra": inkling2_dist_muon_direction_,
            "torchtitan": inkling2_dist_muon_native_direction_,
        }[self._ns_backend]
        direction(
            compute,
            fqn=fqn,
            global_shape=tuple(compute_layout.param.shape),
            compute_layout=contract.kernel_layout,
            mesh_degrees=contract.degrees,
            owned=self._owns_dense_matrix.get(fqn),
            steps=self._group(compute_layout)["ns_steps"],
            ns_dtype=self._ns_dtype,
            compile_ns=self._compile_ns,
            ns_inductor_deterministic=self._ns_inductor_deterministic,
        )
