"""Bind complete matrix batches to the actual optimizer storage mesh."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
    _dtensor_storage_region_for_participant,
    _RedistributionBucketPlan,
)
from torchtitan.distributed.flex_shard.dist_muon import _apply_muon_update
from torchtitan.distributed.fsdp import resolve_fsdp_mesh, resolve_sparse_fsdp_mesh

from titaninfra.optimizers._dist_muon_matrix import ep_edp_expert_layout
from titaninfra.optimizers.dist_muon_core import DistMuon, LocalMatrixDistMuon, dense_owner

if TYPE_CHECKING:
    from torchtitan.distributed.parallelism_context import ParallelismContext

    from titaninfra.config import AdamWConfig, DistMuonConfig
    from titaninfra.optimizers._dist_muon_heads import HeadBlocks
    from titaninfra.optimizers._dist_muon_matrix import MatrixPlan, MatrixSpec, QKVPlan
    from titaninfra.optimizers.dist_muon_container import MatrixDistMuonContainer


def matrix_layout(name: str, param: DTensor, spec: MatrixSpec, *, ep: int) -> ComputeLayout:
    """Gather dense rows/columns to one owner or redistribute stacked rows by matrix."""
    mesh = param.device_mesh
    axes = mesh.mesh_dim_names
    if spec.expert and ep > 1:
        placement = param.placements[-1]
        if (
            axes not in (("ep",), ("edp_shard", "ep"))
            or mesh.shape[-1] != ep
            or type(placement) is not Shard
            or placement.dim != 0
        ):
            raise ValueError(f"{name!r} requires expert-first Shard(0) on EP")
        if len(axes) == 2:
            edp = param.placements[0]
            # FSDP shards rows when there are fewer experts than storage ranks.
            if not (
                (type(edp) is _StridedShard and edp.dim == 0 and edp.split_factor == ep)
                or (type(edp) is Shard and edp.dim in (param.ndim - 2, param.ndim - 1))
                or (mesh.shape[0] == 1 and (type(edp) is Replicate or (type(edp) is Shard and edp.dim == 0)))
            ):
                raise ValueError(f"{name!r} has unsupported EDP placement {edp!r}")
            if mesh.shape[0] > 1:
                return ep_edp_expert_layout()
        target = {"ep": Shard(0)}
    else:
        if axes != ("dp_shard",):
            raise ValueError(f"{name!r} requires the dense dp_shard storage mesh")
        (placement,) = param.placements
        if not (
            (type(placement) is Shard and placement.dim in (0, param.ndim - 2, param.ndim - 1))
            or (mesh.size() == 1 and type(placement) is Replicate)
        ):
            raise ValueError(f"{name!r} has unsupported matrix storage {placement!r}")
        target = {"dp_shard": Owned() if param.ndim == 2 else Shard(0)}
    return ComputeLayout(shardings_by_mesh_axis=target, compute_dtype=torch.bfloat16)


def matrix_factory(
    plan: MatrixPlan,
    context: ParallelismContext | None,
    *,
    local_leaf: Callable[..., DistMuon] = LocalMatrixDistMuon,
    sharded_leaf: Callable[..., DistMuon] | None = None,
    replicated_group: dist.ProcessGroup | None = None,
) -> Callable[..., DistMuon]:
    """Fail before leaf construction if the complete local or FlexShard path cannot be proved."""
    world = dist.get_world_size() if dist.is_initialized() else 1
    ep = 1 if context is None else context.ep
    if replicated_group is not None:
        # The detached trainer owns gradient synchronization and clipping.
        # Only a complete local replica can skip the FlexShard transport.
        if (
            not dist.is_initialized()
            or not isinstance(replicated_group, dist.ProcessGroup)
            or dist.get_rank(replicated_group) < 0
            or context is not None
            or local_leaf is not LocalMatrixDistMuon
            or sharded_leaf is not None
        ):
            raise ValueError("Replicated matrix DistMuon requires membership in the draft gradient group only")
    elif (context is None and world != 1) or (
        context is not None
        and (
            context.dp_shard != world
            or context.dp_replicate != 1
            or (context.tp, context.pp, context.cp) != (1, 1, 1)
            or world % ep
        )
    ):
        raise ValueError("Matrix DistMuon requires a single device or a pure DP shard mesh with optional EP")
    trainable = {name: param for entries in plan.groups.values() for name, param in entries}
    if not plan.matrices:
        raise ValueError("Matrix DistMuon requires at least one trainable matrix")
    for name, spec in plan.matrices.items():
        param = trainable[name]
        if tuple(param.shape) != spec.shape or tuple(param.shape[-2:]) != spec.matrix_shape:
            raise ValueError(f"{name!r} lost its complete matrix axes")
    if len({p.device for p in trainable.values()}) != 1 or any(
        p.is_meta or p.dtype not in (torch.float32, torch.bfloat16) for p in trainable.values()
    ):
        raise ValueError("Matrix DistMuon requires materialized FP32 or BF16 parameters on one device per rank")

    if replicated_group is not None:
        if any(
            isinstance(p, DTensor) or p.dtype != torch.float32 or p.layout != torch.strided for p in trainable.values()
        ):
            raise ValueError("Replicated matrix DistMuon requires complete dense FP32 draft parameters")
        return partial(LocalMatrixDistMuon, matrices=plan.matrices)
    if world == 1 and all(not isinstance(p, DTensor) for p in trainable.values()):
        return partial(local_leaf, matrices=plan.matrices)
    if context is None or not all(isinstance(p, DTensor) for p in trainable.values()):
        raise ValueError("Matrix DistMuon requires DTensors and a live parallelism context for sharded training")

    dense, _ = resolve_fsdp_mesh(context)
    expert, _ = resolve_sparse_fsdp_mesh(context)
    layouts = {}
    for name, param in trainable.items():
        mesh = param.device_mesh
        spec = plan.matrices.get(name)
        expected = expert if spec is not None and spec.expert and ep > 1 else dense
        # AdamW can also own expert bias on the sparse mesh.
        if spec is None and mesh.mesh_dim_names != dense.mesh_dim_names:
            expected = expert
        if (
            expected is None
            or mesh.mesh_dim_names != expected.mesh_dim_names
            or not torch.equal(mesh.mesh, expected.mesh)
            or mesh.get_coordinate() is None
        ):
            raise ValueError(f"{name!r} does not match the active matrix storage mesh")
        if spec is not None:
            layouts[name] = matrix_layout(name, param, spec, ep=ep)
            region = _dtensor_storage_region_for_participant(param, mesh.get_rank())
            if tuple(param.to_local().shape) != region.shape:
                raise ValueError(f"{name!r} local storage does not match its global shard")
    return partial(sharded_leaf or ShardedMatrixDistMuon, matrices=plan.matrices, layouts=layouts)


def build_draft_optimizer(
    decoder: torch.nn.Module,
    config: AdamWConfig | DistMuonConfig,
    *,
    group: dist.ProcessGroup | None = None,
    shared_weights: Iterable[torch.Tensor] = (),
) -> torch.optim.AdamW | MatrixDistMuonContainer:
    """Build a private optimizer for an unsharded decoder using the resolved draft rates.

    Delayed target binding still checks shared storage on every draft step.
    The trainer averages gradients once in this group before calling step().
    """
    from torchtitan.components.optim import AdamW

    from titaninfra.config import AdamWConfig, DistMuonConfig
    from titaninfra.optimizers.dist_muon_container import MatrixDistMuonContainer

    params = [p for p in decoder.parameters() if p.requires_grad]
    if not params or any(
        isinstance(p, DTensor)
        or p.is_meta
        or p.device != params[0].device
        or p.layout != torch.strided
        or p.dtype != torch.float32
        for p in params
    ):
        raise ValueError("Draft optimizer requires complete local FP32 parameters on one device")
    storage = {p.untyped_storage().data_ptr() for p in params if p.numel()}
    if len(storage) != sum(p.numel() > 0 for p in params):
        raise ValueError("Draft optimizer parameters must not alias another parameter's storage")
    if any(p.device == params[0].device and p.untyped_storage().data_ptr() in storage for p in shared_weights):
        raise ValueError("Draft optimizer must not share storage with target-policy weights")
    if not isinstance(config, (AdamWConfig, DistMuonConfig)):
        raise TypeError("Expected a resolved AdamW or DistMuon draft optimizer")
    if config.implementation != "for-loop" or config.state_dtype != "fp32" or config.layer_lr_overrides:
        raise ValueError("Draft training requires private FP32 for-loop AdamW groups without layer overrides")

    adam = dict(
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        weight_decay=config.weight_decay,
        foreach=False,
        fused=False,
    )
    if isinstance(config, AdamWConfig):
        if config.adamw_moment_cpu_offload_fraction:
            raise ValueError("Draft AdamW requires local moments")
        return torch.optim.AdamW(params, **adam)
    if (
        not config.has_matrix_threshold
        or config.muon_ns_dtype != "bf16"
        or config.dist_muon_compile_ns
        or config.dist_muon_ns_backend not in (None, "titaninfra")
        or config.muon_lr != config.lr
    ):
        raise ValueError("Draft DistMuon requires whole matrices, eager TitanInfra BF16 NS and one private base rate")
    recipe = MatrixDistMuonContainer.Config(
        optimizers=[],
        adamw=AdamW.Config(pattern=".*", **adam),
        muon_lr=config.muon_lr,
        muon_min_ndim_size=config.muon_min_ndim_size,
        muon_momentum=config.muon_momentum,
        muon_nesterov=config.muon_nesterov,
        muon_ns_steps=config.muon_ns_steps,
        muon_scale_factor=config.muon_scale_factor,
        muon_weight_decay=config.muon_weight_decay,
        max_nccl_ctas_for_comms=config.max_nccl_ctas_for_comms or 0,
    )
    return MatrixDistMuonContainer(
        recipe, model_parts=[decoder], replicated_group=group if group is not None else dist.group.WORLD
    )


def qkv_factory(plan: QKVPlan, context: ParallelismContext | None) -> Callable[..., DistMuon]:
    """Keep matrix ownership and storage checks. Partition only declared Muon projections."""
    if not plan.heads:
        raise ValueError("Per-head DistMuon requires trainable QKV matrices")
    for name, head in plan.heads.items():
        spec = plan.matrix.matrices.get(name)
        if spec is None or spec.shape != head.shape or len(head.widths) != 1:
            raise ValueError(f"{name!r} requires a complete QKV matrix with uniform head width")
    return matrix_factory(
        plan.matrix,
        context,
        local_leaf=partial(_LocalQKV, heads=plan.heads),
        sharded_leaf=partial(_ShardedQKV, heads=plan.heads),
    )


class _LocalQKV(LocalMatrixDistMuon):
    dist_muon_layout = "qkv"

    def __init__(self, entries, *, heads: dict[str, HeadBlocks], **kwargs):
        self._heads = {id(p): heads[name] for name, p in entries if name in heads}
        super().__init__(entries, **kwargs)

    def _prepare_direction(self, param, momentum, group):
        full = super()._prepare_direction(param, momentum, group)
        if (head := self._heads.get(id(param))) is None:
            return full
        (batch,) = head.views(full)
        return batch


class ShardedMatrixDistMuon(DistMuon):
    """Keep FlexShard's communication, momentum, writeback and distributed step."""

    dist_muon_layout = "matrix"

    def __init__(self, entries, *, matrices: dict[str, MatrixSpec], layouts: dict[str, ComputeLayout], **settings):
        names, params = zip(*entries, strict=True)
        self._matrices = {name: matrices[name] for name in names}
        buckets = defaultdict(list)
        for name, param in entries:
            if any(char in name for char in "*?["):
                raise ValueError(f"Cannot bind literal FlexShard bucket for {name!r}")
            # Limit live scratch to a module and keep dense and expert transports separate.
            parent = name.rsplit(".", 2)[0] if name.count(".") >= 2 else ""
            buckets[(parent, matrices[name].expert, param.dtype)].append(name)
        self._init_matrix_group(
            [{"params": params, "param_names": names}],
            compute_sharding_by_fqn={name: layouts[name] for name in names},
            bucket_configs=tuple(BucketConfig(tuple(members), name=members[0]) for members in buckets.values()),
            **self._matrix_settings(settings["ns_steps"]),
            **settings,
        )

    def _initialize_plan(self, compute_layouts):
        super()._initialize_plan(compute_layouts)
        for item in self._parameter_compute_layouts:
            shape = self._compute_shape(item)
            if tuple(item.lr_reference_shape) != shape[-2:] or item.fqn in self._direction_row_scale_by_fqn:
                raise ValueError(f"{item.fqn!r} has an incorrect matrix scaling reference")
            for view in self._matrix_views_by_fqn[item.fqn]:
                if len(view.shape) != len(shape) or tuple(view.shape[-2:]) != shape[-2:]:
                    raise ValueError(f"{item.fqn!r} requires complete matrix compute views")
        for bucket in self._bucket_plans:
            if not isinstance(bucket, _RedistributionBucketPlan):
                continue
            for item, plan in zip(bucket.redistributed_items, bucket.redistribution_plans, strict=True):
                partitions = (plan.compute_partition(rank) for rank in bucket.group.participants)
                self._validate_partitions(item, partitions)

    def _compute_shape(self, item) -> tuple[int, ...]:
        return self._matrices[item.fqn].shape

    def _validate_partitions(self, item, partitions) -> None:
        spec = self._matrices[item.fqn]
        if len(spec.shape) == 2:
            dense_owner(item.fqn, spec.shape, partitions)
        else:
            for partition in partitions:
                for region in partition.logical_regions:
                    if region.offsets[1:] != (0,) * (len(spec.shape) - 1) or region.shape[1:] != spec.shape[1:]:
                        raise ValueError(f"{item.fqn!r} splits a projection inside its compute batch")


def _check_head_regions(name: str, head: HeadBlocks, regions) -> None:
    """Prove complete columns and gapless, nonoverlapping heads in global row coordinates."""
    cursor = 0
    for region in sorted(regions, key=lambda part: part.offsets):
        if not region.numel:
            continue
        rows, cols = region.shape
        if region.offsets != (cursor, 0) or cols != head.columns or rows % head.widths[0]:
            raise ValueError(f"{name!r} divides or duplicates a QKV head")
        cursor += rows
    if cursor != head.shape[0]:
        raise ValueError(f"{name!r} has incomplete QKV head coverage")


class _ShardedQKV(ShardedMatrixDistMuon):
    """Use native BlockShard for row storage and Owned for column storage."""

    dist_muon_layout = "qkv"

    def __init__(self, entries, *, heads: dict[str, HeadBlocks], layouts: dict[str, ComputeLayout], **kwargs):
        self._blocks: dict[str, HeadBlocks] = {}
        self._owned: dict[str, HeadBlocks] = {}
        layouts = dict(layouts)
        for name, param in entries:
            if name not in heads:
                continue
            head = heads[name]
            (placement,) = param.placements
            # FlexShard requires row storage for a BlockShard target. A column
            # shard keeps the validated whole-matrix Owned transport instead.
            if isinstance(placement, Shard) and placement.dim == 1:
                self._owned[name] = head
            else:
                self._blocks[name] = head
                layouts[name] = ComputeLayout(
                    shardings_by_mesh_axis={"dp_shard": head.block_shard()}, compute_dtype=torch.bfloat16
                )
        super().__init__(entries, layouts=layouts, **kwargs)

    def _group_signature(self, item):
        # The native placement signature includes BlockShard widths, but Owned
        # by itself cannot distinguish two decompositions of the same projection.
        head = self._owned.get(item.fqn)
        return (*super()._group_signature(item), head.widths if head is not None else ())

    def _compute_shape(self, item) -> tuple[int, ...]:
        if (head := self._blocks.get(item.fqn)) is None:
            return super()._compute_shape(item)
        if item.compute_sharding != head.block_shard():
            raise ValueError(f"{item.fqn!r} lost its QKV head boundaries")
        if item.storage_is_compute_ready:
            regions = (_dtensor_storage_region_for_participant(item.param, rank) for rank in item.storage_mesh_ranks)
            _check_head_regions(item.fqn, head, regions)
        return (head.count, head.widths[0], head.columns)

    def _validate_partitions(self, item, partitions) -> None:
        if (head := self._blocks.get(item.fqn)) is None:
            super()._validate_partitions(item, partitions)
            return
        regions = (region for part in partitions for region in part.logical_regions)
        _check_head_regions(item.fqn, head, regions)

    def _compute_update(self, item, compute: torch.Tensor) -> None:
        if (head := self._owned.get(item.fqn)) is None:
            super()._compute_update(item, compute)
            return
        self._validate_compute_view(item, compute)
        if not compute.numel():
            return
        (view,) = self._matrix_views_by_fqn[item.fqn]
        (batch,) = head.views(view.view_as_matrix_batch(compute))
        self._direction(batch, self._group(item)["ns_steps"])

    def _apply_update(self, item, direction: torch.Tensor) -> None:
        if (head := self._owned.get(item.fqn)) is None:
            super()._apply_update(item, direction)
            return
        # The owner returned a complete direction. Apply the single logical
        # head scale to the local slice, never the physical projection scale.
        group = self._group(item)
        _apply_muon_update(
            item.param.to_local().detach(),
            direction,
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            adjust_lr_fn=group["adjust_lr_fn"],
            compute_matrix_shape=(head.widths[0], head.columns),
        )
        torch.autograd.graph.increment_version(item.param)
