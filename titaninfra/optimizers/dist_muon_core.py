"""TitanInfra DistMuon math on TorchTitan's complete-matrix transport plan."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor
from torchtitan.components.optim.optimizer import DistMuon as TorchTitanDistMuon
from torchtitan.distributed.flex_shard import DistMuon as FlexShardDistMuon
from torchtitan.distributed.flex_shard.dist_muon import (
    _adjust_muon_learning_rate,
    _apply_muon_update,
    _prepare_muon_input,
)

from titaninfra.optimizers import muon


def dense_owner(fqn: str, shape: tuple[int, ...], partitions) -> int:
    """Only a full zero-offset region counts as a dense matrix owner."""
    owner = None
    for partition in partitions:
        regions = partition.logical_regions
        if not regions and partition.tensor_shape == (0, *shape[1:]):
            continue
        if (
            owner is not None
            or partition.tensor_shape != shape
            or len(regions) != 1
            or regions[0].offsets != (0,) * len(shape)
            or regions[0].shape != shape
        ):
            raise ValueError(f"{fqn!r} FlexShard plan divides or duplicates a logical matrix")
        owner = partition.participant
    if owner is None:
        raise ValueError(f"{fqn!r} has no complete matrix owner")
    return owner


@torch.no_grad()
def quintic_direction_(
    compute: Tensor,
    *,
    steps: int,
    ns_dtype: torch.dtype = torch.bfloat16,
    compile_ns: bool = False,
    ns_inductor_deterministic: bool | None = None,
) -> None:
    """Run MuonAdamW's kernel once per logical matrix, including each gate and up."""
    if not compute.numel():
        return
    # A BlockShard view can be strided. Only collapse batch axes, and
    # always write back to the supplied view, even if reshape made a copy.
    matrices = compute if compute.ndim == 2 else compute.reshape(-1, *compute.shape[-2:])
    transpose = matrices.shape[-2] < matrices.shape[-1]
    operand = (matrices.mT if transpose else matrices).to(ns_dtype)
    if matrices.ndim == 2:
        eager, compiled = muon._newton_schulz_impl, muon._newton_schulz_compiled
    else:
        eager, compiled = muon._batched_newton_schulz_impl, muon._batched_newton_schulz_compiled
    kernel = compiled if compile_ns else eager
    if ns_inductor_deterministic is not None:
        kernel = muon._compile_ns_with_determinism(eager, ns_inductor_deterministic)
    direction = kernel(operand, steps)
    compute.copy_((direction.mT if transpose else direction).reshape(compute.shape))


class DistMuon(TorchTitanDistMuon):
    """Keep FlexShard's momentum, ownership, redistribution, decay and writeback.

    The configurable entry point lets TorchTitan build the transport meshes.
    Adapters with validated, pre-built meshes use _init_matrix_group instead.
    Neither entry point replaces the distributed optimizer step.
    """

    dist_muon_layout = "mla_kda"
    _ns_dtype = torch.bfloat16
    _compile_ns = False
    _ns_backend = "titaninfra"
    _ns_inductor_deterministic: bool | None = None
    _observed_kernels: set[str] | None = None

    @dataclass(kw_only=True, slots=True)
    class Config(TorchTitanDistMuon.Config):
        ns_backend: str = "titaninfra"
        compile_ns: bool = False

    def __init__(self, config: Config, *, params, parallelism_context=None):
        if config.ns_backend not in ("titaninfra", "torchtitan") or config.compile_ns is not False:
            raise ValueError("The block layout requires eager TitanInfra or TorchTitan DistMuon")
        self._ns_backend = config.ns_backend
        super().__init__(config, params=params, parallelism_context=parallelism_context)

    def _init_matrix_group(self, groups: list[dict[str, Any]], **kwargs) -> None:
        """Reuse the meshes already created for this adapter's learning-rate groups."""
        FlexShardDistMuon.__init__(self, groups, **kwargs)

    @staticmethod
    def _matrix_settings(steps: int) -> dict[str, Any]:
        return dict(adjust_lr_fn="match_rms_adamw", ns_coefficients=matrix_coefficients(steps), eps=1e-7)

    @property
    def ns_backend(self) -> str:
        return self._ns_backend

    @property
    def ns_dtype(self) -> torch.dtype:
        return self._ns_dtype

    @property
    def compile_ns(self) -> bool:
        return self._compile_ns

    def _validate_compute_view(self, item, compute: Tensor) -> None:
        """The pinned BlockShard planner constructs only complete logical blocks."""
        views = self._matrix_views_by_fqn[item.fqn]
        if sum(math.prod(view.shape) for view in views) != compute.numel():
            raise ValueError(f"{item.fqn!r} requires complete logical matrices")

    def _compute_update(self, compute_layout, compute: Tensor) -> None:
        self._validate_compute_view(compute_layout, compute)
        if not compute.numel():
            return
        if self._ns_backend == "torchtitan":
            super()._compute_update(compute_layout, compute)
            if self._observed_kernels is not None:
                self._observed_kernels.add("torchtitan._zeropower_via_newtonschulz")
            return
        group = self._group(compute_layout)
        staged = compute
        if self._ns_device is not None and self._ns_device != compute.device:
            staged = compute.to(self._ns_device, non_blocking=False)

        # The transport callback applies row factors on the storage side
        # after redistribution. Local heterogeneous blocks need the same
        # relative factors here, before the single common LR adjustment.
        reference = None
        if compute_layout.storage_is_compute_ready:
            reference = _adjust_muon_learning_rate(1.0, group["adjust_lr_fn"], compute_layout.lr_reference_shape)
        for view in self._matrix_views_by_fqn[compute_layout.fqn]:
            matrices = view.view_as_matrix_batch(staged)
            self._direction(matrices, group["ns_steps"])
            if reference is not None:
                ratio = _adjust_muon_learning_rate(1.0, group["adjust_lr_fn"], matrices.shape[-2:])
                if ratio != reference:
                    matrices.mul_(ratio / reference)
        if staged is not compute:
            compute.copy_(staged, non_blocking=False)

    def _direction(self, matrices: Tensor, steps: int) -> None:
        quintic_direction_(
            matrices,
            steps=steps,
            ns_dtype=self._ns_dtype,
            compile_ns=self._compile_ns,
            ns_inductor_deterministic=self._ns_inductor_deterministic,
        )
        if self._observed_kernels is not None:
            kernel = "_newton_schulz" if matrices.ndim == 2 else "_batched_newton_schulz"
            self._observed_kernels.add("muon." + kernel + ("_compiled" if self.compile_ns else "_impl"))


def matrix_coefficients(steps: int) -> tuple[tuple[float, float, float], ...]:
    """Record the actual per-step coefficient schedule in native parameter groups."""
    coefficients = muon._NS_COEFFS_QUINTIC
    return tuple(coefficients[min(i, len(coefficients) - 1)] for i in range(steps))


class LocalMatrixDistMuon(DistMuon):
    """Single-device Muon on complete tensors with the same momentum and writeback as FlexShard."""

    dist_muon_layout = "matrix"

    def __init__(self, entries, *, matrices, **settings):
        names, params = zip(*entries, strict=True)
        self._shapes = {name: matrices[name].shape for name in names}
        self._param_groups_frozen = False
        # FlexShard's constructor requires DTensors and a communicator. Keep its
        # group contract for native FQN checkpointing without initializing either.
        torch.optim.Optimizer.__init__(
            self,
            [{"params": params, "param_names": names}],
            {**settings, **self._matrix_settings(settings["ns_steps"])},
        )
        self._validate_groups()
        self._param_groups_frozen = True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        (group,) = self.param_groups
        # Check the whole group before changing any momentum, as in FlexShard.
        for name, param in zip(group["param_names"], group["params"], strict=True):
            grad = param.grad
            buffer = self.state.get(param, {}).get("momentum_buffer")
            if (
                tuple(param.shape) != self._shapes[name]
                or isinstance(param, DTensor)
                or grad is None
                or grad.layout != torch.strided
                or isinstance(grad, DTensor)
                or grad.shape != param.shape
                or (
                    buffer is not None
                    and (
                        buffer.shape != param.shape
                        or buffer.dtype != param.dtype
                        or buffer.device != param.device
                        or isinstance(buffer, DTensor)
                    )
                )
            ):
                raise RuntimeError(f"{name!r} requires a complete local matrix, gradient and momentum")
        for param in group["params"]:
            state = self.state[param]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(param)
            direction = self._prepare_direction(param, state["momentum_buffer"], group)
            self._direction(direction, group["ns_steps"])
            self._write_direction(param, direction, group)
        return loss

    def _prepare_direction(self, param: Tensor, momentum: Tensor, group: dict[str, Any]) -> Tensor:
        return _prepare_muon_input(
            param.grad, momentum, momentum=group["momentum"], nesterov=group["nesterov"], out=torch.empty_like(param)
        )

    @staticmethod
    def _write_direction(param: Tensor, direction: Tensor, group: dict[str, Any]) -> None:
        # A projection can be a batch of logical heads in the compute view.
        # Apply its per-matrix scale once, writing the physical parameter once.
        _apply_muon_update(
            param,
            direction.view_as(param),
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            adjust_lr_fn=group["adjust_lr_fn"],
            compute_matrix_shape=direction.shape[-2:],
        )


def bind_update_receipt(container: torch.optim.Optimizer) -> None:
    """Observe one real container update, excluding DCP's zero-LR leaf initialization."""
    leaves = tuple(container.optimizers)
    matrices = tuple(opt for opt in leaves if isinstance(opt, DistMuon))
    if not matrices:
        return
    container.dist_muon_first_update = None

    def begin(owner, _args, _kwargs):
        if owner.dist_muon_first_update is None:
            for leaf in matrices:
                leaf._observed_kernels = set()

    def finish(owner, _args, _kwargs):
        if owner.dist_muon_first_update is not None:
            return
        groups = []
        for optimizer in leaves:
            is_matrix = isinstance(optimizer, DistMuon)
            for group in optimizer.param_groups:
                record = {
                    "optimizer": "DistMuon" if is_matrix else "AdamW",
                    "members": tuple(group["param_names"]),
                    "lr": float(group["lr"]),
                    "weight_decay": group["weight_decay"],
                }
                if is_matrix:
                    record.update(
                        layout=optimizer.dist_muon_layout,
                        ns_backend=optimizer.ns_backend,
                        ns_dtype=str(optimizer.ns_dtype),
                        compile_ns=optimizer.compile_ns,
                        ns_steps=group["ns_steps"],
                        adjust_lr_fn=group["adjust_lr_fn"],
                        local_kernels=sorted(optimizer._observed_kernels),
                    )
                groups.append(record)
        for leaf in matrices:
            leaf._observed_kernels = None
        owner.dist_muon_first_update = groups
        logging.getLogger(__name__).info("DistMuon first update %s", json.dumps(groups))

    container.register_step_pre_hook(begin)
    container.register_step_post_hook(finish)
