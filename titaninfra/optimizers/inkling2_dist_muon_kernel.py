"""Local Newton–Schulz direction for explicit Inkling-2 DistMuon evaluation."""

from functools import cache

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard
from torchtitan.distributed.flex_shard import ComputeLayout, Owned

from titaninfra.optimizers.inkling2_dist_muon_preflight import (
    _DENSE_PLAN,
    _EXPERT_PLAN,
    _MESH,
    _NATIVE_DENSE,
    _NATIVE_EXPERT,
    _language_inventory,
)
from titaninfra.optimizers.muon import (
    _batched_newton_schulz_compiled,
    _batched_newton_schulz_impl,
    _compile_ns_with_determinism,
    _newton_schulz_compiled,
    _newton_schulz_impl,
)


@cache
def _matrix_inventory():
    return _language_inventory()


def _validate_compute_shape(
    compute: torch.Tensor,
    *,
    fqn: str,
    global_shape: tuple[int, ...],
    compute_layout: ComputeLayout,
    mesh_degrees: dict[str, int],
    owned: bool | None,
) -> None:
    expected = _matrix_inventory().get(fqn) if isinstance(fqn, str) else None
    if expected is None or expected[1] not in (_NATIVE_DENSE, _NATIVE_EXPERT):
        raise ValueError(f"no complete-matrix Mini DistMuon inventory entry for {fqn!r}")
    shape, role = expected
    if tuple(global_shape) != shape:
        raise ValueError(f"global shape for {fqn} must match Mini inventory {shape}")
    if not isinstance(compute_layout, ComputeLayout):
        raise ValueError(f"{fqn} requires an actual FlexShard ComputeLayout")
    if compute_layout.compute_dtype not in (None, compute.dtype):
        raise ValueError(f"{fqn} compute dtype does not match the FlexShard layout")

    if role == _NATIVE_DENSE:
        plan = _DENSE_PLAN
        degrees = {
            "dp_replicate": _MESH["data_parallel_replicate_degree"],
            "dp_shard": _MESH["data_parallel_shard_degree"],
        }
        placements = {"dp_replicate": Replicate(), "dp_shard": Owned()}
        if mesh_degrees == {"dp_shard": 8}:
            degrees = {"dp_shard": 8}
            placements = {"dp_shard": Owned()}
        order = {}
        if type(owned) is not bool:
            raise ValueError(f"{fqn} dense compute requires actual FlexShard ownership")
        local_shape = shape if owned else (0, shape[-1])
    else:
        plan = _EXPERT_PLAN
        degrees = plan["mesh_degrees"]
        placements = {"dp_replicate": Replicate(), "edp_shard": Shard(0), "ep": Shard(0)}
        order = {0: tuple(plan["shard_order_dim_0"])}
        if mesh_degrees == {"edp_shard": 1, "ep": 8}:
            degrees = {"edp_shard": 1, "ep": 8}
            placements = {"edp_shard": Replicate(), "ep": Shard(0)}
            order = {}
        if owned is not None:
            raise ValueError(f"{fqn} expert compute uses whole expert shards without an owner flag")
        experts, remainder = divmod(shape[0], degrees["ep"] * degrees["edp_shard"])
        if remainder:
            raise ValueError(f"{fqn} uneven expert ownership is outside the validated layout")
        local_shape = (experts, *shape[1:])

    if (
        mesh_degrees != degrees
        or dict(compute_layout.shardings_by_mesh_axis) != placements
        or dict(compute_layout.shard_order_by_tensor_dim) != order
    ):
        raise ValueError(f"{fqn} compute layout must match Mini inventory plan {placements}")
    if tuple(compute.shape) != local_shape:
        raise ValueError(
            f"{fqn} must have complete logical matrices with local shape {local_shape}; got {tuple(compute.shape)}"
        )


@torch.no_grad()
def inkling2_dist_muon_direction_(
    compute: torch.Tensor,
    *,
    fqn: str,
    global_shape: tuple[int, ...],
    compute_layout: ComputeLayout,
    mesh_degrees: dict[str, int],
    steps: int,
    ns_dtype: torch.dtype,
    compile_ns: bool,
    owned: bool | None = None,
    ns_inductor_deterministic: bool | None = None,
) -> None:
    """Replace a local full-matrix compute view with the quintic NS direction.

    Pass the live FlexShard layout, mesh degrees and dense ownership;
    the trusted inventory supplies the matrix boundaries. On non-owner
    dense ranks only an empty [0, N] view is accepted. Expert W13 retains
    separate gate/up matrices. Redistribution, momentum and LR scaling
    remain the optimizer's responsibility.
    """
    if not isinstance(compute, torch.Tensor) or isinstance(compute, DTensor) or compute.layout != torch.strided:
        raise ValueError("Inkling DistMuon NS requires a local strided tensor")
    if compute.device.type not in ("cpu", "cuda"):
        raise ValueError("Inkling DistMuon NS requires a CPU or CUDA compute tensor")
    if compute.dtype not in (torch.float32, torch.bfloat16) or ns_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Inkling DistMuon NS requires FP32 or BF16 tensor and compute dtypes")
    if type(steps) is not int or steps < 1 or type(compile_ns) is not bool:
        raise ValueError("Inkling DistMuon NS requires positive integer steps and a boolean compile flag")
    if ns_inductor_deterministic is not None and (type(ns_inductor_deterministic) is not bool or not compile_ns):
        raise ValueError("Mini DistMuon requires compile_ns=True for explicit Inductor determinism")
    ep8 = mesh_degrees in ({"dp_shard": 8}, {"edp_shard": 1, "ep": 8})
    if ep8 and (compile_ns or ns_dtype != torch.bfloat16):
        raise ValueError("Mini EP8 DistMuon requires eager BF16 Newton–Schulz")
    _validate_compute_shape(
        compute,
        fqn=fqn,
        global_shape=global_shape,
        compute_layout=compute_layout,
        mesh_degrees=mesh_degrees,
        owned=owned,
    )
    if compute.numel() == 0:
        return

    matrices = compute.flatten(0, 1) if compute.ndim == 4 else compute
    # Match legacy Muon's tall orientation before NS. Orientation can change BF16 rounding.
    transpose = matrices.shape[-2] < matrices.shape[-1]
    ns_input = (matrices.mT if transpose else matrices).to(ns_dtype)
    if matrices.ndim == 2:
        eager, compiled = _newton_schulz_impl, _newton_schulz_compiled
    else:
        eager, compiled = _batched_newton_schulz_impl, _batched_newton_schulz_compiled
    kernel = compiled if compile_ns else eager
    if ns_inductor_deterministic is not None:
        kernel = _compile_ns_with_determinism(eager, ns_inductor_deterministic)
    direction = kernel(ns_input, steps)
    if transpose:
        direction = direction.mT
    compute.copy_(direction.reshape(compute.shape))


@torch.no_grad()
def inkling2_dist_muon_native_direction_(
    compute: torch.Tensor,
    *,
    fqn: str,
    global_shape: tuple[int, ...],
    compute_layout: ComputeLayout,
    mesh_degrees: dict[str, int],
    steps: int,
    ns_dtype: torch.dtype,
    compile_ns: bool,
    owned: bool | None = None,
    ns_inductor_deterministic: bool | None = None,
) -> None:
    """Opt-in upstream DistMuon's default Newton–Schulz direction.

    This calls the pinned TorchTitan implementation used by DistMuon itself,
    with its default coefficients and epsilon, on the verified compute view.
    All leading dimensions enumerate independent matrices (including W13's
    gate/up axis). FlexShard still owns momentum, redistribution and updates.
    """
    if not isinstance(compute, torch.Tensor) or isinstance(compute, DTensor) or compute.layout != torch.strided:
        raise ValueError("Inkling DistMuon NS requires a local strided tensor")
    if compute.device.type not in ("cpu", "cuda"):
        raise ValueError("Inkling DistMuon NS requires a CPU or CUDA compute tensor")
    if compute.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Inkling DistMuon NS requires FP32 or BF16 tensor dtype")
    if type(steps) is not int or steps < 1:
        raise ValueError("Inkling DistMuon NS requires positive integer steps")
    if ns_dtype != torch.bfloat16 or compile_ns is not False or ns_inductor_deterministic is not None:
        raise ValueError("native DistMuon requires eager BF16 Newton–Schulz")
    _validate_compute_shape(
        compute,
        fqn=fqn,
        global_shape=global_shape,
        compute_layout=compute_layout,
        mesh_degrees=mesh_degrees,
        owned=owned,
    )
    if compute.numel() == 0:
        return

    # DistMuon's native _compute_update delegates to this actual kernel.
    # Keep TorchTitan's numerical orientation, normalization and dispatch.
    from torchtitan.distributed.flex_shard.dist_muon import _zeropower_via_newtonschulz

    direction = _zeropower_via_newtonschulz(
        compute,
        ns_coefficients=(3.4445, -4.7750, 2.0315),
        ns_steps=steps,
        eps=1e-7,
    )
    compute.copy_(direction)
