"""Read-only local AdamW placement audit for the no-offload Grain reference."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch.distributed.tensor import DTensor

_MOMENTS = ("exp_avg", "exp_avg_sq")
_MAX_ISSUES = 32


@dataclass(frozen=True)
class _TensorMetadata:
    device: torch.device
    dtype: torch.dtype
    shape: tuple[int, ...]
    local_device: torch.device
    local_dtype: torch.dtype
    local_shape: tuple[int, ...]
    mesh: object | None = None
    placements: tuple = ()


def _metadata(tensor):
    if not isinstance(tensor, torch.Tensor):
        return None
    if isinstance(tensor, DTensor):
        # Under no_grad this only exposes the existing shard (or a local view).
        # In particular, do not wait on an async tensor or access its values.
        local = tensor.to_local()
        mesh, placements = tensor.device_mesh, tuple(tensor.placements)
    else:
        local = tensor
        mesh, placements = None, ()
    return _TensorMetadata(
        tensor.device,
        tensor.dtype,
        tuple(tensor.shape),
        local.device,
        local.dtype,
        tuple(local.shape),
        mesh,
        placements,
    )


def _describe_mesh(mesh):
    # DeviceMesh rank coordinates are CPU metadata unrelated to model storage.
    ranks = mesh.mesh
    if ranks.device.type != "cpu":
        raise ValueError("DeviceMesh rank map is not on CPU")
    return {
        "device_type": mesh.device_type,
        "shape": tuple(mesh.shape),
        "dim_names": mesh.mesh_dim_names,
        "ranks": tuple(ranks.flatten().tolist()),
    }


def _describe_tensor(meta, mesh_id):
    return {
        "device": str(meta.device),
        "dtype": str(meta.dtype),
        "shape": meta.shape,
        "local_device": str(meta.local_device),
        "local_dtype": str(meta.local_dtype),
        "local_shape": meta.local_shape,
        "mesh": mesh_id,
        "placements": tuple(repr(placement) for placement in meta.placements),
    }


@torch.no_grad()
def audit_adamw_placement(
    model_parts,
    optimizers,
    *,
    rank: int,
    device: torch.device | str,
    expected_moment_dtype: torch.dtype | None = None,
    expected_param_dtype: torch.dtype | None = None,
) -> dict:
    """Check all trainable parameters and initialized AdamW state on one rank.

    Accept an AdamW instance, an iterable of AdamW instances, or TorchTitan's
    OptimizersContainer. Require an indexed CUDA device from the trainer.
    With no explicit moment dtype, each moment must match its own parameter's
    dtype. Pass expected_param_dtype when all trainable parameters have a
    known storage dtype. Sharded moments must match the parameter's exact
    DeviceMesh and placements, as well as global and local shapes.

    Return JSON-ready evidence and bounded failure samples. No optimizer
    state is created, no parameter values are accessed, and no collective or
    device synchronization is performed. Call at a quiescent step boundary.
    """
    device = torch.device(device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("AdamW placement audit requires the trainer's indexed CUDA device")

    counts = Counter()
    issue_counts = Counter()
    issues = []
    layout_index = {}
    layouts = []
    mesh_ids = {}
    meshes = []

    def issue(code, name, field=None, detail=None):
        issue_counts[code] += 1
        if len(issues) < _MAX_ISSUES:
            row = {"code": code, "parameter": name}
            if field is not None:
                row["field"] = field
            if detail is not None:
                row["detail"] = detail
            issues.append(row)

    def observe(field, name, meta):
        mesh_id = None
        if meta.mesh is not None:
            identity = id(meta.mesh)
            if identity not in mesh_ids:
                mesh_ids[identity] = len(meshes)
                meshes.append(_describe_mesh(meta.mesh))
            mesh_id = mesh_ids[identity]
        description = _describe_tensor(meta, mesh_id)
        key = (field, *description.values())
        if key not in layout_index:
            layout_index[key] = len(layouts)
            layouts.append({"field": field, **description, "count": 0, "example": name})
        layouts[layout_index[key]]["count"] += 1
        counts[field] += 1
        return mesh_id

    def check_cuda(name, field, meta, dtype):
        if meta.device != device or meta.local_device != device:
            issue("cuda_device_mismatch", name, field, f"{meta.device}/{meta.local_device}, expected {device}")
        if meta.dtype != dtype or meta.local_dtype != dtype:
            issue("dtype_mismatch", name, field, f"{meta.dtype}/{meta.local_dtype}, expected {dtype}")

    model_parameters = {}
    parts = tuple(model_parts)
    for index, model in enumerate(parts):
        for fqn, param in model.named_parameters():
            name = fqn if len(parts) == 1 else f"part_{index}.{fqn}"
            model_parameters.setdefault(id(param), (name, param))
    counts["frozen"] = sum(not param.requires_grad for _, param in model_parameters.values())
    counts["trainable"] = len(model_parameters) - counts["frozen"]
    if counts["trainable"] == 0:
        issue("no_trainable_parameters", None)

    if isinstance(optimizers, torch.optim.AdamW):
        optimizers = (optimizers,)
    else:
        optimizers = getattr(optimizers, "optimizers", optimizers)

    owners = {}
    for index, optimizer in enumerate(optimizers):
        counts["optimizers"] += 1
        if not isinstance(optimizer, torch.optim.AdamW):
            issue("not_adamw", None, detail=f"optimizer {index}: {type(optimizer).__name__}")
            continue
        grouped = set()
        for group in optimizer.param_groups:
            for param in group["params"]:
                identity = id(param)
                grouped.add(identity)
                if identity not in model_parameters:
                    issue("optimizer_parameter_outside_model", None, detail=f"optimizer {index}")
                    continue
                name, _ = model_parameters[identity]
                if not param.requires_grad:
                    issue("frozen_parameter_in_optimizer", name)
                    continue
                if identity in owners:
                    issue("duplicate_optimizer_parameter", name)
                    continue
                owners[identity] = (optimizer, group)
        for state_key in optimizer.state:
            if id(state_key) not in grouped:
                name, _ = model_parameters.get(id(state_key), (None, None))
                issue("optimizer_state_outside_group", name, detail=f"optimizer {index}")

    for identity, (name, param) in model_parameters.items():
        if not param.requires_grad:
            continue
        parameter = _metadata(param)
        mesh_id = observe("parameter", name, parameter)
        check_cuda(name, "parameter", parameter, expected_param_dtype or parameter.dtype)
        if mesh_id is not None:
            mesh = meshes[mesh_id]
            if mesh["device_type"] != "cuda" or rank not in mesh["ranks"]:
                issue("parameter_mesh_mismatch", name, "parameter", f"mesh {mesh_id}, rank {rank}")

        if identity not in owners:
            issue("trainable_parameter_without_optimizer", name)
            continue
        optimizer, group = owners[identity]
        # The optimizer state's defaultdict must not be indexed on missing keys.
        state = optimizer.state.get(param)
        if not isinstance(state, Mapping) or not state:
            issue("missing_optimizer_state", name)
            continue

        moments = (*_MOMENTS, "max_exp_avg_sq") if group.get("amsgrad") else _MOMENTS
        for field in moments:
            value = _metadata(state.get(field))
            if value is None:
                issue("missing_or_non_tensor_state", name, field)
                continue
            observe(field, name, value)
            check_cuda(name, field, value, expected_moment_dtype or parameter.dtype)
            if (value.shape, value.local_shape) != (parameter.shape, parameter.local_shape):
                issue(
                    "moment_shape_mismatch",
                    name,
                    field,
                    f"{value.shape}/{value.local_shape}, expected {parameter.shape}/{parameter.local_shape}",
                )
            if value.mesh != parameter.mesh:
                issue("moment_mesh_mismatch", name, field)
            if value.placements != parameter.placements:
                issue("moment_placements_mismatch", name, field)

        step = _metadata(state.get("step"))
        if step is None:
            issue("missing_or_non_tensor_state", name, "step")
            continue
        observe("step", name, step)
        requires_cuda = bool(group.get("fused") or group.get("capturable"))
        if step.device != step.local_device or (
            step.local_device != device and (requires_cuda or step.local_device.type != "cpu")
        ):
            issue("step_device_mismatch", name, "step", f"{step.device}/{step.local_device}")
        if step.mesh is not None or step.shape or step.local_shape:
            issue("step_not_scalar", name, "step")
        allowed_dtypes = (torch.float32,) if group.get("fused") else (torch.float32, torch.float64)
        if step.dtype != step.local_dtype or step.dtype not in allowed_dtypes:
            issue("step_dtype_mismatch", name, "step", f"{step.dtype}/{step.local_dtype}")

    return {
        "schema_version": 1,
        "ok": not issue_counts,
        "rank": rank,
        "device": str(device),
        "expected_param_dtype": str(expected_param_dtype) if expected_param_dtype is not None else None,
        "expected_moment_dtype": str(expected_moment_dtype) if expected_moment_dtype is not None else "parameter",
        "counts": dict(counts),
        "meshes": meshes,
        "layouts": layouts,
        "issue_counts": dict(issue_counts),
        "issues": issues,
    }
