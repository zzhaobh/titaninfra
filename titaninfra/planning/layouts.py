"""Compare one trainer's existing parameter shards with a traced ShapeReport."""

from __future__ import annotations

from collections.abc import Iterable
from math import prod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from titaninfra.planning.mesh import Mesh
    from titaninfra.planning.shapes import ParameterLayout, ShapeReport

type _Dims = tuple[int, ...]


def _expect(label: str, field: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"{label} {field}={actual!r} must match {expected!r}.")


def _inventory(parts: tuple[Any, ...], report: ShapeReport, rank: int) -> dict[str, Any]:
    # Match TorchTitan's canonical_fqn without importing the training stack.
    params = {}
    for part in parts:
        for raw, param in part.named_parameters(remove_duplicate=False):
            name = ".".join(p for p in raw.split(".") if p != "_checkpoint_wrapped_module")
            if name in params:
                raise ValueError(f"rank={rank} duplicate parameter {name}.")
            params[name] = param
    expected = {name for layout in report.layouts for name in layout.names}
    expected.update(alias for alias, _ in report.aliases)
    if expected != params.keys():
        missing = sorted(expected - params.keys())[:3]
        unexpected = sorted(params.keys() - expected)[:3]
        raise ValueError(f"rank={rank} parameter inventory differs from the plan: {missing=}, {unexpected=}.")
    for alias, owner in report.aliases:
        if params.pop(alias) is not params[owner]:
            raise ValueError(f"rank={rank} {alias} must share its parameter with {owner}.")
    owners: dict[int, str] = {}
    for name, param in params.items():
        previous = owners.setdefault(id(param), name)
        if previous != name:
            raise ValueError(f"rank={rank} unexpected tied parameters {previous} and {name}.")
    return params


def _fsdp_records(parts: tuple[Any, ...]) -> dict[int, Any]:
    records = {}
    seen = set()
    for part in parts:
        for module in part.modules():
            getter = getattr(module, "_get_fsdp_state", None)
            if not callable(getter):
                continue
            for group in getattr(getter(), "_fsdp_param_groups", ()):
                if id(group) in seen:
                    continue
                seen.add(id(group))
                for record in getattr(group, "fsdp_params", ()):
                    records[id(record.sharded_param)] = record
    return records


def _offset(
    label: str, param: Any, local: _Dims, mesh: Mesh, replica: int, expected: _Dims, pending: set[str]
) -> _Dims | None:
    device_mesh = getattr(param, "device_mesh", None)
    placements = getattr(param, "placements", None)
    if device_mesh is None or placements is None:
        if mesh.world_size == 1 and local == tuple(param.shape):
            return (0,) * len(local)
        pending.add("DTensor placements are unavailable for some parameters.")
        return None

    try:
        # The pinned chunk helper works on integers. The similarly named
        # compute_local_shape_and_global_offset builds tensor indices.
        from torch.distributed.tensor._utils import _compute_local_shape_and_chunks
        from torch.distributed.tensor.placement_types import Replicate, Shard, _StridedShard
    except ImportError:
        pending.add("This Torch build lacks the metadata-only DTensor chunk helper.")
        return None

    if any(type(p) not in (Replicate, Shard, _StridedShard) for p in placements):
        pending.add("Unsupported DTensor placement. Only replicated and sharded parameters are traced.")
        return None
    dims = tuple(device_mesh.shape)
    coord = device_mesh.get_coordinate()
    if coord is None or len(coord) != len(dims) or len(placements) != len(dims):
        raise ValueError(f"{label} invalid DTensor coordinate={coord!r} for mesh={dims}.")
    for size, index in zip(dims, coord, strict=True):
        if type(index) is not int or not 0 <= index < size:
            raise ValueError(f"{label} invalid DTensor coordinate={coord!r} for mesh={dims}.")
    _expect(label, "mesh size", prod(dims), mesh.world_size)
    # Matching slice offsets cannot distinguish HSDP replicas of the same shard.
    replicas, coordinate = 1, 0
    for size, index, placement in zip(dims, coord, placements, strict=True):
        if isinstance(placement, Replicate):
            replicas *= size
            coordinate = coordinate * size + index
    _expect(label, "replicas", replicas, mesh.dp_replicate)
    _expect(label, "replica coordinate", coordinate, replica)
    try:
        shape, offsets, starts, sizes = _compute_local_shape_and_chunks(tuple(param.shape), dims, coord, placements)
    except NotImplementedError:
        pending.add("The installed DTensor does not support chunk tracing for some parameters.")
        return None
    _expect(label, "DTensor local shape", tuple(shape), local)
    _expect(label, "DTensor chunk elements", sum(prod(size) for size in sizes), prod(local))
    # A strided EP placement may have multiple runs. Each nonempty run must
    # map back to the same rectangle origin, not just the first one.
    origin = None
    for offset, start, size in zip(offsets, starts, sizes, strict=True):
        if prod(size) or len(sizes) == 1:
            origin = tuple(a - b for a, b in zip(offset, start, strict=True))
            _expect(label, "global offset", origin, expected)
    if origin is None:
        pending.add("An empty multi-chunk DTensor has no unique global origin.")
    return origin


def _padding(
    label: str, record: Any, local: Any, layout: ParameterLayout, pending: set[str]
) -> tuple[_Dims | None, int | None]:
    # The largest logical slice is rank zero even with EP before EDP.
    shape = tuple(local.shape)
    if record is None:
        pending.add("FSDP parameter records are unavailable for some parameters.")
        return None, None
    padded = getattr(record, "padded_sharded_param_size", None)
    sharded = getattr(record, "sharded_size", None)
    if padded is None or sharded is None:
        pending.add("FSDP sharded or padded sizes are unavailable.")
        return None, None
    _expect(label, "FSDP local shape", tuple(sharded), shape)
    padded = tuple(padded)
    _expect(label, "FSDP padded shape", padded, layout.local_shape(0))

    # Torch FSDP2 pre-pads dim 0 only. For other dims any extra rows
    # are added at all-gather time and are absent from resident storage.
    dim = getattr(getattr(record, "fsdp_placement", None), "dim", None)
    storage = getattr(record, "_sharded_param_data", None)
    if dim is None or hasattr(local, "fsdp_pre_all_gather"):
        pending.add("Padding needs a known FSDP axis and a standard all-gather input.")
        return None, None
    _expect(label, "FSDP shard axis", dim, len(shape) - 2 if layout.matrix_rows else 0)
    temporary = getattr(record, "needs_nonzero_dim_padding", None)
    if temporary is not None:
        _expect(label, "FSDP gather-time padding", temporary, dim != 0 and shape != padded)
    elif dim and shape != padded:
        pending.add("FSDP gather-time padding cannot be confirmed.")
        padded = None
    if storage is None or storage.is_meta or local.is_meta:
        pending.add("Resident FSDP padding needs materialized shard storage.")
        return padded, None
    resident = prod(shape if dim else layout.local_shape(0))
    _expect(label, "resident FSDP storage shape", tuple(storage.shape), (resident,))
    return padded, resident


def verify_parameter_layouts(
    report: ShapeReport | None, mesh: Mesh, model_parts: Iterable[Any], *, rank: int
) -> dict[str, Any]:
    """Verify each physical FQN after initialization, before the first forward.

    Call on every trainer rank after verify_engine_mesh. Never gather parameters,
    construct a mesh or invoke a state-dict hook. Disagreements abort startup.
    Unavailable observations remain pending, including their aggregate counts.
    """
    shard = mesh.group("dp_shard", rank).index(rank)
    replica = mesh.group("dp_replicate", rank).index(rank)
    receipt: dict[str, Any] = {"rank": rank, "dp_shard_rank": shard, "status": "pending"}
    if not report or not report.layouts:
        reasons = report.pending if report else ()
        return dict(receipt, pending=list(reasons) or ["No parameter layouts. Request analyze_shapes=True."])

    parts = tuple(model_parts)
    params = _inventory(parts, report, rank)
    records = _fsdp_records(parts)
    pending = set(report.pending)
    regions: list[dict[str, Any]] = []
    count = offsets = resident = gather = local_count = 0
    for layout in report.layouts:
        expected = [0] * len(layout.shape)
        expected[0] = layout.first_axis[shard][0]
        if layout.matrix_rows:
            expected[-2] = layout.matrix_rows[shard][0]
        # Compress identical observations within each planned layout. Compare
        # all names before grouping, including frozen weights.
        groups: dict[tuple[Any, ...], int] = {}
        for name in layout.names:
            label = f"rank={rank} {name}"
            param = params[name]
            local = getattr(param, "_local_tensor", param)
            shape = tuple(local.shape)
            _expect(label, "local shape", shape, layout.local_shape(shard))
            if local is not param or mesh.dp_shard == 1:
                _expect(label, "global shape", tuple(param.shape), layout.shape)
            else:
                pending.add("Global shapes of plain sharded parameters are unavailable.")
            origin = _offset(label, param, shape, mesh, replica, tuple(expected), pending)
            record = records.get(id(param))
            if record is None and mesh.world_size == 1 and local is param and not local.is_meta:
                padded, storage = shape, prod(shape)
            else:
                padded, storage = _padding(label, record, local, layout, pending)
            key = (shape, origin, padded, storage)
            if key not in groups:
                groups[key] = len(regions)
                regions.append(
                    dict(
                        name=name,
                        count=0,
                        local_shape=shape,
                        offset=origin,
                        padded_shape=padded,
                        resident_numel=storage,
                    )
                )
            regions[groups[key]]["count"] += 1
            count += 1
            offsets += origin is not None
            local_count += prod(shape)
            if padded is not None:
                gather += prod(padded) - prod(shape)
            if storage is not None:
                resident += storage - prod(shape)
    _expect(f"rank={rank}", "local parameters", local_count, report.local_parameters[shard])
    return dict(
        receipt,
        status="pending" if pending else "pass",
        pending=sorted(pending),
        parameters=count,
        aliases=len(report.aliases),
        local_parameters=local_count,
        verified_offsets=offsets,
        resident_padding_numel=resident if all(r["resident_numel"] is not None for r in regions) else None,
        gather_padding_numel=gather if all(r["padded_shape"] is not None for r in regions) else None,
        regions=regions,
    )
