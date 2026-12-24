"""Check the engine's existing local views before the first update."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from titaninfra.planning.mesh import Mesh


GROUP_AXES = ("dp", "dp_replicate", "dp_shard", "cp", "tp", "pp", "ep", "edp_shard", "loss")


def verify_engine_mesh(mesh: Mesh, context: Any, *, rank: int) -> dict[str, list[int]]:
    """Verify ordered global ranks and this worker's coordinate on each axis.

    Call on every trainer after TorchTitan 0.5 has built its meshes. Its public
    accessors can create process groups on a cache miss. Read the materialized
    one-dimensional views directly, including the flattened loss group and
    singletons. All observations are local to this worker.
    """
    if type(rank) is not int or not 0 <= rank < mesh.world_size:
        raise ValueError(f"Trainer rank={rank!r} must be a global rank in [0, {mesh.world_size}).")
    world = getattr(context, "world_size", None)
    if type(world) is not int or world != mesh.world_size:
        raise ValueError(f"Trainer engine world_size={world!r} must match the planned world_size={mesh.world_size}.")
    views = getattr(context, "_single_axis_meshes", None)
    if not isinstance(views, Mapping) or not views:
        raise ValueError("Trainer meshes are unavailable. Verify after engine initialization and before training.")

    observed = {}
    for axis in GROUP_AXES:
        expected = mesh.group(axis, rank)
        view = views.get(axis)
        if view is None:
            raise ValueError(f"Missing trainer mesh {axis} on rank={rank}. Check engine mesh initialization.")
        try:
            members = view.mesh.tolist()
            coordinate = view.get_coordinate()
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(
                f"Cannot read trainer mesh {axis} on rank={rank}. Check engine mesh initialization."
            ) from exc
        if not isinstance(members, list) or any(type(member) is not int for member in members):
            raise ValueError(f"Trainer engine mesh {axis} on rank={rank} must contain a flat list of integer ranks.")
        if tuple(members) != expected:
            raise ValueError(
                f"Trainer engine mesh {axis}={len(members)} ranks={members} on rank={rank} must match "
                f"the planned {axis}={len(expected)} ranks={list(expected)} in order. Check the trainer rank mapping."
            )
        index = expected.index(rank)
        if (
            not isinstance(coordinate, (tuple, list))
            or len(coordinate) != 1
            or type(coordinate[0]) is not int
            or coordinate[0] != index
        ):
            raise ValueError(
                f"Trainer engine mesh {axis} coordinate={coordinate!r} on rank={rank} must match ({index},). "
                "Check the global trainer rank."
            )
        observed[axis] = members
    return observed
