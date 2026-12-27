"""Bind ordered TitanRL host meshes to disjoint trainer and generator GPU ranges.

The fixed TorchTitan 0.5.0 launcher API models hosts with Layout and
HostMeshes. spawn_proc_mesh gives each host mesh one ordered
PerHostProvisioner and calls _spawn_proc_mesh in trainer-then-generator
order. This adapter preserves that lifecycle while supplying scheduler-resolved
device IDs instead of assuming IDs start at zero.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

from titaninfra.config import PlacementResolution


def _provisioning_api() -> Any:
    """Load pinned TitanRL provisioning lazily so planning stays CPU-light."""
    from torchtitan.rl.actors.monarch import provisioning

    return SimpleNamespace(
        PerHostProvisioner=provisioning.PerHostProvisioner,
        generator_role_names=provisioning.generator_role_names,
        _bootstrap_generator=provisioning._bootstrap_generator,
        _check_gpus_per_host=provisioning._check_gpus_per_host,
        _preimport_torch=provisioning._preimport_torch,
        _spawn_proc_mesh=provisioning._spawn_proc_mesh,
    )


@dataclass(frozen=True, slots=True)
class HostMeshBinding:
    """Validated host mesh aliases and ordered visible device IDs per host mesh."""

    host_meshes: Any
    device_ids_by_mesh: Mapping[str, tuple[str, ...]]
    role_mesh: Mapping[str, str]
    mesh_nodes: Mapping[str, int]
    gpus_per_node: int
    _placement_world_sizes: tuple[int, ...] | None = field(default=None, kw_only=True, repr=False)

    @classmethod
    def from_placement(
        cls,
        layout: Any,
        acquired_meshes: Mapping[str, Any],
        placement: PlacementResolution,
        *,
        node_order_by_mesh: Mapping[str, Sequence[int]],
        device_id_by_ref: Mapping[tuple[int, int], str],
    ) -> HostMeshBinding:
        """Adapt resolved placement refs to the pinned per-host provisioner.

        ``node_order_by_mesh`` is the scheduler's explicit logical-node order
        for each acquired HostMesh. TorchTitan 0.5.0 exposes no physical host
        identity on HostMesh, so this adapter can preserve and validate the
        supplied mapping but cannot independently prove it matches reality.
        """
        if not isinstance(placement, PlacementResolution):
            raise TypeError("placement must be a PlacementResolution")
        api = _provisioning_api()
        role_mesh = dict(layout.role_mesh)
        mesh_nodes = dict(layout.mesh_nodes)
        if node_order_by_mesh.keys() != mesh_nodes.keys():
            raise ValueError("node_order_by_mesh must cover exactly the TitanRL layout meshes")
        nodes_by_mesh = {name: tuple(nodes) for name, nodes in node_order_by_mesh.items()}
        for name, expected_count in mesh_nodes.items():
            nodes = nodes_by_mesh[name]
            if len(nodes) != expected_count or any(type(node) is not int or node < 0 for node in nodes):
                raise ValueError(f"mesh {name!r} needs {expected_count} ordered logical node indices")
            if len(set(nodes)) != len(nodes):
                raise ValueError(f"mesh {name!r} repeats a logical node index")
        flattened_nodes = tuple(node for nodes in nodes_by_mesh.values() for node in nodes)
        if len(set(flattened_nodes)) != len(flattened_nodes):
            raise ValueError("distinct TitanRL meshes cannot claim the same logical node index")
        if placement.resolved.shared:
            raise ValueError(
                "resolved shared GPUs cannot be represented by TitanRL PerHostProvisioner, "
                "which allocates disjoint role device ranges"
            )

        generator_roles = api.generator_role_names(len(role_mesh) - 1)
        roles = [("trainer", placement.resolved.trainer)]
        if set(role_mesh) != {"trainer", *generator_roles}:
            raise ValueError("TitanRL layout roles do not match placement trainer/generator views")

        generator_meshes = [role_mesh[role] for role in generator_roles]
        if len(set(generator_meshes)) != len(generator_meshes):
            raise ValueError(
                "placement has one aggregate generator view and cannot assign separate GPU subsets "
                "to multiple generator roles sharing a host mesh"
            )
        generator_refs = placement.resolved.generator
        generator_nodes = tuple(dict.fromkeys(node for node, _slot in generator_refs))
        expected_generator_nodes = tuple(
            node for role in generator_roles for node in nodes_by_mesh[role_mesh[role]]
        )
        if generator_nodes != expected_generator_nodes:
            raise ValueError(
                f"placement generator node order {generator_nodes} does not match layout order "
                f"{expected_generator_nodes}"
            )
        for role in generator_roles:
            role_nodes = set(nodes_by_mesh[role_mesh[role]])
            roles.append((role, tuple(ref for ref in generator_refs if ref[0] in role_nodes)))

        role_slots: dict[str, tuple[int, ...]] = {}
        for role, refs in roles:
            mesh_name = role_mesh[role]
            host_order = nodes_by_mesh[mesh_name]
            ref_nodes = tuple(dict.fromkeys(node for node, _slot in refs))
            if ref_nodes != host_order:
                raise ValueError(
                    f"placement node order for role {role!r} is {ref_nodes}, "
                    f"but acquired mesh {mesh_name!r} order is {host_order}"
                )
            slots_by_node = [tuple(slot for node, slot in refs if node == host) for host in host_order]
            if not slots_by_node or not slots_by_node[0] or any(
                slots != slots_by_node[0] for slots in slots_by_node[1:]
            ):
                raise ValueError(
                    f"role {role!r} must select the same ordered GPU slots on every host in mesh {mesh_name!r}"
                )
            role_slots[role] = slots_by_node[0]

        device_ids_by_mesh: dict[str, tuple[str, ...]] = {}
        for mesh_name, host_order in nodes_by_mesh.items():
            mesh_roles = [role for role, name in role_mesh.items() if name == mesh_name]
            selected_slots = tuple(slot for role in mesh_roles for slot in role_slots[role])
            if len(set(selected_slots)) != len(selected_slots):
                raise ValueError(f"placement roles sharing mesh {mesh_name!r} overlap GPU slots")
            slot_order = selected_slots + tuple(
                slot for slot in range(layout.gpus_per_node) if slot not in set(selected_slots)
            )
            per_host_ids: list[tuple[str, ...]] = []
            for node in host_order:
                ids = []
                for slot in slot_order:
                    ref = (node, slot)
                    try:
                        device_id = device_id_by_ref[ref]
                    except KeyError as error:
                        message = f"scheduler did not provide a device ID for node {node} GPU slot {slot}"
                        raise ValueError(message) from error
                    if not isinstance(device_id, str) or not device_id.strip():
                        raise ValueError(f"invalid device ID for node {node} GPU slot {slot}")
                    ids.append(device_id)
                if len(set(ids)) != len(ids):
                    raise ValueError(f"node {node} has duplicate device IDs")
                per_host_ids.append(tuple(ids))
            if any(ids != per_host_ids[0] for ids in per_host_ids[1:]):
                raise ValueError(
                    f"mesh {mesh_name!r} maps ordered GPU slots to different device IDs across hosts; "
                    "the pinned PerHostProvisioner accepts one device-ID order per mesh"
                )
            device_ids_by_mesh[mesh_name] = per_host_ids[0]

        binding = cls.bind(layout, acquired_meshes, device_ids_by_mesh=device_ids_by_mesh)
        # The provisioner consumes one ordered prefix per role, trainer first.
        # Retain the boundaries so a smaller role cannot shift the next role's devices.
        return replace(binding, _placement_world_sizes=tuple(len(refs) for _, refs in roles))

    @classmethod
    def bind(
        cls,
        layout: Any,
        acquired_meshes: Mapping[str, Any],
        *,
        device_ids_by_mesh: Mapping[str, Sequence[str]],
    ) -> HostMeshBinding:
        """Validate scheduler acquisition without changing host or device order."""
        api = _provisioning_api()
        if type(layout.gpus_per_node) is not int or layout.gpus_per_node < 1:
            raise ValueError("layout.gpus_per_node must be a positive integer")
        role_mesh = dict(layout.role_mesh)
        mesh_nodes = dict(layout.mesh_nodes)
        if "trainer" not in role_mesh or set(mesh_nodes) != set(role_mesh.values()):
            raise ValueError("TitanRL layout must bind trainer and every role to a declared host mesh")
        generator_roles = api.generator_role_names(len(role_mesh) - 1)
        expected_roles = {"trainer", *generator_roles}
        if set(role_mesh) != expected_roles:
            raise ValueError(f"TitanRL layout roles must be {sorted(expected_roles)}")
        if any(type(count) is not int or count < 1 for count in mesh_nodes.values()):
            raise ValueError("each TitanRL host mesh must contain a positive number of nodes")
        if acquired_meshes.keys() != mesh_nodes.keys():
            raise ValueError(
                f"acquired host mesh names differ; missing={sorted(mesh_nodes.keys() - acquired_meshes.keys())}, "
                f"extra={sorted(acquired_meshes.keys() - mesh_nodes.keys())}"
            )
        for name, expected_nodes in mesh_nodes.items():
            mesh = acquired_meshes[name]
            if len(mesh) != expected_nodes:
                raise ValueError(
                    f"host mesh {name!r} has {len(mesh)} nodes, expected {expected_nodes} in scheduler order"
                )
        mesh_names_by_identity: dict[int, str] = {}
        for name, mesh in acquired_meshes.items():
            previous = mesh_names_by_identity.setdefault(id(mesh), name)
            if previous != name:
                raise ValueError(
                    f"distinct layout meshes {previous!r} and {name!r} resolve to the same HostMesh object"
                )
        if device_ids_by_mesh.keys() != mesh_nodes.keys():
            missing_ids = sorted(mesh_nodes.keys() - device_ids_by_mesh.keys())
            extra_ids = sorted(device_ids_by_mesh.keys() - mesh_nodes.keys())
            raise ValueError(
                f"explicit device IDs must cover every host mesh; missing={missing_ids}, extra={extra_ids}"
            )
        resolved_ids = {}
        for name, raw_ids in device_ids_by_mesh.items():
            ids = tuple(raw_ids)
            if len(ids) != layout.gpus_per_node:
                raise ValueError(
                    f"host mesh {name!r} needs exactly {layout.gpus_per_node} ordered device IDs, got {len(ids)}"
                )
            if any(not isinstance(value, str) or not value.strip() for value in ids):
                raise ValueError(f"host mesh {name!r} contains an invalid device ID")
            if len(set(ids)) != len(ids):
                raise ValueError(f"host mesh {name!r} has duplicate device IDs")
            resolved_ids[name] = ids
        host_meshes = layout.host_meshes(dict(acquired_meshes))
        if len(host_meshes.generators) != len(generator_roles):
            raise ValueError("TitanRL HostMeshes does not match the generator role count")
        return cls(
            host_meshes=host_meshes,
            device_ids_by_mesh=resolved_ids,
            role_mesh=role_mesh,
            mesh_nodes=mesh_nodes,
            gpus_per_node=layout.gpus_per_node,
        )

    async def spawn(
        self,
        trainer_world_size: int,
        per_generator_world_size: int,
        *,
        num_generators: int,
    ) -> tuple[Any, list[Any]]:
        """Spawn exact role meshes, stopping every earlier role if a later spawn fails."""
        api = _provisioning_api()

        if any(
            type(value) is not int or value < 1
            for value in (trainer_world_size, per_generator_world_size, num_generators)
        ):
            raise ValueError("trainer, generator and generator-count values must be positive integers")
        if num_generators != len(self.host_meshes.generators):
            raise ValueError("requested generator count differs from the bound host meshes")
        if self._placement_world_sizes is not None:
            requested = (trainer_world_size,) + (per_generator_world_size,) * num_generators
            if requested != self._placement_world_sizes:
                raise ValueError(
                    f"requested role world sizes {requested} differ from placement {self._placement_world_sizes} "
                    "(trainer followed by each generator)"
                )
        api._check_gpus_per_host(self.host_meshes, trainer_world_size, per_generator_world_size)

        ids_by_mesh_object: dict[int, tuple[str, ...]] = {}
        roles = [("trainer", self.host_meshes.trainer)]
        roles.extend(zip(api.generator_role_names(num_generators), self.host_meshes.generators, strict=True))
        for role, mesh in roles:
            ids = self.device_ids_by_mesh[self.role_mesh[role]]
            previous = ids_by_mesh_object.setdefault(id(mesh), ids)
            if previous != ids:
                raise ValueError("roles sharing a HostMesh must use the same ordered host device IDs")

        provisioners = {
            mesh_id: api.PerHostProvisioner(ids)
            for mesh_id, ids in ids_by_mesh_object.items()
        }
        spawned: list[Any] = []
        try:
            trainer_mesh = api._spawn_proc_mesh(
                self.host_meshes.trainer,
                trainer_world_size,
                provisioners[id(self.host_meshes.trainer)],
                bootstrap=api._preimport_torch,
            )
            spawned.append(trainer_mesh)
            generator_meshes = []
            for host_mesh in self.host_meshes.generators:
                mesh = api._spawn_proc_mesh(
                    host_mesh,
                    per_generator_world_size,
                    provisioners[id(host_mesh)],
                    bootstrap=api._bootstrap_generator,
                )
                spawned.append(mesh)
                generator_meshes.append(mesh)
        except BaseException as error:
            cleanup_errors = []
            for mesh in reversed(spawned):
                try:
                    await mesh.stop()
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
            for cleanup_error in cleanup_errors:
                error.add_note(f"process mesh cleanup also failed: {cleanup_error!r}")
            raise
        return trainer_mesh, generator_meshes
