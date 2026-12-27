"""CPU fake checks for fixed TitanRL multi-host provisioning semantics."""

import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from titaninfra.config.cluster import ClusterConfig
from titaninfra.config.placement import GPUSet, PlacementConfig, resolve_placement
from titaninfra.rl.runtime import host_mesh_binding


@dataclass
class _FakeHostMesh:
    name: str
    hosts: tuple[str, ...]
    calls: list = field(default_factory=list)
    spawned: list = field(default_factory=list)
    stop_order: list = field(default_factory=list)
    fail_on_call: int | None = None

    def __len__(self):
        return len(self.hosts)

    def spawn_procs(self, *, per_host, bootstrap, bootstrap_command):
        self.calls.append((per_host, bootstrap, bootstrap_command.env))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError(f"{self.name} spawn failed")
        proc_mesh = _FakeProcMesh(f"{self.name}-{len(self.calls)}", self.stop_order)
        self.spawned.append(proc_mesh)
        return proc_mesh


@dataclass
class _FakeProcMesh:
    name: str
    stop_order: list
    stopped: bool = False

    async def stop(self):
        self.stopped = True
        self.stop_order.append(self.name)


@dataclass(frozen=True)
class _FakeLayout:
    gpus_per_node: int
    mesh_nodes: dict[str, int]
    role_mesh: dict[str, str]

    def host_meshes(self, meshes):
        roles = _generator_role_names(len(self.role_mesh) - 1)
        return SimpleNamespace(
            trainer=meshes[self.role_mesh["trainer"]],
            generators=[meshes[self.role_mesh[role]] for role in roles],
            gpus_per_node=self.gpus_per_node,
        )


def _generator_role_names(count):
    return ["generator"] if count == 1 else [f"generator_{index}" for index in range(count)]


class _Provisioner:
    def __init__(self, device_ids):
        self.ids = tuple(device_ids)
        self.offset = 0

    def allocate(self, count):
        if count < 1 or self.offset + count > len(self.ids):
            raise RuntimeError("device allocation exceeds available ids")
        ids = self.ids[self.offset : self.offset + count]
        self.offset += count
        return {"CUDA_VISIBLE_DEVICES": ",".join(ids)}


def _spawn(host_mesh, world_size, provisioner, *, bootstrap):
    nodes = len(host_mesh)
    if world_size % nodes:
        raise ValueError("role world must divide host count")
    per_host = world_size // nodes
    env = provisioner.allocate(per_host)
    command = SimpleNamespace(env=env)
    return host_mesh.spawn_procs(per_host={"gpus": per_host}, bootstrap=bootstrap, bootstrap_command=command)


def _check(host_meshes, trainer_world_size, per_generator_world_size):
    by_mesh = {}
    roles = [("trainer", host_meshes.trainer, trainer_world_size)]
    roles += [
        (f"generator-{index}", mesh, per_generator_world_size)
        for index, mesh in enumerate(host_meshes.generators)
    ]
    for role, mesh, world_size in roles:
        if world_size % len(mesh):
            raise ValueError(f"{role} world size does not divide host count")
        by_mesh[id(mesh)] = by_mesh.get(id(mesh), 0) + world_size // len(mesh)
    if any(count > host_meshes.gpus_per_node for count in by_mesh.values()):
        raise ValueError("roles exceed GPUs per host")


def _api():
    return SimpleNamespace(
        PerHostProvisioner=_Provisioner,
        generator_role_names=_generator_role_names,
        _bootstrap_generator=object(),
        _preimport_torch=object(),
        _check_gpus_per_host=_check,
        _spawn_proc_mesh=_spawn,
    )


@pytest.fixture(autouse=True)
def fake_pinned_api(monkeypatch):
    monkeypatch.setattr(host_mesh_binding, "_provisioning_api", _api)


def _shared_layout():
    shared = _FakeHostMesh("node-a", ("host-a",))
    generator_only = _FakeHostMesh("node-b", ("host-b",))
    layout = _FakeLayout(
        gpus_per_node=8,
        mesh_nodes={"node-a": 1, "node-b": 1},
        role_mesh={"trainer": "node-a", "generator_0": "node-a", "generator_1": "node-b"},
    )
    binding = host_mesh_binding.HostMeshBinding.bind(
        layout,
        {"node-a": shared, "node-b": generator_only},
        device_ids_by_mesh={
            "node-a": ("GPU-5", "GPU-1", "GPU-7", "GPU-3", "GPU-6", "GPU-2", "GPU-4", "GPU-0"),
            "node-b": ("GPU-9", "GPU-8", "GPU-11", "GPU-10", "GPU-13", "GPU-12", "GPU-15", "GPU-14"),
        },
    )
    return binding, shared, generator_only


def test_shared_and_separate_meshes_keep_acquired_host_and_user_device_order():
    async def run():
        _binding, shared, generator_only = _shared_layout()
        layout = _FakeLayout(
            gpus_per_node=8,
            mesh_nodes={"node-a": 1, "node-b": 1},
            role_mesh={"trainer": "node-a", "generator_0": "node-a", "generator_1": "node-b"},
        )
        placement = resolve_placement(
            PlacementConfig(
                trainer_only=GPUSet(nodes=(0,), gpus=(5, 1, 7, 3)),
                generator_only=(
                    GPUSet(nodes=(0,), gpus=(6, 2)),
                    GPUSet(nodes=(1,), gpus=(6, 2)),
                ),
            ),
            ClusterConfig(nodes=2, gpus_per_node=8),
        )
        binding = host_mesh_binding.HostMeshBinding.from_placement(
            layout,
            {"node-a": shared, "node-b": generator_only},
            placement,
            node_order_by_mesh={"node-a": (0,), "node-b": (1,)},
            device_id_by_ref={(node, slot): str(slot) for node in range(2) for slot in range(8)},
        )
        trainer, generators = await binding.spawn(4, 2, num_generators=2)
        assert [mesh.name for mesh in binding.host_meshes.generators] == ["node-a", "node-b"]
        assert shared.calls[0][0] == {"gpus": 4}
        assert shared.calls[0][2]["CUDA_VISIBLE_DEVICES"] == "5,1,7,3"
        assert shared.calls[1][0] == {"gpus": 2}
        assert shared.calls[1][2]["CUDA_VISIBLE_DEVICES"] == "6,2"
        assert generator_only.calls[0][2]["CUDA_VISIBLE_DEVICES"] == "6,2"
        assert trainer.name == "node-a-1"
        assert [mesh.name for mesh in generators] == ["node-a-2", "node-b-1"]

    asyncio.run(run())


@pytest.mark.parametrize("trainer_size,generator_size", [(1, 1), (3, 1), (2, 2)])
def test_placement_role_sizes_cannot_drift_into_other_or_idle_slots(trainer_size, generator_size):
    mesh = _FakeHostMesh("all", ("host",))
    placement = resolve_placement(
        PlacementConfig(
            trainer_only=GPUSet(nodes=(0,), gpus=(3, 1)),
            generator_only=GPUSet(nodes=(0,), gpus=(2,)),
        ),
        ClusterConfig(nodes=1, gpus_per_node=4),
    )
    binding = host_mesh_binding.HostMeshBinding.from_placement(
        _FakeLayout(4, {"all": 1}, {"trainer": "all", "generator": "all"}),
        {"all": mesh},
        placement,
        node_order_by_mesh={"all": (0,)},
        device_id_by_ref={(0, i): str(i) for i in range(4)},
    )
    # All three requests fit the host. Fewer trainer ranks would move generation to slot 1.
    with pytest.raises(ValueError, match="role world sizes"):
        asyncio.run(binding.spawn(trainer_size, generator_size, num_generators=1))
    assert mesh.calls == []


def test_placement_checks_each_generator_world_size_before_spawning_any_role():
    meshes = {name: _FakeHostMesh(name, (name,)) for name in ("a", "b")}
    placement = resolve_placement(
        PlacementConfig(
            trainer_only=GPUSet(nodes=(0,), gpus=(0,)),
            generator_only=(GPUSet(nodes=(0,), gpus=(1,)), GPUSet(nodes=(1,), gpus=(1, 2))),
        ),
        ClusterConfig(nodes=2, gpus_per_node=4),
    )
    binding = host_mesh_binding.HostMeshBinding.from_placement(
        _FakeLayout(4, {"a": 1, "b": 1}, {"trainer": "a", "generator_0": "a", "generator_1": "b"}),
        meshes,
        placement,
        node_order_by_mesh={"a": (0,), "b": (1,)},
        device_id_by_ref={(node, slot): str(slot) for node in range(2) for slot in range(4)},
    )
    with pytest.raises(ValueError, match="role world sizes"):
        asyncio.run(binding.spawn(1, 1, num_generators=2))
    assert all(not mesh.calls for mesh in meshes.values())


@pytest.mark.parametrize("invalid", [0, -1, True, 2.0])
def test_direct_binding_keeps_strict_counts_and_flexible_role_sizes(invalid):
    binding, shared, separate = _shared_layout()
    for trainer, generator, count in ((invalid, 2, 2), (4, invalid, 2), (4, 2, invalid)):
        with pytest.raises(ValueError, match="positive integers"):
            asyncio.run(binding.spawn(trainer, generator, num_generators=count))
    assert not shared.calls and not separate.calls
    asyncio.run(binding.spawn(1, 1, num_generators=2))
    assert [call[2]["CUDA_VISIBLE_DEVICES"] for call in shared.calls] == ["GPU-5", "GPU-1"]


def test_shared_mesh_fails_capacity_check_before_any_spawn():
    async def run():
        mesh = _FakeHostMesh("full", ("host-a",))
        layout = _FakeLayout(
            4, {"all": 1},
            {"trainer": "all", "generator_0": "all", "generator_1": "all"},
        )
        binding = host_mesh_binding.HostMeshBinding.bind(
            layout, {"all": mesh}, device_ids_by_mesh={"all": ("0", "1", "2", "3")},
        )
        with pytest.raises(ValueError, match="exceed GPUs"):
            await binding.spawn(2, 2, num_generators=2)
        assert mesh.calls == []

    asyncio.run(run())


def test_later_role_failure_stops_previously_spawned_meshes_in_reverse_order():
    async def run():
        binding, shared, generator_only = _shared_layout()
        generator_only.stop_order = shared.stop_order
        generator_only.fail_on_call = 1
        with pytest.raises(RuntimeError, match="node-b spawn failed"):
            await binding.spawn(4, 2, num_generators=2)
        assert shared.calls[0][2]["CUDA_VISIBLE_DEVICES"] == "GPU-5,GPU-1,GPU-7,GPU-3"
        assert shared.calls[1][2]["CUDA_VISIBLE_DEVICES"] == "GPU-6,GPU-2"
        assert shared.calls[1][1].__class__ is object
        assert [mesh.stopped for mesh in shared.spawned] == [True, True]
        assert shared.stop_order == ["node-a-2", "node-a-1"]

    asyncio.run(run())


def test_node_order_and_explicit_ids_are_validated_before_binding():
    mesh_a = _FakeHostMesh("node-a", ("a", "b"))
    layout = _FakeLayout(4, {"trainer": 2}, {"trainer": "trainer"})
    with pytest.raises(ValueError, match="scheduler order"):
        host_mesh_binding.HostMeshBinding.bind(
            layout, {"trainer": _FakeHostMesh("short", ("a",))},
            device_ids_by_mesh={"trainer": ("0", "1", "2", "3")},
        )
    with pytest.raises(ValueError, match="duplicate device IDs"):
        host_mesh_binding.HostMeshBinding.bind(
            _FakeLayout(4, {"trainer": 2}, {"trainer": "trainer"}),
            {"trainer": mesh_a}, device_ids_by_mesh={"trainer": ("0", "1", "1", "3")},
        )
    with pytest.raises(ValueError, match="same HostMesh object"):
        shared = _FakeHostMesh("shared", ("a",))
        host_mesh_binding.HostMeshBinding.bind(
            _FakeLayout(
                4, {"a": 1, "b": 1}, {"trainer": "a", "generator": "b"},
            ),
            {"a": shared, "b": shared},
            device_ids_by_mesh={"a": ("0", "1", "2", "3"), "b": ("4", "5", "6", "7")},
        )

    placement = resolve_placement(
        PlacementConfig(
            trainer_only=GPUSet(nodes=(0,), gpus=(0,)),
            generator_only=GPUSet(nodes=(0,), gpus=(1,)),
            shared=GPUSet(nodes=(0,), gpus=(2,)),
        ),
        ClusterConfig(nodes=1, gpus_per_node=4),
    )
    one_host_layout = _FakeLayout(4, {"all": 1}, {"trainer": "all", "generator": "all"})
    with pytest.raises(ValueError, match="allocates disjoint role device ranges"):
        host_mesh_binding.HostMeshBinding.from_placement(
            one_host_layout,
            {"all": _FakeHostMesh("all", ("host",))},
            placement,
            node_order_by_mesh={"all": (0,)},
            device_id_by_ref={(0, slot): str(slot) for slot in range(4)},
        )
