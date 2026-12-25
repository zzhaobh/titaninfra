"""CPU doubles for the Monarch placement boundary. No simulator or GPU is needed."""

from __future__ import annotations

import asyncio
import os
import pickle
import sys
from types import SimpleNamespace
from uuid import UUID

import pytest

from tests.rl.test_runtime import (
    _actor_environment,
    _capture_service_construction,
    _FakeValueMesh,
    _make_config,
    _make_runtime,
    _make_seams,
)
from tests.rl.test_runtime_gpu import _capture_spawns
from titaninfra.config import DisjointGPUConfig, VectorEnvironmentConfig
from titaninfra.rl.environments.actor import VectorActorMessageEnv
from titaninfra.rl.runtime import monarch

# test_runtime_gpu._capture_spawns presents 6,1,0,3,5,7,2,4 to the controller.
_LOGICAL = ("3", "0", "6", "7", "5")
_ENV_IDS = ("4", "7")


def _uuid(index):
    return str(UUID(int=1 + index))


def _config():
    return _make_config(
        resources=DisjointGPUConfig(
            trainer_gpus=2,
            generator_gpus=1,
            environment_gpus=2,
            device_ids=_LOGICAL,
        ),
        environment=VectorEnvironmentConfig(
            dataset="simulation.scenes:training",
            factory="simulation.engine:build",
            num_envs_per_worker=3,
            batch_wait_seconds=0.015,
            max_context_tokens=1536,
        ),
    )


def _workers():
    return [
        dict(rank=i, device_id=device_id, gpu_uuid=_uuid(ordinal), capacity=3, device="cuda:0", pid=2100 + i)
        for i, (device_id, ordinal) in enumerate(zip(_ENV_IDS, (7, 5), strict=True))
    ]


def _placement(monkeypatch, replies):
    config = _config()
    seams = _make_seams(config, device_ids=None)
    gpu_calls = _capture_spawns(monkeypatch, seams)
    monkeypatch.setattr(monarch, "_cuda_device_uuid", _uuid)
    actor = sys.modules["monarch.actor"]
    spawn_gpu = actor.this_host().spawn_procs
    extra = []

    def spawn(*, per_host, bootstrap_command, bootstrap=None):
        mask = bootstrap_command["CUDA_VISIBLE_DEVICES"]
        if "cpus" in per_host:
            extra.append((per_host, bootstrap_command))
            return seams.rollout_mesh
        if mask == "4,7":
            extra.append((per_host, bootstrap_command))
            return seams.environment_mesh
        return spawn_gpu(per_host=per_host, bootstrap_command=bootstrap_command, bootstrap=bootstrap)

    async def report():
        seams.events.append("environment.device_binding")
        if isinstance(replies, Exception):
            raise replies
        return _FakeValueMesh(replies)

    seams.environment_actor.device_binding = SimpleNamespace(call=report)
    monkeypatch.setattr(actor, "this_host", lambda: SimpleNamespace(spawn_procs=spawn))
    seams.kwargs.pop("spawn_rollout_mesh")
    return config, seams, gpu_calls, extra


def test_three_gpu_roles_keep_distinct_masks_and_read_back_all_simulators_before_rollout(monkeypatch):
    config, seams, gpu_calls, extra = _placement(monkeypatch, _workers())
    runtime = _make_runtime(config, seams)
    try:
        assert extra == [
            ({"cpus": config.resources.rollout_workers}, {"CUDA_VISIBLE_DEVICES": ""}),
            ({"gpus": 2}, {"CUDA_VISIBLE_DEVICES": "4,7"}),
        ]
        assert gpu_calls == [(2, {"CUDA_VISIBLE_DEVICES": "3,6"}), (1, {"CUDA_VISIBLE_DEVICES": "2"})]
        assert seams.elastic_calls == [seams.trainer_mesh, seams.generator_mesh]
        assert not seams.env_cpu_calls
        topology = runtime.gpu_topology
        assert topology["allocated_gpu_count"] == 5
        assert topology["trainer_gpus"] == topology["dp"] == 2
        assert topology["trainer_device_ids"] == ["3", "6"]
        assert topology["generator_device_ids"] == ["2"]
        assert topology["environment_gpus"] == 2
        assert topology["environment_device_ids"] == list(_ENV_IDS)
        assert topology["environment_workers"] == _workers()
        (factory,) = seams.environment_mesh.spawns[0][2]
        assert factory == pickle.loads(pickle.dumps(factory))
        assert factory.device_binding is None
        assert factory.device_ids == _ENV_IDS
        assert factory.device_uuids == (_uuid(7), _uuid(5))
        kwargs = seams.rollout_mesh.spawns[0][3]
        assert kwargs["environment"] is seams.environment_actor
        assert kwargs["environment_workers"] == 2  # worker count, independent of six slots
        assert seams.events.index("environment.device_binding") < seams.events.index("spawn:rollout_worker")
    finally:
        runtime.close()
        runtime.close()
    assert seams.environment_mesh.stop_calls == 1
    assert seams.events.index("rollout_worker.close") < seams.events.index("environment.close")


@pytest.mark.parametrize("failure", ["missing", "unexpected", "uuid", "pid", "capacity", "mask", "rank", "loss"])
def test_bad_vector_receipts_abort_before_rollout_and_release_every_mesh(monkeypatch, failure):
    rows = _workers()
    if failure == "missing":
        rows.pop()
    elif failure == "unexpected":
        rows.append(rows[1])
    elif failure == "loss":
        rows = RuntimeError("lost environment worker")
    else:
        bad = {
            "uuid": ("gpu_uuid", _uuid(0)),
            "pid": ("pid", rows[0]["pid"]),
            "capacity": ("capacity", 1),
            "mask": ("device_id", "2"),
            "rank": ("rank", False),
        }
        key, value = bad[failure]
        rows[1][key] = value
    config, seams, _, _ = _placement(monkeypatch, rows)
    with pytest.raises(RuntimeError, match="environment"):
        _make_runtime(config, seams)
    assert "spawn:rollout_worker" not in seams.events
    assert "trainer.initialize" not in seams.events
    assert "environment.close" in seams.events
    for mesh in (seams.environment_mesh, seams.rollout_mesh, seams.trainer_mesh, seams.generator_mesh):
        assert mesh.stop_calls == 1


def test_trainer_spawn_failure_still_releases_vector_mesh(monkeypatch):
    config, seams, _, _ = _placement(monkeypatch, _workers())

    def fail(*args, **kwargs):
        raise RuntimeError("trainer allocation failed")

    monkeypatch.setattr(monarch, "_spawn_trainer_mesh", fail)
    with pytest.raises(RuntimeError, match="trainer allocation failed"):
        _make_runtime(config, seams)
    assert not seams.environment_mesh.spawns
    assert seams.environment_mesh.stop_calls == seams.rollout_mesh.stop_calls == 1
    assert seams.trainer_mesh.stop_calls == seams.generator_mesh.stop_calls == 0


def test_physical_alias_before_any_spawn(monkeypatch):
    config, seams, gpu_calls, extra = _placement(monkeypatch, _workers())
    monkeypatch.setattr(monarch, "_cuda_device_uuid", lambda idx: _uuid(0 if idx == 5 else idx))
    with pytest.raises(RuntimeError, match="duplicate physical GPU"):
        _make_runtime(config, seams)
    assert not gpu_calls and not extra and not seams.events


def test_uuid_mask_is_checked_against_controller_ordinals(monkeypatch):
    ids = [f"GPU-{_uuid(i).upper()}" for i in range(2)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(ids))
    monkeypatch.setattr(monarch, "_cuda_device_uuid", _uuid)
    assert monarch._allocation_uuids(ids[::-1]) == {ids[1]: _uuid(1), ids[0]: _uuid(0)}
    monkeypatch.setattr(monarch, "_cuda_device_uuid", lambda index: _uuid(1 - index))
    with pytest.raises(RuntimeError, match="disagrees"):
        monarch._allocation_uuids(ids)


@pytest.mark.parametrize("problem", [None, "uuid", "mask", "rank", "initialized", "count", "device", "missing_uuid"])
def test_bind_single_gpu_before_importing_factory(monkeypatch, problem):
    import torch

    from titaninfra.rl.services.vector import VectorEnvironmentService

    config = _config().model_copy(update={"resources": {"max_concurrent_rollout_groups": 2}})
    factory = monarch._VectorEnvironmentActorFactory(config, _ENV_IDS, (_uuid(7), _uuid(5)))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,4" if problem == "mask" else "4,7")
    actor = SimpleNamespace(current_rank=lambda: SimpleNamespace(rank=2 if problem == "rank" else 1))
    monkeypatch.setitem(sys.modules, "monarch.actor", actor)
    calls = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: problem == "initialized")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2 if problem == "count" else 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: int(problem == "device"))
    monkeypatch.setattr(
        torch.cuda, "set_device", lambda idx: calls.append(("bind", idx, os.getenv("CUDA_VISIBLE_DEVICES")))
    )

    def properties(idx):
        calls.append(("uuid", idx))
        uid = None if problem == "missing_uuid" else "GPU-" + _uuid(7 if problem == "uuid" else 5)
        return SimpleNamespace(uuid=uid)

    def resolve(path, *, what):
        calls.append(("resolve", what, path))
        return "engine_factory"

    def construct(fn, *, device, capacity, batch_wait_seconds, max_waiting):
        calls.append(("construct", fn, device, capacity, batch_wait_seconds, max_waiting))
        return "service"

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(monarch, "_resolve_trusted_path", resolve)
    monkeypatch.setattr(VectorEnvironmentService, "from_factory", staticmethod(construct))
    if problem:
        with pytest.raises((ValueError, RuntimeError), match="environment|UUID"):
            factory.build()
        assert factory.device_binding is None
        assert not any(event[0] in ("resolve", "construct") for event in calls)
    else:
        assert factory.build() == "service"
        assert factory.device_binding == dict(_workers()[1], pid=os.getpid())
        assert calls == [
            ("bind", 0, "7"),
            ("uuid", 0),
            ("resolve", "environment.factory", "simulation.engine:build"),
            ("construct", "engine_factory", "cuda:0", 3, 0.015, 16),
        ]


def test_vector_rollout_builds_sibling_adapters_without_importing_simulator_or_rubric(monkeypatch):
    config = _config()
    captured, resolved = _capture_service_construction(monkeypatch, track_resolver=True)
    client = object()
    factory = monarch.RolloutServiceFactory(config, "/model")
    with pytest.raises(ValueError, match="environment actor handle"):
        factory.build(generator=object())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,7")
    with pytest.raises(RuntimeError, match="empty CUDA_VISIBLE_DEVICES"):
        factory.build(generator=object(), environment=client)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    factory.build(generator=object(), environment=client)
    left, right = captured["environment_factory"](), captured["environment_factory"]()
    assert isinstance(left, VectorActorMessageEnv) and left is not right
    assert left._client is right._client is client
    assert left._close_timeout == config.resources.shutdown_timeout_seconds
    assert captured["args"][2:] == (None, None)
    assert captured["group_reward_fn"] is None
    assert captured["request_topology"] == (2, 1)
    assert not resolved


def test_cpu_actor_does_not_discover_vector_devices_or_change_topology(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(monarch, "_allocation_uuids", lambda *_: pytest.fail("CPU environment queried GPUs"))
    config = _make_config(environment=_actor_environment(workers=2))
    seams = _make_seams(config)
    runtime = _make_runtime(config, seams)
    try:
        assert seams.env_cpu_calls == [2]
        assert not any(key.startswith("environment_") for key in runtime.gpu_topology)
        assert "environment.device_binding" not in seams.events
        assert seams.rollout_mesh.spawns[0][3]["environment_workers"] == 2
    finally:
        runtime.close()


def test_continuation_rebuilds_vector_sessions_and_turn_seeds_with_four_siblings_one_slot(monkeypatch):
    """Exercise the worker factory, real slot queue and rollout allocator on a CPU simulator."""
    import torch

    from tests.rl.test_vector_actor import _Renderer
    from tests.rl.test_vector_service import SAMPLE, Simulator
    from titaninfra.rl.backends.vllm.client import _derive_request_seed
    from titaninfra.rl.types import Completion, RolloutStatus

    config = _config().model_copy(
        update={
            "algorithm": {"group_size": 4, "num_prompts_per_step": 1},
            "environment": {"num_envs_per_worker": 1, "batch_wait_seconds": 0.0},
            "resources": {"device_ids": None, "environment_gpus": 1, "max_concurrent_rollouts": 4},
        }
    )
    actor = SimpleNamespace(current_rank=lambda: SimpleNamespace(rank=0))
    monkeypatch.setitem(sys.modules, "monarch.actor", actor)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(monarch, "_cuda_device_uuid", lambda idx: _uuid(3))

    class Renderer(_Renderer):
        def parse_completion(self, token_ids, finish_reason):
            return SimpleNamespace(content="[0]")  # End the CPU simulator after a single step.

    class Generator:
        version = 0

        async def generate(self, request_id, token_ids):
            return Completion((71,), (-0.3,), "stop", self.version, {"role": "assistant", "content": "[0]"}, request_id)

    monkeypatch.setattr(monarch, "_build_renderer", lambda *args, **kwargs: Renderer())

    async def exercise(attempt):
        simulator = Simulator()

        def resolve(path, *, what):
            assert what == "environment.factory"
            return lambda device, capacity: simulator

        monkeypatch.setattr(monarch, "_resolve_trusted_path", resolve)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
        factory = monarch._VectorEnvironmentActorFactory(config, ("3",), (_uuid(3),))
        service = factory.build()
        try:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
            generator = Generator()
            rollout = monarch.RolloutServiceFactory(
                config, "/model", run_identity=SimpleNamespace(run_id="vector", attempt=attempt)
            ).build(generator=generator, environment=service)
            if attempt == 1:
                first = await rollout.run_group(SAMPLE, "g1-0", 4, policy_version=0)
                assert all(r.status is RolloutStatus.COMPLETED for r in first.rollouts)
            generator.version = 1
            second = await rollout.run_group(SAMPLE, "g2-0", 4, policy_version=1)
            assert len(simulator.resets) == (8 if attempt == 1 else 4)
            assert all(batch.slot_ids == (0,) for batch in simulator.resets)
            evidence = []
            for r in second.rollouts:
                assert r.status is RolloutStatus.COMPLETED
                rid = r.turns[0].completion.request_id
                evidence.append((r.environment_score.session_id, rid, _derive_request_seed(config.generator.seed, rid)))
            return evidence
        finally:
            await service.close_all_sessions()
            assert simulator.closes == 1

    live = asyncio.run(asyncio.wait_for(exercise(1), timeout=5))
    restored = asyncio.run(asyncio.wait_for(exercise(2), timeout=5))
    assert live == restored
    assert [(session, turn) for session, turn, seed in live] == [
        (f"g2-0-{i}-{i + 5}", f"g2-0-{i}-{i + 5}-turn-0") for i in range(4)
    ]
    assert len({seed for _, _, seed in live}) == 4


def test_cpu_message_actor_keeps_its_local_allocator(monkeypatch):
    config = _make_config(environment=_actor_environment())
    captured, _ = _capture_service_construction(monkeypatch, track_resolver=True)
    identity = SimpleNamespace(run_id="cpu", attempt=2)
    monarch.RolloutServiceFactory(config, "/model", run_identity=identity).build(
        generator=object(), environment=object()
    )
    assert captured["request_topology"] is None
