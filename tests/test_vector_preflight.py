"""Dedicated simulator devices are independent of training and serving capacity."""

import json
from typing import Never

import pytest

from tests.rl.public_config_fixtures import _make_config, _model
from titaninfra.config import ClusterConfig, DisjointGPUConfig, VectorEnvironmentConfig, preflight
from titaninfra.planning.admission import admit, bind_report
from titaninfra.planning.plan import digest

_IDS = ("7", "0", "6", "1", "5", "2", "4", "3")


def _factory(device: str, capacity: int) -> Never:
    raise AssertionError("Preflight must not initialize a simulator")


def _recipe(*, ids=_IDS, slots=128):
    return _make_config(
        model=_model().model_copy(update={"ep": 2}),
        resources=DisjointGPUConfig(trainer_gpus=4, generator_gpus=2, environment_gpus=2, device_ids=ids),
        environment=VectorEnvironmentConfig(
            factory=_factory,
            dataset="simulation.scenes:training",
            num_envs_per_worker=slots,
            max_context_tokens=1536,
            max_turns=8,
        ),
    )


def _bind_path(tmp_path, monkeypatch, plan):
    path = tmp_path / "approved.json"
    path.write_text(plan.to_json(), encoding="utf-8")
    monkeypatch.setenv("TITANINFRA_PLAN", str(path))
    monkeypatch.setenv("NPROC_PER_NODE", "8")
    return path


def _edit_allocation(path, **changes):
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("sha256")
    payload["candidates"][0]["allocation"].update(changes)
    path.write_text(json.dumps({**payload, "sha256": digest(payload)}), encoding="utf-8")


def test_vector_preflight_partitions_once_and_binds_without_device_discovery(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config = _recipe()
    plan = preflight(rl=config, cluster=ClusterConfig(gpus_per_node=8), node_counts=[1, 2])
    assert plan.invalid_node_counts == (2,)
    candidate = plan.require_valid()
    allocation = candidate.allocation
    assert allocation.trainer_device_ids == (7, 0, 6, 1)
    assert allocation.generator_device_ids == (5, 2)
    assert allocation.environment_device_ids == (4, 3)
    assert allocation.allocated_gpu_count == 8
    assert allocation.gpu_memory_utilization == (0.85, 0.85)
    assert allocation.environment_slots == 256
    assert candidate.mesh.world_size == candidate.mesh.dp_shard == 4
    assert candidate.mesh.ep == candidate.mesh.edp_shard == 2
    assert candidate.inputs.rollout_capacity.serving_replicas == 2
    assert candidate.inputs.rollout_slots == config.train.global_batch_size == 4
    assert "environment_workers=2 num_envs_per_worker=128 environment_slots=256" in plan.summary()
    assert any("resources.environment_gpus" in check.fields for check in candidate.pending)
    path = _bind_path(tmp_path, monkeypatch, plan)
    approved = admit(path, nodes="1", gpus_per_node=8, controller=True)
    assert approved["candidates"][0]["allocation"]["environment_device_ids"] == [4, 3]
    assert bind_report(rl=config) == (candidate, approved["sha256"])
    with pytest.raises(ValueError, match="stale"):
        bind_report(rl=_recipe(slots=64))
    _edit_allocation(path, environment_device_ids=[3, 4])
    with pytest.raises(ValueError, match="Worker allocation"):
        bind_report(rl=config)


def test_device_grant_and_simulator_capacity_are_not_training_or_serving_budgets():
    config = _recipe(ids=None, slots=1)
    with pytest.raises(ValueError, match="resources.device_ids"):
        preflight(rl=config, cluster=ClusterConfig(gpus_per_node=7)).require_valid()
    candidate = preflight(rl=config, cluster=ClusterConfig(gpus_per_node=10)).require_valid()
    assert candidate.allocation.environment_device_ids == (6, 7)
    assert candidate.allocation.allocated_gpu_count == 8
    assert candidate.allocation.environment_slots == 2
    assert candidate.inputs.rollout_slots == candidate.mesh.world_size == 4
    assert candidate.inputs.rollout_capacity.serving_replicas == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"environment_device_ids": [7, 3]},
        {"environment_device_ids": [2, 3]},
        {"environment_device_ids": [3, 3]},
        {"environment_device_ids": [4]},
        {"environment_device_ids": []},
        {"environment_device_ids": [4, 8]},
        {"environment_device_ids": [4, False]},
        {"environment_device_ids": None},
        {"environment_slots": 255},
        {"num_envs_per_worker": False, "environment_slots": 0},
        {"num_envs_per_worker": 0, "environment_slots": 0},
        {"placement": "colocated"},
    ],
)
def test_rehashed_invalid_vector_plans_are_rejected_at_admission(tmp_path, monkeypatch, changes):
    plan = preflight(rl=_recipe(), cluster=ClusterConfig(gpus_per_node=8))
    path = _bind_path(tmp_path, monkeypatch, plan)
    _edit_allocation(path, **changes)
    with pytest.raises(ValueError, match="environment|device"):
        admit(path, nodes="1", gpus_per_node=8, controller=True)


def test_binding_rejects_an_entirely_removed_environment_even_with_a_fresh_checksum(tmp_path, monkeypatch):
    config = _recipe()
    path = _bind_path(tmp_path, monkeypatch, preflight(rl=config, cluster=ClusterConfig(gpus_per_node=8)))
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("sha256")
    allocation = payload["candidates"][0]["allocation"]
    for name in ("environment_device_ids", "num_envs_per_worker", "environment_slots"):
        del allocation[name]
    path.write_text(json.dumps({**payload, "sha256": digest(payload)}), encoding="utf-8")
    with pytest.raises(ValueError, match="Worker allocation"):
        bind_report(rl=config)


def test_simulator_costs_stay_unknown_and_outside_collectives(tmp_path, monkeypatch):
    config = _recipe()
    cluster = ClusterConfig(gpus_per_node=8, gpu_memory_gb=96)
    plan = preflight(rl=config, cluster=cluster, analyze_shapes=True)
    candidate = plan.require_valid()
    costs = candidate.costs
    assert [r.device_id for r in costs.ranks] == list(range(8))
    assert any("simulator" in message for message in costs.pending)
    assert all(set(c.device_ids) <= {7, 0, 6, 1} for c in costs.collectives)
    for device in (3, 4):
        rank = costs.ranks[device]
        assert rank.trainer_rank is rank.generator_replica is rank.generator_target_bytes is None
        assert rank.publication_payload_bytes == 0
        (phase,) = rank.phases
        assert phase.phase == "environment"
        assert phase.estimated_bytes is phase.host_offload_bytes is None
        (peak,) = costs.compare_peaks("environment", {device: 123})
        assert peak.estimated_bytes is peak.error_bytes is peak.relative_error is None
        with pytest.raises(ValueError, match="phase"):
            costs.compare_peaks("step", {device: 123})
    path = _bind_path(tmp_path, monkeypatch, plan)
    approved = json.loads(path.read_text(encoding="utf-8"))
    assert bind_report(rl=config) == (candidate, approved["sha256"])


def test_zero_environment_devices_preserve_old_wire_shape_and_launch(tmp_path, monkeypatch):
    config = _make_config()
    cluster = ClusterConfig(gpus_per_node=8)
    plan = preflight(rl=config, cluster=cluster)
    explicit = config.model_copy(update={"resources": {"environment_gpus": 0}})
    assert preflight(rl=explicit, cluster=cluster).to_json() == plan.to_json()
    candidate = plan.require_valid()
    assert candidate.allocation.environment_device_ids == ()
    assert candidate.allocation.environment_slots is None
    path = _bind_path(tmp_path, monkeypatch, plan)
    approved = json.loads(path.read_text(encoding="utf-8"))
    assert {"environment_device_ids", "num_envs_per_worker", "environment_slots"}.isdisjoint(
        approved["candidates"][0]["allocation"]
    )
    assert bind_report(rl=explicit) == (candidate, approved["sha256"])
