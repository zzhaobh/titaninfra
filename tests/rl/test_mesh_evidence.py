"""Rank-local evidence from the trainer's existing process group and device meshes."""

import hashlib
import json
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from titaninfra.monitoring.evidence import bind_engine_evidence


def _snapshot(tmp_path, context, task="rl", role="trainer"):
    output = SimpleNamespace(
        directory=tmp_path,
        identity=SimpleNamespace(task=task, run_id="test", attempt=1, config_digest="digest"),
        state={"role": role, "rank": 0},
        monitor=None,
        persist=Mock(),
        observe_checkpoint=Mock(),
    )
    engine = SimpleNamespace(model_parts=[], parallelism_context=context, checkpointer=SimpleNamespace())
    bind_engine_evidence(output, engine)
    payload = (tmp_path / "model-snapshot.json").read_bytes()
    assert output.state["model_snapshot"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert engine.checkpointer.event_observer is output.observe_checkpoint
    output.persist.assert_called_once()
    return json.loads(payload)


def _mesh(ranks, coordinate):
    return SimpleNamespace(mesh=torch.tensor(ranks), get_coordinate=lambda: [coordinate])


def test_actual_trainer_rank_and_mesh_coordinates(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 5)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    properties = Mock(return_value=SimpleNamespace(uuid="GPU-physical"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    context = SimpleNamespace(
        _single_axis_meshes={
            "dp": _mesh([1, 3, 5, 7], 2),
            "dp_replicate": _mesh([1, 5], 1),
            "dp_shard": _mesh([5, 7], 0),
            "ep": _mesh([5], 0),
        },
        get_optional_mesh=Mock(side_effect=AssertionError("must not initialize process groups")),
    )
    snapshot = _snapshot(tmp_path, context)
    assert snapshot["rank"] == 0  # The actor label is independent of the distributed rank.
    assert snapshot["rank_placement"] == {
        "host": socket.gethostname(),
        "global_rank": 5,
        "visible_device_index": 1,
        "gpu_uuid": "GPU-physical",
        "meshes": {
            "dp": {"ranks": [1, 3, 5, 7], "coordinate": 2},
            "dp_replicate": {"ranks": [1, 5], "coordinate": 1},
            "dp_shard": {"ranks": [5, 7], "coordinate": 0},
            "ep": {"ranks": [5], "coordinate": 0},
        },
    }
    properties.assert_called_once_with(1)
    context.get_optional_mesh.assert_not_called()


def test_partial_observation_retains_independent_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", Mock(side_effect=RuntimeError("group unavailable")))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", Mock(side_effect=RuntimeError("device unavailable")))
    broken = _mesh([2], 0)
    broken.get_coordinate = Mock(side_effect=RuntimeError("mesh unavailable"))
    context = SimpleNamespace(_single_axis_meshes={"dp": _mesh([0, 2], 1), "ep": broken})
    placement = _snapshot(tmp_path, context)["rank_placement"]
    assert placement["global_rank"] is None and placement["gpu_uuid"] is None
    assert placement["visible_device_index"] == 0
    assert placement["meshes"] == {
        "dp": {"ranks": [0, 2], "coordinate": 1},
        "dp_replicate": None,
        "dp_shard": None,
        "ep": None,
    }


def test_uninitialized_worker_does_not_build_mesh_or_initialize_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    current = Mock()
    monkeypatch.setattr(torch.cuda, "current_device", current)
    context = SimpleNamespace(_single_axis_meshes={}, get_optional_mesh=Mock())
    placement = _snapshot(tmp_path, context)["rank_placement"]
    assert placement["global_rank"] is placement["gpu_uuid"] is placement["visible_device_index"] is None
    assert list(placement["meshes"].values()) == [None] * 4
    context.get_optional_mesh.assert_not_called()
    current.assert_not_called()


@pytest.mark.parametrize(("task", "role"), [("pretrain", "trainer"), ("rl", "generator")])
def test_other_roles_keep_snapshot_contract(tmp_path, task, role):
    assert "rank_placement" not in _snapshot(tmp_path, None, task, role)
