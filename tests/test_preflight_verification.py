"""Rank-local engine checks use pre-existing metadata only."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from titaninfra.planning.mesh import Mesh
from titaninfra.planning.verification import verify_engine_mesh

_PLAN = Mesh(dp=8, dp_replicate=2, dp_shard=4, cp=2, tp=2, pp=2, ep=8, edp_shard=2)
# Global rank 53 is in PP stage 1, replica 1, dense shard 1, CP 0, TP 1.
# Its sparse coordinates within that replica are EDP 0 and EP 5.
_GROUPS = {
    "dp": [33, 37, 41, 45, 49, 53, 57, 61],
    "dp_replicate": [37, 53],
    "dp_shard": [49, 53, 57, 61],
    "cp": [53, 55],
    "tp": [52, 53],
    "pp": [21, 53],
    "ep": [48, 49, 50, 51, 52, 53, 54, 55],
    "edp_shard": [53, 61],
    "loss": list(range(33, 64, 2)),
}


def _view(members, coordinate):
    return SimpleNamespace(
        mesh=SimpleNamespace(tolist=lambda: list(members)),
        get_coordinate=lambda: coordinate,
        get_group=Mock(side_effect=AssertionError("must not access process groups")),
    )


def _context(groups=_GROUPS, *, rank=53, world=64):
    forbidden = Mock(side_effect=AssertionError("must not build or reconfigure meshes"))
    return SimpleNamespace(
        world_size=world,
        _single_axis_meshes={axis: _view(members, (members.index(rank),)) for axis, members in groups.items()},
        get_optional_mesh=forbidden,
        get_mesh=forbidden,
        get_all_one_dimensional_meshes=forbidden,
        build_mesh=forbidden,
    )


def test_compare_all_materialized_groups_including_folded_dp_and_loss(monkeypatch):
    context = _context()
    monkeypatch.setattr(Mesh, "groups", Mock(side_effect=AssertionError("avoid enumerating other ranks")))
    assert verify_engine_mesh(_PLAN, context, rank=53) == _GROUPS


def test_singletons_are_real_rank_groups():
    plan = Mesh(dp=8, dp_replicate=1, dp_shard=8, cp=1, tp=1, pp=1, ep=8, edp_shard=1)
    groups = {axis: [6] for axis in _GROUPS}
    groups.update({axis: list(range(8)) for axis in ("dp", "dp_shard", "ep", "loss")})
    context = _context(groups, rank=6, world=8)
    assert verify_engine_mesh(plan, context, rank=6) == groups
    del context._single_axis_meshes["edp_shard"]
    with pytest.raises(ValueError, match="edp_shard.*rank=6"):
        verify_engine_mesh(plan, context, rank=6)


@pytest.mark.parametrize("axis", tuple(_GROUPS))
def test_same_size_wrong_order_is_rejected_for_every_axis(axis):
    context = _context()
    members = _GROUPS[axis][::-1]
    context._single_axis_meshes[axis] = _view(members, (members.index(53),))
    with pytest.raises(ValueError, match=rf"mesh {axis}=.*rank=53.*in order"):
        verify_engine_mesh(_PLAN, context, rank=53)


@pytest.mark.parametrize("members", [[53, 55], [53, 53], [53], [53, 61.0], [[53, 61]]])
def test_wrong_group_duplicates_wrong_size_and_malformed_ranks_fail(members):
    context = _context()
    context._single_axis_meshes["edp_shard"] = _view(members, (0,))
    with pytest.raises(ValueError, match="edp_shard"):
        verify_engine_mesh(_PLAN, context, rank=53)


@pytest.mark.parametrize("coordinate", [None, (1,), [False], (), (0, 1)])
def test_current_worker_must_own_its_planned_coordinate(coordinate):
    context = _context()
    context._single_axis_meshes["cp"] = _view([53, 55], coordinate)
    with pytest.raises(ValueError, match="cp coordinate=.*rank=53"):
        verify_engine_mesh(_PLAN, context, rank=53)


def test_unreadable_mesh_stops_verification_without_rebuilding():
    context = _context()
    context._single_axis_meshes["loss"].get_coordinate = Mock(side_effect=RuntimeError("view unavailable"))
    with pytest.raises(ValueError, match="loss on rank=53"):
        verify_engine_mesh(_PLAN, context, rank=53)
    context.build_mesh.assert_not_called()


@pytest.mark.parametrize("rank", [-1, 64, True, 53.0])
def test_rank_must_be_a_valid_global_integer(rank):
    with pytest.raises(ValueError, match="global rank"):
        verify_engine_mesh(_PLAN, _context(), rank=rank)


def test_fail_before_training_if_the_engine_is_not_ready_or_bound_to_a_different_world():
    context = _context(world=32)
    with pytest.raises(ValueError, match="world_size=32.*world_size=64"):
        verify_engine_mesh(_PLAN, context, rank=53)
    context.world_size = 64
    context._single_axis_meshes.clear()
    with pytest.raises(ValueError, match="after engine initialization"):
        verify_engine_mesh(_PLAN, context, rank=53)
    context.build_mesh.assert_not_called()
