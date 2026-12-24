"""CPU tests for comparing trainer metadata without materializing a parameter."""

import json
from dataclasses import replace
from math import prod
from types import SimpleNamespace as NS

import pytest
import torch
from torch.distributed.tensor import _utils
from torch.distributed.tensor.placement_types import Replicate, Shard, _StridedShard

from titaninfra.planning.layouts import verify_parameter_layouts
from titaninfra.planning.mesh import Mesh
from titaninfra.planning.shapes import ShapeReport, _layout

_NAME = "layers.0.proj.weight"


def _forbidden(*args, **kwargs):
    raise AssertionError("layout verification must not enter tensor, state-dict or process-group paths")


def _case(
    *,
    shape=(5, 3),
    local=(2, 3),
    padded=(2, 3),
    axes=(4,),
    coord=(0,),
    placements=None,
    replicas=1,
    ep=1,
    role="dense",
    dim=0,
):
    world = prod(axes)
    shard = world // replicas
    mesh = Mesh(dp=world, dp_shard=shard, dp_replicate=replicas, ep=ep, edp_shard=shard // ep, tp=1, pp=1, cp=1)
    layout = _layout([_NAME], shape, role, shard, ep)
    report = ShapeReport(
        global_parameters=prod(shape),
        local_parameters=tuple(prod(layout.local_shape(rank)) for rank in range(shard)),
        layouts=(layout,),
    )
    param = NS(
        shape=shape,
        device_mesh=NS(shape=axes, get_coordinate=lambda: coord, get_group=_forbidden),
        placements=(Shard(0),) if placements is None else placements,
        _local_tensor=NS(shape=local, is_meta=False),
        to_local=_forbidden,
        full_tensor=_forbidden,
        redistribute=_forbidden,
    )
    record = NS(
        sharded_param=param,
        sharded_size=local,
        padded_sharded_param_size=padded,
        fsdp_placement=Shard(dim),
        needs_nonzero_dim_padding=dim != 0 and local != padded,
        _sharded_param_data=NS(shape=(prod(local if dim else padded),), is_meta=False),
    )
    group = NS(fsdp_params=[record])
    state = NS(_fsdp_param_groups=[group])
    named = {_NAME: param}

    def named_parameters(*, remove_duplicate):
        assert remove_duplicate is False
        return named.items()

    module = NS(_get_fsdp_state=lambda: state)
    part = NS(named_parameters=named_parameters, modules=lambda: [module, module], state_dict=_forbidden)
    return NS(report=report, mesh=mesh, param=param, record=record, part=part, state=state, named=named)


def _verify(case, rank=0):
    return verify_parameter_layouts(case.report, case.mesh, iter([case.part]), rank=rank)


@pytest.mark.parametrize("index, rows, offset", [(0, 2, 0), (1, 2, 2), (2, 1, 4), (3, 0, 5)])
def test_hsdp_short_and_empty_shards_never_allocate_or_create_groups(monkeypatch, index, rows, offset):
    case = _case(axes=(2, 4), coord=(1, index), placements=(Replicate(), Shard(0)), replicas=2, local=(rows, 3))
    with monkeypatch.context() as patch:
        for name in ("arange", "tensor", "empty", "zeros"):
            patch.setattr(torch, name, _forbidden)
        patch.setattr(torch.distributed, "new_group", _forbidden)
        receipt = _verify(case, rank=4 + index)
    assert receipt["status"] == "pass" and receipt["pending"] == []
    assert receipt["dp_shard_rank"] == index
    assert receipt["local_parameters"] == rows * 3
    assert receipt["resident_padding_numel"] == receipt["gather_padding_numel"] == (2 - rows) * 3
    assert receipt["verified_offsets"] == receipt["parameters"] == 1
    region = receipt["regions"][0]
    assert region["offset"] == (offset, 0)
    assert region["local_shape"] == (rows, 3)
    assert region["resident_numel"] == 6
    json.dumps(receipt)


@pytest.mark.parametrize("rank,shard,rows", [(4, 0, 2), (7, 3, 0)])
def test_matching_shard_and_replica_count_do_not_hide_wrong_hsdp_replica(rank, shard, rows):
    case = _case(axes=(2, 4), coord=(0, shard), placements=(Replicate(), Shard(0)), replicas=2, local=(rows, 3))
    assert _verify(case, rank=shard)["status"] == "pass"
    with pytest.raises(ValueError, match=rf"rank={rank} .*replica coordinate=0 must match 1"):
        _verify(case, rank=rank)


def test_stacked_projection_pads_only_during_gather():
    case = _case(
        shape=(2, 5, 3),
        local=(2, 2, 3),
        padded=(2, 3, 3),
        axes=(2,),
        coord=(1,),
        placements=(Shard(1),),
        role="stacked",
        dim=1,
    )
    receipt = _verify(case, rank=1)
    assert receipt["status"] == "pass"
    assert receipt["regions"][0]["offset"] == (0, 3, 0)
    assert receipt["resident_padding_numel"] == 0
    assert receipt["gather_padding_numel"] == 6
    case.record.needs_nonzero_dim_padding = False
    with pytest.raises(ValueError, match="gather-time padding"):
        _verify(case, rank=1)
    del case.record.needs_nonzero_dim_padding
    receipt = _verify(case, rank=1)
    assert receipt["status"] == "pending"
    assert receipt["resident_padding_numel"] == 0 and receipt["gather_padding_numel"] is None


def test_uneven_edp_after_ep_uses_the_actual_strided_placement():
    case = _case(
        shape=(128, 2, 8, 4),
        local=(4, 2, 8, 4),
        padded=(6, 2, 8, 4),
        axes=(3, 8),
        coord=(2, 4),
        placements=(_StridedShard(0, split_factor=8), Shard(0)),
        role="expert",
        ep=8,
    )
    receipt = _verify(case, rank=20)
    assert receipt["status"] == "pass"
    assert receipt["regions"][0]["offset"] == (76, 0, 0, 0)
    assert receipt["resident_padding_numel"] == 128
    case.param.device_mesh.get_coordinate = lambda: (2, 5)
    with pytest.raises(ValueError, match="global offset"):
        _verify(case, rank=20)


def test_expert_fallback_shards_rows_inside_each_ep_group():
    case = _case(
        shape=(4, 2, 8, 4),
        local=(2, 2, 2, 4),
        padded=(2, 2, 3, 4),
        axes=(3, 2),
        coord=(2, 1),
        placements=(Shard(2), Shard(0)),
        dim=2,
        role="expert",
        ep=2,
    )
    receipt = _verify(case, rank=5)
    assert receipt["status"] == "pass"
    assert receipt["regions"][0]["offset"] == (2, 0, 6, 0)
    assert receipt["resident_padding_numel"] == 0
    assert receipt["gather_padding_numel"] == 16


def test_disjoint_chunks_cannot_pass_just_because_first_offset_and_total_match():
    case = _case(shape=(8, 3), local=(4, 3), padded=(4, 3), axes=(2,), placements=(_StridedShard(0, split_factor=2),))
    with pytest.raises(ValueError, match="global offset"):
        _verify(case)


@pytest.mark.parametrize(
    "target, field, value, error",
    [
        ("param", "shape", (6, 3), "global shape"),
        ("local", "shape", (1, 3), "local shape"),
        ("param", "placements", (Replicate(),), "replicas"),
        ("mesh", "get_coordinate", lambda: (1,), "global offset"),
        ("mesh", "get_coordinate", lambda: None, "invalid DTensor coordinate"),
        ("record", "sharded_size", (1, 3), "FSDP local shape"),
        ("record", "padded_sharded_param_size", (3, 3), "FSDP padded shape"),
        ("record", "fsdp_placement", Shard(1), "FSDP shard axis"),
        ("storage", "shape", (5,), "resident FSDP storage shape"),
    ],
)
def test_reject_mismatch_with_rank_and_fqn(target, field, value, error):
    case = _case()
    item = {
        "param": case.param,
        "local": case.param._local_tensor,
        "mesh": case.param.device_mesh,
        "record": case.record,
        "storage": case.record._sharded_param_data,
    }[target]
    setattr(item, field, value)
    with pytest.raises(ValueError, match=rf"rank=0 layers\.0\.proj\.weight .*{error}"):
        _verify(case)


def test_checkpoint_names_and_tied_aliases_require_the_identical_parameter():
    case = _case()
    case.named["layers.0._checkpoint_wrapped_module.proj.weight"] = case.named.pop(_NAME)
    case.named["lm_head.weight"] = case.param
    case.report = replace(case.report, aliases=(("lm_head.weight", _NAME),))
    receipt = _verify(case)
    assert receipt["status"] == "pass" and receipt["aliases"] == 1
    assert receipt["parameters"] == 1 and receipt["local_parameters"] == 6
    case.named["lm_head.weight"] = _case().param
    with pytest.raises(ValueError, match="must share"):
        _verify(case)
    case.named["extra"] = case.named.pop("lm_head.weight")
    with pytest.raises(ValueError, match="missing=.*lm_head.weight.*unexpected=.*extra"):
        _verify(case)


def test_all_group_members_are_verified_before_compressing():
    case = _case()
    other = _case()
    case.named["other"] = other.param
    case.state._fsdp_param_groups += other.state._fsdp_param_groups
    layout = case.report.layouts[0]._replace(names=(_NAME, "other"))
    case.report = replace(case.report, layouts=(layout,), local_parameters=(12, 12, 6, 0), global_parameters=30)
    receipt = _verify(case)
    assert len(receipt["regions"]) == 1 and receipt["regions"][0]["count"] == 2
    other.param.device_mesh.get_coordinate = lambda: (1,)
    with pytest.raises(ValueError, match="other global offset"):
        _verify(case)
    case.named["other"] = case.param
    with pytest.raises(ValueError, match="unexpected tied"):
        _verify(case)


def test_missing_traces_keep_their_pending_reasons_and_skip_model_access():
    mesh = _case().mesh
    for report in (None, ShapeReport(), ShapeReport(pending=("adapter targets unknown",))):
        receipt = verify_parameter_layouts(report, mesh, [object()], rank=0)
        assert receipt["status"] == "pending" and receipt["pending"]
    assert receipt["pending"] == ["adapter targets unknown"]


def test_partial_evidence_does_not_certify_padding_or_offsets(monkeypatch):
    case = _case()
    case.record._sharded_param_data.is_meta = True
    receipt = _verify(case)
    assert receipt["status"] == "pending"
    assert receipt["resident_padding_numel"] is None and receipt["gather_padding_numel"] == 0
    case.state._fsdp_param_groups.clear()
    receipt = _verify(case)
    assert receipt["status"] == "pending" and receipt["verified_offsets"] == 1
    assert receipt["resident_padding_numel"] is receipt["gather_padding_numel"] is None
    monkeypatch.delattr(_utils, "_compute_local_shape_and_chunks")
    receipt = _verify(case)
    assert receipt["status"] == "pending" and receipt["verified_offsets"] == 0
    assert receipt["regions"][0]["offset"] is None
    assert any("chunk helper" in reason for reason in receipt["pending"])


def test_unknown_placement_does_not_hide_local_shape_errors():
    case = _case()
    case.param.placements = (object(),)
    receipt = _verify(case)
    assert receipt["status"] == "pending" and receipt["verified_offsets"] == 0
    case.param._local_tensor.shape = (5, 3)
    with pytest.raises(ValueError, match="local shape"):
        _verify(case)


def test_plain_singleton_parameter_has_no_fsdp_padding():
    case = _case(axes=(1,))
    case.named[_NAME] = NS(shape=(5, 3), is_meta=False)
    receipt = _verify(case)
    assert receipt["status"] == "pass"
    assert receipt["regions"][0]["offset"] == (0, 0)
    assert receipt["resident_padding_numel"] == receipt["gather_padding_numel"] == 0
