"""Resolve K3's routed expert axes with the pinned FlexShard planner on CPU."""

from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.flex_shard import dist_muon as native
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _dtensor_storage_region_for_participant

from titaninfra.optimizers.dist_muon import build_kimi_k3_dist_muon_layout


@pytest.fixture(scope="module")
def k3_ep2():
    from titaninfra.engine.pretrain import _load_model_spec

    parallel = ParallelismConfig(data_parallel_shard_degree=4, expert_parallel_degree=2)
    spec = _load_model_spec("kimi_k3", "debugmodel", parallelism=parallel, seq_len=128, attn_backend="varlen")
    return spec, parallel


@pytest.fixture(scope="module")
def expert_mesh():
    # Only resolve metadata for the four coordinates. No collectives or optimizer steps.
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    try:
        yield init_device_mesh("cpu", (2, 2), mesh_dim_names=("edp_shard", "ep"))
    finally:
        dist.destroy_process_group()


def _target_regions(fqn, param, layout):
    resolved = native._resolve_storage_to_compute_transition(fqn, param, layout)
    names, placements = zip(*resolved.resolved_compute_layout_signature, strict=True)
    assert names == param.device_mesh.mesh_dim_names
    target = DTensor.from_local(
        param.to_local(), param.device_mesh, placements, shape=param.shape, stride=param.stride()
    )
    regions = tuple(_dtensor_storage_region_for_participant(target, rank) for rank in range(4))
    return resolved, regions


@pytest.mark.parametrize(("kind", "shape"), [("w13", (8, 2, 128, 128)), ("w2", (8, 128, 128))])
def test_k3_ep_before_edp_preserves_whole_expert_projections(k3_ep2, expert_mesh, kind, shape):
    spec, parallel = k3_ep2
    _, layouts, _ = build_kimi_k3_dist_muon_layout(spec, parallel)
    fqn = f"layers.1.feed_forward.routed_experts.{kind}.weight"
    with torch.device("meta"):
        weight = getattr(spec.layers[1].feed_forward.routed_experts, kind).build().weight
    assert weight.shape == shape

    # With eight experts, EP and FSDP both shard the expert dimension.
    # Distinct entries expose any permutation or fusion of the gate/up matrices.
    tagged = torch.arange(weight.numel(), dtype=torch.float32).reshape(weight.shape)
    storage = (_StridedShard(0, split_factor=2), Shard(0))
    param = DTensor.from_local(tagged[:2], expert_mesh, storage, shape=weight.shape, stride=weight.stride())
    assert param.to_local().shape == (2, *weight.shape[1:])
    resolved, regions = _target_regions(fqn, param, layouts[fqn])
    assert not resolved.redistribution_storage_mesh_axes
    (_, edp), (_, ep) = resolved.resolved_compute_layout_signature
    assert type(edp) is _StridedShard and edp.dim == 0 and edp.split_factor == 2
    assert type(ep) is Shard and ep.dim == 0
    for region, start in zip(regions, (0, 4, 2, 6), strict=True):
        assert region.offsets == (start,) + (0,) * (weight.ndim - 1)
        assert region.shape == (2, *weight.shape[1:])
        (view,) = native._matrix_batch_views_for_regions(resolved.compute_sharding, (region,))
        expected = tagged[start : start + 2]
        assert torch.equal(view.view_as_matrix_batch(expected), expected)

    # Omitting EP priority silently exchanges ranks 1 and 2 without changing local shapes.
    default_order = replace(layouts[fqn], shard_order_by_tensor_dim={})
    _, control = _target_regions(fqn, param, default_order)
    assert [region.offsets[0] for region in control] == [0, 2, 4, 6]


def test_k3_rejects_mla_rope_width_drift(k3_ep2, monkeypatch):
    spec, parallel = k3_ep2
    width = spec.layers[3].attention.qk_rope_head_dim
    assert spec.layers[7].attention.qk_rope_head_dim == width
    monkeypatch.setattr(spec.layers[7].attention, "qk_rope_head_dim", width * 2)
    with pytest.raises(ValueError, match=r"consistent MLA block sizes at layers\.7\."):
        build_kimi_k3_dist_muon_layout(spec, parallel)
