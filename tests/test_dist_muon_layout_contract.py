"""Resolve K3's routed expert axes with the pinned FlexShard planner on CPU."""

from dataclasses import replace
from types import SimpleNamespace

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

from titaninfra.optimizers.dist_muon import build_kimi_k3_dist_muon_layout, matrix_group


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


def test_k3_rejects_unrecognized_projection_and_partial_expert_set(k3_ep2, monkeypatch):
    spec, parallel = k3_ep2
    with monkeypatch.context() as edit:
        edit.setattr(spec.layers[1], "feed_forward", object())
        with pytest.raises(ValueError, match="latent MoE"):
            build_kimi_k3_dist_muon_layout(spec, parallel)
    with pytest.raises(ValueError, match="whole experts"):
        build_kimi_k3_dist_muon_layout(spec, SimpleNamespace(expert_parallel_degree=3))


def test_k3_local_stage_keeps_roles_and_rejects_incomplete_or_shadowed_groups(k3_ep2):
    spec, parallel = k3_ep2
    pattern, layouts, _ = build_kimi_k3_dist_muon_layout(spec, parallel)
    with torch.device("meta"):
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleDict({"3": spec.layers[3].build()})
    config = SimpleNamespace(pattern=pattern, compute_sharding_by_fqn=layouts)
    actual = matrix_group(model, config, set())
    local = {k for k in layouts if k.startswith("layers.3.")}
    assert set(actual["param_names"]) == local
    assert "layers.3.feed_forward.router.gate.weight" in local
    with pytest.raises(ValueError, match="shadowed"):
        matrix_group(model, config, {actual["param_names"][0]})
    attn = model.layers["3"].attention
    model.tied = attn.wq_a
    with pytest.raises(ValueError, match="aliased"):
        matrix_group(model, config, set())
    del model.tied
    attn.wq_a.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen"):
        matrix_group(model, config, set())
    attn.wq_a.weight.requires_grad_(True)
    weight = attn.wq_b.weight
    attn.wq_b.weight = torch.nn.Parameter(weight[:-1])
    with pytest.raises(ValueError, match="head boundaries"):
        matrix_group(model, config, set())
    del attn.wq_b
    with pytest.raises(ValueError, match="Missing K3"):
        matrix_group(model, config, set())


def _matrix_gloo_worker(rank, store):
    import inspect
    from unittest.mock import patch

    from torchtitan.distributed.fsdp import resolve_fsdp_mesh
    from torchtitan.distributed.parallelism_context import ParallelismContext
    from torchtitan.models.common.linear import GroupedLinear, Linear

    from tests.test_dist_muon_core import _matrix_config, _reference_matrix_update
    from titaninfra.optimizers._dist_muon_matrix import build_matrix_plan
    from titaninfra.optimizers._matrix_update import ShardedMatrixDistMuon

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        context = ParallelismContext(
            dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=1, world_size=2, enable_sequence_parallel=False
        )
        # TorchTitan caches the accelerator type at import. Hiding CUDA alone
        # does not guarantee a CPU mesh on a CUDA-enabled PyTorch build.
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            context.build_mesh()
            mesh, _ = resolve_fsdp_mesh(context)
        assert mesh.device_type == "cpu"

        def shard(tensor, dim):
            local = tensor.tensor_split(2, dim=dim)[rank].contiguous()
            return DTensor.from_local(local, mesh, [Shard(dim)], shape=tensor.shape, stride=tensor.stride())

        model = torch.nn.Module()
        model.rows = torch.nn.Linear(3, 5, bias=False)
        model.columns = torch.nn.Linear(5, 3, bias=False)
        model.single = torch.nn.Linear(5, 1, bias=False)
        model.stacked = Linear.Config(in_features=3, out_features=5, num_linears=2).build()
        model.experts = GroupedLinear.Config(group_size=3, in_features=5, out_features=3, num_linears=2).build()
        dims = {"rows": 0, "columns": 1, "single": 0, "stacked": 1, "experts": 2}
        random = torch.Generator().manual_seed(83)
        expected, momentum = {}, {}
        signature = build_matrix_plan(model, muon_min_ndim_size=1).signature()
        for name, layer in model.named_children():
            expected[name] = torch.randn(layer.weight.shape, generator=random)
            momentum[name] = torch.zeros_like(expected[name])
            layer.weight = torch.nn.Parameter(shard(expected[name], dims[name]))
        assert model.rows.weight.to_local().shape == (3 - rank, 3)
        assert model.columns.weight.to_local().shape == (3, 3 - rank)
        assert model.single.weight.to_local().shape == (1 - rank, 5)
        cfg = _matrix_config(matrix_signature=signature)
        optim = cfg.build(model_parts=[model], parallelism_context=context)
        (leaf,) = optim.optimizers
        assert isinstance(leaf, ShardedMatrixDistMuon)
        assert inspect.unwrap(type(leaf).step) is inspect.unwrap(native.DistMuon.step)
        for lr in (0.02, 0.007):
            leaf.param_groups[0]["lr"] = lr
            for name, layer in model.named_children():
                grad = torch.randn(expected[name].shape, generator=random)
                layer.weight.grad = shard(grad, dims[name])
                expected[name], momentum[name] = _reference_matrix_update(expected[name], grad, momentum[name], lr=lr)
            optim.step()
            for name, layer in model.named_children():
                actual = layer.weight.to_local()
                buffer = leaf.state[layer.weight]["momentum_buffer"].to_local()
                torch.testing.assert_close(actual, expected[name].tensor_split(2, dim=dims[name])[rank])
                torch.testing.assert_close(buffer, momentum[name].tensor_split(2, dim=dims[name])[rank])

        # Splitting the gate/up axis does not implement the native storage contract.
        model.experts.weight = torch.nn.Parameter(shard(expected["experts"], 1))
        with pytest.raises(ValueError, match="unsupported matrix storage"):
            cfg.build(model_parts=[model], parallelism_context=context)
        model.experts.weight = torch.nn.Parameter(expected["experts"])
        with pytest.raises(ValueError, match="requires DTensors"):
            cfg.build(model_parts=[model], parallelism_context=context)
    finally:
        dist.destroy_process_group()


def test_matrix_gloo_reassembles_uneven_rows_columns_packed_experts_and_empty_rank(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_matrix_gloo_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_matrix_expert_layout_rejects_wrong_ep_or_edp_order(expert_mesh):
    from titaninfra.optimizers._dist_muon_matrix import MatrixSpec, ep_edp_expert_layout
    from titaninfra.optimizers._matrix_update import matrix_layout

    spec = MatrixSpec(shape=(8, 2, 5, 3), matrix_shape=(5, 3), expert=True, gate_up=True)
    full = torch.zeros(spec.shape)
    param = DTensor.from_local(
        full[:2], expert_mesh, [_StridedShard(0, split_factor=2), Shard(0)], shape=full.shape, stride=full.stride()
    )
    assert matrix_layout("expert", param, spec, ep=2) == ep_edp_expert_layout()
    with pytest.raises(ValueError, match="expert-first"):
        matrix_layout("expert", param, spec, ep=4)
    wrong = DTensor.from_local(full[:2], expert_mesh, [Shard(0), Shard(0)], shape=full.shape, stride=full.stride())
    with pytest.raises(ValueError, match="unsupported EDP"):
        matrix_layout("expert", wrong, spec, ep=2)
