"""Whole-matrix boundaries and the native DistMuon update on fixed CPU inputs."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.distributed.flex_shard import BlockShard, ComputeLayout, DistMuon, Owned
from torchtitan.distributed.flex_shard import dist_muon as native
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _TensorRegion

from tests.test_dist_muon_config import _k3_config_and_spec
from titaninfra.optimizers import dist_muon as k3
from titaninfra.optimizers import inkling2_dist_muon as mini
from titaninfra.optimizers import inkling2_dist_muon_kernel as kernel
from titaninfra.optimizers._dist_muon_matrix import ep_edp_expert_layout


def test_expert_partition_order_and_model_specific_axes():
    shared = ep_edp_expert_layout()
    assert shared == ComputeLayout(
        shardings_by_mesh_axis={"edp_shard": Shard(0), "ep": Shard(0)},
        shard_order_by_tensor_dim={0: ("ep", "edp_shard")},
        compute_dtype=torch.bfloat16,
    )
    for ep in (4, 8):
        assert k3._per_expert_compute_layout(SimpleNamespace(expert_parallel_degree=ep)) == shared
    dp_only = k3._per_expert_compute_layout(SimpleNamespace(expert_parallel_degree=1))
    assert dict(dp_only.shardings_by_mesh_axis) == {"dp_shard": Shard(0), "dp_shard_cp": Shard(0)}
    with pytest.raises(ValueError, match="positive"):
        k3._per_expert_compute_layout(SimpleNamespace(expert_parallel_degree=0))

    for kind in ("w2", "w13"):
        fqn = f"layers.6.feed_forward.routed_experts.{kind}.weight"
        entry = mini._language_inventory()[fqn]
        four = mini._make_contract(fqn, *entry, ep=4)
        eight = mini._make_contract(fqn, *entry, ep=8)
        assert four.upstream_layout == shared
        assert dict(four.kernel_layout.shardings_by_mesh_axis) == {
            "dp_replicate": Replicate(),
            "edp_shard": Shard(0),
            "ep": Shard(0),
        }
        assert four.kernel_layout.shard_order_by_tensor_dim == shared.shard_order_by_tensor_dim
        assert eight.upstream_layout == ComputeLayout(
            shardings_by_mesh_axis={"ep": Shard(0)}, compute_dtype=torch.bfloat16
        )
        assert dict(eight.kernel_layout.shardings_by_mesh_axis) == {"edp_shard": Replicate(), "ep": Shard(0)}
        assert not eight.kernel_layout.shard_order_by_tensor_dim
        for contract in (four, eight):
            assert contract.storage_shape == (entry[0][0] // contract.ep, *entry[0][1:])


def test_k3_rejects_missing_or_inconsistent_attention_boundaries(monkeypatch):
    _, spec = _k3_config_and_spec()
    parallel = SimpleNamespace(expert_parallel_degree=4)
    for index in (0, 3):
        subset = SimpleNamespace(layers=[spec.layers[index]])
        with pytest.raises(ValueError, match="both MLA and KDA"):
            k3.build_kimi_k3_dist_muon_layout(subset, parallel)
    with pytest.raises(ValueError, match="MLA or KDA"):
        k3.build_kimi_k3_dist_muon_layout(SimpleNamespace(layers=[SimpleNamespace(attention=None)]), parallel)
    with monkeypatch.context() as edit:
        edit.setattr(spec.layers[1].attention, "head_dim", spec.layers[0].attention.head_dim * 2)
        with pytest.raises(ValueError, match=r"KDA head widths at layers\.1"):
            k3.build_kimi_k3_dist_muon_layout(spec, parallel)


def test_k3_expert_buckets_do_not_absorb_kda_or_mla_blocks():
    _, spec = _k3_config_and_spec()
    _, layouts, buckets = k3.build_kimi_k3_dist_muon_layout(spec, SimpleNamespace(expert_parallel_degree=4))
    experts = [name for name in layouts if ".routed_experts." in name]
    assert experts and all(layouts[name] == ep_edp_expert_layout() for name in experts)
    assert [name for b in buckets if b.name.endswith(".routed-experts") for name in b.patterns] == experts

    # The debug K3 model starts with KDA and switches to MLA in layer 3.
    blocks = {
        **{f"0.attention.{name}": (128,) for name in ("q_proj", "k_proj", "v_proj", "forget_b", "output_gate")},
        "3.attention.wq_b": (128, 64),
        "3.attention.wkv_a": (512, 64),
        "3.attention.inner_attention.wkv_b": (128, 128),
        "3.attention.gate": (128,),
    }
    for name, sizes in blocks.items():
        layout = layouts[f"layers.{name}.weight"]
        block = BlockShard(dim=0, block_sizes=sizes)
        assert dict(layout.shardings_by_mesh_axis) == {"dp_shard": block, "dp_shard_cp": block}
        period = sum(sizes)
        with pytest.raises(ValueError, match="divisible"):
            block.num_blocks(period - 1)
        packed = torch.arange(2 * period * 3).reshape(2 * period, 3)
        views = native._matrix_batch_views_from_shape(
            packed.shape, matrix_row_sizes=block.block_sizes, logical_row_start=0
        )
        pieces = packed.reshape(2, period, 3).split(sizes, dim=1)
        for view, piece in zip(views, pieces, strict=True):
            assert torch.equal(view.view_as_matrix_batch(packed), piece)
    for name in ("0.attention.forget_a", "0.attention.output_proj", "3.attention.wq_a", "3.attention.wo"):
        assert layouts[f"layers.{name}.weight"].shardings_by_mesh_axis["dp_shard"] == Owned()


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_packed_w13_rejects_gate_row_or_column_shards(dim):
    storage = SimpleNamespace(device_mesh=SimpleNamespace(shape=(4,)), placements=(Shard(dim),), ndim=4)
    with pytest.raises(ValueError, match="tensor dimension 0"):
        native._validate_matrix_batch_storage_placements("layers.6.feed_forward.routed_experts.w13.weight", storage)


@pytest.fixture(scope="module")
def ep_mesh():
    # Exercise rank-local DTensor callbacks. No transport or real distributed run.
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    try:
        yield DeviceMesh("cpu", list(range(4)), mesh_dim_names=("ep",))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(("kind", "shape"), [("w2", (2, 7, 3)), ("w13", (2, 2, 5, 7))])
@pytest.mark.parametrize("nesterov", [True, False])
@torch.no_grad()
def test_native_full_matrix_writeback(ep_mesh, kind, shape, nesterov, monkeypatch):
    """Only the Mini torchtitan backend has the same rounding contract as K3."""
    fqn = f"layers.6.feed_forward.routed_experts.{kind}.weight"
    global_shape = (4 * shape[0], *shape[1:])
    entry = (global_shape, mini._NATIVE_EXPERT)
    contract = mini._make_contract(fqn, *entry, ep=4)
    monkeypatch.setattr(kernel, "_matrix_inventory", lambda: {fqn: entry})
    steps, momentum, lr, decay = 3, 0.75, 0.0625, 0.25
    coeffs = (3.4445, -4.7750, 2.0315)
    seed = torch.arange(math.prod(shape)).reshape(shape).float()
    initial, grad, history = [fn(seed).bfloat16() for fn in (torch.sin, torch.cos, torch.tanh)]
    expected_buffer = history.lerp(grad, 1 - momentum)
    prepared = grad.lerp(expected_buffer, momentum) if nesterov else expected_buffer
    direction = native._zeropower_via_newtonschulz(prepared, ns_coefficients=coeffs, ns_steps=steps, eps=1e-7)
    adjusted_lr = lr * (0.2 * math.sqrt(max(shape[-2:])))
    # Native NS returns a transposed view for tall matrices. Both adapters write
    # the direction into the compute buffer before the BF16 parameter add.
    writeback = torch.empty_like(initial).copy_(direction)
    expected = initial.clone().mul_(1 - lr * decay).add_(writeback, alpha=-adjusted_lr)

    def shard(value):
        return DTensor.from_local(value.clone(), ep_mesh, [Shard(0)])

    for cls in (DistMuon, mini.Inkling2DistMuon):
        param = shard(initial).requires_grad_()
        param.grad = shard(grad)
        buffer = shard(history)
        item = SimpleNamespace(
            fqn=fqn, param=param, group_index=0, storage_is_compute_ready=True, lr_reference_shape=shape[-2:]
        )
        opt = object.__new__(cls)
        opt.state = {param: {"momentum_buffer": buffer}}
        opt.param_groups = [
            dict(
                momentum=momentum,
                nesterov=nesterov,
                lr=lr,
                weight_decay=decay,
                ns_steps=steps,
                ns_coefficients=coeffs,
                eps=1e-7,
                adjust_lr_fn="match_rms_adamw",
            )
        ]
        opt._direction_row_scale_by_fqn = {}
        if cls is DistMuon:
            opt._ns_device = None
            opt._matrix_views_by_fqn = {
                fqn: native._matrix_batch_views_for_regions(Shard(0), (_TensorRegion((0,) * len(shape), shape),))
            }
        else:
            opt._contracts = {fqn: contract}
            opt._owns_dense_matrix = {}
            opt._ns_backend = "torchtitan"
            opt._ns_dtype = torch.bfloat16
            opt._compile_ns = False
            opt._ns_inductor_deterministic = None

        versions = (param._version, buffer._version)
        compute = torch.empty_like(initial)
        opt._prepare_local(item, compute)
        assert torch.equal(buffer.to_local(), expected_buffer)
        assert torch.equal(compute, prepared)
        opt._compute_update(item, compute)
        assert torch.equal(compute, direction)
        assert compute.stride() == writeback.stride()
        assert torch.equal(param.to_local(), initial)
        opt._apply_update(item, compute)
        assert torch.equal(param.to_local(), expected)
        assert torch.equal(param.grad.to_local(), grad)
        assert (param._version, buffer._version) == (versions[0] + 1, versions[1] + 1)
