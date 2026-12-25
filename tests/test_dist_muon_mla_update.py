"""Isolate K3 MLA's two shape corrections on the pinned CPU FlexShard planner."""

import math

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.distributed.flex_shard import DistMuon
from torchtitan.distributed.flex_shard import dist_muon as native

from tests.test_dist_muon_config import _k3_config_and_spec
from titaninfra.optimizers.dist_muon import build_kimi_k3_dist_muon_layout


@pytest.fixture
def last_dp_shard():
    dist.init_process_group("fake", store=FakeStore(), rank=3, world_size=4)
    try:
        yield DeviceMesh("cpu", list(range(4)), mesh_dim_names=("dp_shard",))
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def test_k3_mla_shape_correction_occurs_once_per_block(last_dp_shard, monkeypatch):
    """One real bucket contains a ready Q pair and a KV pair split by storage."""
    model, spec = _k3_config_and_spec()
    _, layouts, buckets = build_kimi_k3_dist_muon_layout(spec, model.to_torchtitan_parallelism_config())
    q, kv = (f"layers.3.attention.{name}.weight" for name in ("wq_b", "wkv_a"))
    (bucket,) = (b for b in buckets if q in b.patterns and kv in b.patterns)
    with torch.device("meta"):
        attention = spec.layers[3].attention
        assert attention.wq_b.build().weight.shape == (768, 128)
        assert attention.wkv_a.build().weight.shape == (576, 256)

    def shard(rows, columns):
        local = torch.ones(rows, columns, dtype=torch.float32)
        return DTensor.from_local(local, last_dp_shard, [Shard(0)]).requires_grad_()

    lr, decay = 0.0625, 0.25
    ns = dict(ns_steps=3, ns_coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7)
    opt = object.__new__(DistMuon)
    opt._ns_device = None
    opt.param_groups = [
        dict(
            params=[shard(192, 128), shard(144, 256)],
            param_names=[q, kv],
            lr=lr,
            weight_decay=decay,
            adjust_lr_fn="match_rms_adamw",
            **ns,
        )
    ]
    opt._specs = (bucket._bind(last_dp_shard),)
    q_item, kv_item = opt._build_parameter_compute_layouts(layouts)
    opt._initialize_plan((q_item, kv_item))
    assert q_item.storage_is_compute_ready and q_item.lr_reference_shape == (192, 128)
    assert not kv_item.storage_is_compute_ready and kv_item.lr_reference_shape == (576, 256)
    assert set(opt._direction_row_scale_by_fqn) == {kv}

    # Tag the direction by block shape. This isolates scaling from NS arithmetic.
    values = {(128, 128): 1.0, (64, 128): -1.0, (512, 256): 2.0, (64, 256): -2.0}

    def tagged(matrices, **kwargs):
        assert kwargs == ns and matrices.shape[0] == 1
        return torch.full_like(matrices, values[tuple(matrices.shape[1:])], dtype=torch.bfloat16)

    monkeypatch.setattr(native, "_zeropower_via_newtonschulz", tagged)
    q_direction = torch.zeros(192, 128, dtype=torch.float32)
    opt._compute_update(q_item, q_direction)
    # Emulate each compute participant's callback and the return copy. No collective.
    (plan,) = opt._bucket_plans[0].redistribution_plans
    regions = [region for rank in range(4) for region in plan.compute_partition(rank).logical_regions]
    assert sorted((r.offsets, r.shape) for r in regions) == [((0, 0), (512, 256)), ((512, 0), (64, 256))]
    returned = torch.empty(576, 256, dtype=torch.float32)
    for region in regions:
        views = native._matrix_batch_views_for_regions(kv_item.compute_sharding, (region,))
        monkeypatch.setitem(opt._matrix_views_by_fqn, kv, views)
        direction = torch.zeros(region.shape, dtype=torch.bfloat16)
        opt._compute_update(kv_item, direction)
        assert torch.all(direction == values[region.shape])
        returned.narrow(0, region.offsets[0], region.shape[0]).copy_(direction)

    # DP rank 3 holds a full Q pair and KV rows 432..575 (80 latent, 64 RoPE).
    for item, direction, spans in (
        (q_item, q_direction, ((128, 128), (64, 64))),
        (kv_item, returned[432:], ((80, 512), (64, 64))),
    ):
        version = item.param._version
        opt._apply_update(item, direction)
        assert item.param._version == version + 1
        columns = item.param.shape[1]
        # Preserve the pinned two FP32 roundings, including the add's alpha.
        factor = 0.2 * math.sqrt(item.lr_reference_shape[0])
        expected = torch.cat(
            [
                torch.full((rows, columns), values[width, columns], dtype=torch.float32).mul_(
                    (0.2 * math.sqrt(max(width, columns))) / factor
                )
                for rows, width in spans
            ]
        )
        assert torch.equal(direction, expected)
        reference = torch.ones_like(expected).mul_(1 - lr * decay).add_(expected, alpha=-(lr * factor))
        assert torch.equal(item.param.to_local(), reference)
