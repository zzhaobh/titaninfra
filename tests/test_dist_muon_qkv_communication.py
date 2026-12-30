"""Cross-check Gloo all-to-all payloads against matrices seen by the real QKV NS kernel.

Counts are off-rank tensor bytes at the collective API, excluding self copies.
They do not measure protocol overhead, NIC traffic, waits or throughput.
"""

import json
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import Shard, distribute_tensor
from torchtitan.distributed.fsdp import resolve_fsdp_mesh
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.attention import FlexInnerAttention, GQAttention, QKVLinear
from torchtitan.models.common.linear import Linear

from tests.test_qkv_dist_muon import _config

_WIDTH = 4
_COLUMNS = 11


def _projection(query, kv):
    # Freeze the output so the only traffic inside step() is the projection under test.
    attention = GQAttention.Config(
        dim=_COLUMNS,
        n_heads=query,
        n_kv_heads=kv,
        head_dim=_WIDTH,
        rope=None,
        inner_attention=FlexInnerAttention.Config(),
        qkv_linear=QKVLinear.Config(
            n_heads=query,
            n_kv_heads=kv,
            head_dim=_WIDTH,
            wqkv=Linear.Config(in_features=_COLUMNS, out_features=(query + 2 * kv) * _WIDTH),
        ),
        wo=Linear.Config(in_features=query * _WIDTH, out_features=_COLUMNS),
    ).build()
    attention.wo.requires_grad_(False)
    return attention


def _observe(optimizer, mesh):
    (leaf,) = optimizer.optimizers
    calls, batches = [], []
    exchange, direction = dist.all_to_all_single, leaf._direction

    def record_exchange(output, source, **kwargs):
        result = exchange(output, source, **kwargs)
        assert kwargs["group"] is mesh.get_group() and dist.get_backend(kwargs["group"]) == "gloo"
        assert not kwargs.get("async_op", False)
        assert source.dtype == output.dtype == torch.bfloat16
        # Snapshot the completed call before FlexShard reuses these packed buffers.
        sent = source.clone().split(kwargs["input_split_sizes"])
        received = output.clone().split(kwargs["output_split_sizes"])
        calls.append((sent, received))
        return result

    def record_direction(matrices, steps):
        before = matrices.bfloat16().clone()
        result = direction(matrices, steps)
        batches.append((before, matrices.bfloat16().clone()))
        return result

    with patch.object(dist, "all_to_all_single", record_exchange), patch.object(leaf, "_direction", record_direction):
        optimizer.step()
    return calls, batches


def _check_payload(calls, leg, source, destination, expected):
    sent = calls[source][leg][0][destination]
    received = calls[destination][leg][1][source]
    assert torch.equal(sent, received)
    # Packing can reorder complete chunks. The scalar multiset and exact size
    # must still agree with the intersection of storage and compute owners.
    assert torch.equal(sent.float().sort().values, expected.float().sort().values)
    return sent.nbytes


def _audit(observed, gradient, axis):
    calls, batches = zip(*observed, strict=True)
    # First Nesterov step at momentum .75 with a zero buffer. Identify each
    # physical head independently of the FlexShard scheduling or bucket plan.
    prepared = (gradient * (7 / 16)).bfloat16().view(-1, _WIDTH, _COLUMNS)
    returned = torch.empty_like(prepared)
    owners = torch.full((len(prepared),), -1)
    for rank, local in enumerate(batches):
        for before, after in local:
            assert before.ndim == 3 and before.shape[1:] == (_WIDTH, _COLUMNS)
            for matrix, result in zip(before, after, strict=True):
                (index,) = (prepared == matrix).all(dim=(1, 2)).nonzero().flatten().tolist()
                assert owners[index] == -1
                owners[index] = rank
                returned[index].copy_(result)
    assert (owners >= 0).all()
    if axis == 1:
        assert owners.unique().numel() == 1  # Owned must assemble the entire projection.
    else:
        assert owners.unique().numel() == 2  # The row fixtures have at least two full heads.

    aligned = axis == 0 and len(prepared) % 2 == 0
    assert all(len(events) == (0 if aligned else 2) for events in calls)
    compute_owner = owners.repeat_interleave(_WIDTH)[:, None].expand_as(gradient)
    to_compute, to_storage = [0, 0], [0, 0]
    for storage in range(2):
        compute = 1 - storage
        remote = compute_owner.chunk(2, dim=axis)[storage] == compute
        if aligned:
            assert not remote.any()
            continue
        outbound = prepared.view_as(gradient).chunk(2, dim=axis)[storage][remote]
        inbound = returned.view_as(gradient).chunk(2, dim=axis)[storage][remote]
        to_compute[storage] = _check_payload(calls, 0, storage, compute, outbound)
        to_storage[compute] = _check_payload(calls, 1, compute, storage, inbound)
    if not aligned:
        assert sum(to_compute) == sum(to_storage) > 0
    return {"head_owners": owners.tolist(), "to_compute_sent_bytes": to_compute, "to_storage_sent_bytes": to_storage}


def _worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(root / "gloo").as_uri(), rank=rank, world_size=2)
    try:
        context = ParallelismContext(
            dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=1, world_size=2, enable_sequence_parallel=False
        )
        with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
            context.build_mesh()
            mesh, _ = resolve_fsdp_mesh(context)
        # Aligned GQA, split MQA and MHA, then odd column splits of two sizes.
        for query, kv, axis in ((6, 2, 0), (5, 1, 0), (3, 3, 0), (5, 1, 1), (6, 2, 1)):
            model = _projection(query, kv)
            config = _config(model)
            packed = model.qkv_linear.wqkv
            shape = packed.weight.shape
            gradient = torch.arange(1, packed.weight.numel() + 1, dtype=torch.float32).view(shape)
            packed.weight = nn.Parameter(distribute_tensor(torch.zeros(shape), mesh, [Shard(axis)]))
            optimizer = config.build(model_parts=[model], parallelism_context=context)
            packed.weight.grad = distribute_tensor(gradient, mesh, [Shard(axis)])
            local = _observe(optimizer, mesh)
            observed = [None, None]
            dist.all_gather_object(observed, local)
            report = _audit(observed, gradient, axis)
            if rank == 0:
                print(json.dumps(dict(query=query, kv=kv, storage_axis=axis, **report)), flush=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires native Gloo all-to-all")
def test_qkv_off_rank_payloads_match_observed_complete_head_owners(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2)
