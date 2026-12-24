from dataclasses import replace

import torch
import torch.distributed as dist
from torch import nn


def test_grain_expert_parallel(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)


def _worker(rank, store):
    from torch.testing._internal.distributed.fake_pg import FakeStore  # noqa: F401
    from torchtitan.distributed.parallelism_context import ParallelismContext

    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        ctx = ParallelismContext(
            dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=2, world_size=2, enable_sequence_parallel=False
        )
        ctx.build_mesh()
        assert ctx.ep_enabled
        for axis in ("dp", "loss", "ep"):
            assert dist.get_backend(ctx.get_mesh(axis).get_group()) == "gloo"
            assert dist.get_process_group_ranks(ctx.get_mesh(axis).get_group()) == [0, 1]
        with ctx.activate_spmd():
            _check(ctx, rank)
    finally:
        dist.destroy_process_group()


def _check(ctx, rank):
    from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS, _moe
    from titaninfra.models.inkling2_loop.model import Inkling2Mini

    shape = replace(MODEL_FLAVORS["debugmodel"], num_experts=4, top_k=1)
    moe = _moe(shape, enable_ep=True).build()
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].feed_forward = moe
    with torch.no_grad():
        moe.router.gate.weight.zero_()
        moe.router.gate.weight[:, :4].copy_(torch.eye(4))
        moe.router.tokens_per_expert_E.zero_()
    scale = nn.Parameter(torch.arange(1, 5, dtype=torch.float32).chunk(2)[rank].clone())
    opt = torch.optim.SGD([scale], lr=0.01)
    Inkling2Mini._register_optimizer_hooks(opt, [model], ctx)
    # Equal Gloo splits include padding; only rank zero contributes real tokens.
    ids = torch.tensor([2, 2, 0, 1] if rank == 0 else [0, 1, 2, 3])
    mask = torch.arange(4) >= (3 if rank == 0 else 0)
    x = torch.nn.functional.one_hot(ids, shape.dim).float().requires_grad_()
    scores, indices, routes = moe.router(x, moe.expert_bias_E, padding_mask_T=mask)
    dispatcher = moe.routed_experts.token_dispatcher
    routed, counts, meta = dispatcher.dispatch(x, scores, indices, routes)
    assert counts.numel() == 2
    y = routed * torch.repeat_interleave(scale, counts.long()).unsqueeze(1)
    out = dispatcher.combine(y, meta, x)
    torch.testing.assert_close(out, x * (ids + 1)[:, None] * 8)
    out[~mask].sum().div(3).backward()
    expected = (ids + 1).float().masked_fill(mask, 0) * 8 / 3
    torch.testing.assert_close(x.grad, expected[:, None].expand_as(x))
    torch.testing.assert_close(scale.grad, torch.tensor([1.0, 0.0, 2.0, 0.0]).chunk(2)[rank] * 8 / 3)
    opt.step()
    torch.testing.assert_close(moe.expert_bias_E, torch.tensor([-0.001, 0.001, -0.001, 0.001]))
