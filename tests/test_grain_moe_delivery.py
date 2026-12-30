"""Grain delivery, Moonlight routing and optimizer hooks on a dense CPU mesh.

The expert matrices stay on Meta. A sum of local gate gradients is a reference
for token ownership, independent of the accelerator's parameter sharding.
"""

from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from tests.test_grain_loader import config
from tests.test_grain_unified_layout_gloo import _ROWS, _bind, _shard, _update
from tests.test_mtp_loader_targets import _stream
from titaninfra.config._pipeline import routed_tokens_per_rank
from titaninfra.data.grain_layout import loss_by_dp


@pytest.mark.parametrize("owner", [-1, True, 1.0, 2])
def test_invalid_owner_cannot_alias_another_dp_rank(owner):
    with pytest.raises(ValueError, match="DP owner"):
        loss_by_dp([(0.1, 0, 1), (0.2, owner, 1)], dp=2, cp=1)


@pytest.mark.parametrize(("dp", "cp"), [(0, 1), (1, 0), (True, 1), (1, True)])
def test_invalid_loss_mesh(dp, cp):
    with pytest.raises(ValueError, match="dimensions"):
        loss_by_dp([], dp=dp, cp=cp)


def test_even_cp_shards_can_leave_an_uneven_tp_router_split():
    # CP2 leaves three tokens per rank. Replicated dense inputs still need
    # equal TP shards when the routed branch enters expert parallelism.
    with pytest.raises(ValueError, match="divisible"):
        routed_tokens_per_rank(6, cp=2, tp=2)


def _moonlight(ctx):
    from torchtitan.config.parallelism import ParallelismConfig

    from titaninfra.models.deepseek_v3 import model_registry
    from titaninfra.models.deepseek_v3.model import DeepSeekV3Model

    layout = ParallelismConfig(
        tensor_parallel_degree=ctx.tp,
        context_parallel_degree=ctx.cp,
        expert_parallel_degree=ctx.ep,
        enable_sequence_parallel=ctx.sp_enabled,
    )
    spec = model_registry("moonlight_16b_a3b", parallelism=layout)
    ff = spec.layers[1].feed_forward
    assert ff.num_experts == 64 and ff.router.top_k == 6
    with torch.device("meta"):
        moe = ff.build()
    moe.router = ff.router.build()
    moe.expert_bias_E = torch.zeros(ff.num_experts)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].feed_forward = moe
    gate = moe.router.gate.weight
    with torch.no_grad():
        gate.zero_()
        # Disjoint top-six sets for each two-token slice and a pad-only set.
        for i in range(4):
            gate[6 * i : 6 * (i + 1), i] = torch.linspace(0.5, 2.0, 6)
    opt = torch.optim.SGD([gate], lr=0.1)
    DeepSeekV3Model._register_optimizer_hooks(opt, [model], ctx)
    return moe, opt


def _router_step(ctx, dl):
    moe, opt = _moonlight(ctx)
    gate = moe.router.gate.weight
    plan = dl.prepare_step()
    it = iter(dl)
    seen = torch.zeros_like(moe.expert_bias_E)
    for _ in range(plan.gas):
        batch = next(it)
        part = _shard(ctx, batch.as_input_dict())
        mask = part["padding_mask"]
        # Rows 5 through 9 start at a character with code point 2 mod 6.
        # CP and TP see different routes, including an all-padding slice.
        bucket = (part["input"].long() % 6 // 2).masked_fill(mask, 3)
        features = F.one_hot(bucket, gate.size(1)).float()
        expected = features.chunk(ctx.tp)[dl.tp_rank]
        expected_mask = mask.chunk(ctx.tp)[dl.tp_rank]
        with ctx.activate_spmd():
            x, pad = moe._maybe_shard_routed_branch_inputs_across_tp(expected if ctx.sp_enabled else features, mask)
        assert len(x) == routed_tokens_per_rank(batch.input.numel(), cp=ctx.cp, tp=ctx.tp)
        torch.testing.assert_close(x, expected)
        torch.testing.assert_close(pad, expected_mask)
        scores, ids, _ = moe.router(x, moe.expert_bias_E, padding_mask_T=pad)
        seen += torch.bincount(ids[~pad].flatten(), minlength=seen.numel())
        ((scores * ids).sum(-1).masked_fill(pad, 0).sum() / plan.global_loss_tokens).backward()

    torch.testing.assert_close(moe.router.tokens_per_expert_E, seen)
    dist.all_reduce(seen)
    dist.all_reduce(gate.grad)
    tokens = torch.tensor([ord(c) for row in _ROWS[5:10] for c in row[:-1]])
    assert plan.global_input_tokens == plan.global_loss_tokens == len(tokens)
    ref = gate.detach().clone().requires_grad_()
    scores, ids = ref[:, tokens % 6 // 2].T.sigmoid().topk(6)
    counts = torch.bincount(ids.flatten(), minlength=len(seen)).float()
    torch.testing.assert_close(seen, counts)
    weights = 2.446 * scores / scores.sum(-1, keepdim=True)
    (weights * ids).sum(-1).mean().backward()
    assert ref.grad.norm() > 0
    torch.testing.assert_close(gate.grad, ref.grad)
    opt.step()
    torch.testing.assert_close(gate, ref - 0.1 * ref.grad)
    delta = moe.load_balance_coeff * (counts.mean() - counts).sign()
    torch.testing.assert_close(moe.expert_bias_E, delta - delta.mean())
    assert not moe.router.tokens_per_expert_E.any()
    dl.commit(plan.step)


def _worker(rank, store, cfg, saved, expected):
    from torch.testing._internal.distributed.fake_pg import FakeStore  # noqa: F401
    from torchtitan.distributed.parallelism_context import ParallelismContext

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
        for dp, cp, tp, ep, sp in (
            (2, 2, 1, 4, False),
            (2, 1, 2, 2, False),
            (1, 2, 2, 4, False),
            (1, 2, 2, 2, True),
        ):
            ctx = ParallelismContext(
                dp_replicate=1, dp_shard=dp, cp=cp, tp=tp, ep=ep, pp=1, world_size=4, enable_sequence_parallel=sp
            )
            with patch("torchtitan.distributed.parallelism_context.device_type", "cpu"):
                ctx.build_mesh()
            layout = replace(cfg, tp=tp)
            with _bind(layout, ctx) as dl:
                assert dl.producers == list(range(0, 4, cp * tp))
                assert _update(ctx, dl) == saved
            with _bind(layout, ctx) as restored:
                restored.load_state_dict(saved)
                _router_step(ctx, restored)
                assert restored.state_dict() == expected
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_moonlight_cp_tp_ep_delivery_then_router_update_after_cursor_restore(tmp_path):
    stream = _stream(tmp_path / "rows.parquet", list(_ROWS), "no_pack")
    cfg = config(stream, steps=2, global_batch_size=3, lookahead=32, window=8)
    cursors = []
    with _bind(cfg) as reference:
        for step in range(2):
            plan = reference.prepare_step()
            it = iter(reference)
            for _ in range(plan.gas):
                next(it)
            reference.commit(step)
            cursors.append(reference.state_dict())
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(), cfg, *cursors), nprocs=4, join=True)
