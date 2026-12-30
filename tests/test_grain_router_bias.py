from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from torch import nn


def test_grain_router_bias(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)


def _worker(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        for frozen, fail in [(False, False), (True, False), (False, True)]:
            _step(rank, frozen, fail)
        # A frozen router keeps the regression bounded if only one rank steps.
        for bad_norm in (float("inf"), float("nan")):
            _step(rank, frozen=True, fail=False, bad_norm=bad_norm)
    finally:
        dist.destroy_process_group()


def _step(rank, frozen, fail, bad_norm=None):
    from titaninfra.data.grain_workers import Group
    from titaninfra.engine import grain
    from titaninfra.models.inkling2_loop.flavors import MODEL_FLAVORS, _moe
    from titaninfra.models.inkling2_loop.model import Inkling2Mini

    shape = replace(MODEL_FLAVORS["debugmodel"], num_experts=4, top_k=1)
    moe = replace(_moe(shape, enable_ep=False), freeze_expert_bias=frozen).build()
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].feed_forward = moe
    gate = moe.router.gate.weight
    with torch.no_grad():
        gate.zero_()
        gate[:, :4].copy_(torch.eye(4))
        moe.router.tokens_per_expert_E.zero_()
    opt = torch.optim.SGD([gate], lr=0.01)
    mesh = NS(get_group=lambda: dist.group.WORLD)
    context = NS(ep_enabled=False, tp=1, get_optional_mesh=lambda name: mesh)
    Inkling2Mini._register_optimizer_hooks(opt, [model], context)
    assert len(opt._optimizer_step_pre_hooks) == int(not frozen)
    calls = []
    opt.register_step_post_hook(lambda *_: calls.append(moe.expert_bias_E.clone()))
    schedule = NS(get_metrics=dict, step=Mock())
    optim = NS(
        optimizers=opt,
        lr_schedulers=schedule,
        parallelism_context=context,
        ema=None,
        gradient_clipper=NS(clip_grad_norm_=lambda *a, **kw: torch.nn.utils.clip_grad_norm_([gate], 1.0)),
        config=NS(max_norm=1.0),
        parameters=[gate],
        _is_first_step_call=True,
    )
    engine = NS(
        optim=optim, device=torch.device("cpu"), num_completed_steps=0, checkpointer=NS(maybe_wait_for_staging=Mock())
    )
    batches = []
    for n in (3, 2) if not rank else (1, 0):
        x = torch.zeros(4, shape.dim)
        x[:n, rank] = 1
        x[n:, 3] = 1
        mask = torch.arange(4) >= n
        batches.append(
            NS(x=x, padding_mask=mask, routing_token_counts=(~mask).sum().view(1), loss_token_counts=min(1, n))
        )

    def forward_backward(microbatch_groups, global_loss_token_counts, global_routing_token_counts):
        assert global_loss_token_counts.item() == 3 and global_routing_token_counts.tolist() == [6]
        loss = 0
        for (batch,) in microbatch_groups:
            moe.router(batch.x, moe.expert_bias_E, padding_mask_T=batch.padding_mask)
            term = gate.square().sum() * batch.loss_token_counts / global_loss_token_counts
            term.backward()
            loss += term.detach()
        assert moe.router.tokens_per_expert_E.tolist() == ([0, 1, 0, 0] if rank else [5, 0, 0, 0])
        engine.loss = loss if not fail or rank else torch.tensor(float("nan"))
        return NS(loss=loss, num_flops=0)

    before = gate.detach().clone()
    if bad_norm is not None:
        clip = optim.gradient_clipper.clip_grad_norm_

        def clip_one_bad_rank(*args, **kwargs):
            norm = clip(*args, **kwargs)
            assert torch.isfinite(norm) and torch.isfinite(engine.loss)
            return norm.new_tensor(bad_norm) if rank == 0 else norm

        optim.gradient_clipper.clip_grad_norm_ = clip_one_bad_rank
        optim.ema = Mock()

    engine.forward_backward = forward_backward
    update = NS(
        step=0,
        gas=2,
        rank_inputs=(5, 1),
        rank_losses=(2, 1),
        global_loss_tokens=3,
        global_input_tokens=6,
        physical_slots=8,
        per_stream={"s": None},
    )
    dl = NS(
        group=Group(),
        prepare_step=lambda: update,
        weighted=False,
        pending=NS(rows=[]),
        planner=NS(refs=[]),
        balanced_records=False,
        commit=Mock(),
    )
    flush = Mock()
    trainer = NS(
        engine=engine,
        dataloader=dl,
        metrics_processor=NS(should_log=lambda _: False, step_last_log=-1, flush=flush),
        _local_num_flops_since_last_log=0,
    )
    with patch.object(grain, "record", return_value=None):
        if fail or bad_norm is not None:
            with pytest.raises(ValueError, match="RuntimeError: Nonfinite loss or gradient norm"):
                grain.update(trainer, grain.dense_step, iter(batches))
            torch.testing.assert_close(gate, before, rtol=0, atol=0)
            if optim.ema is not None:
                optim.ema.step.assert_not_called()
            assert not moe.expert_bias_E.any()
            with pytest.raises(RuntimeError, match="cannot reuse failed attempt"):
                grain.update(trainer, grain.dense_step, iter(batches))
            dl.commit.assert_not_called()
            schedule.step.assert_not_called()
            assert not calls and engine.num_completed_steps == 0 and trainer.grain_failed
            flush.assert_called_once_with()
            return
        grain.update(trainer, grain.dense_step, iter(batches))
    dl.commit.assert_called_once_with(0)
    flush.assert_called_once_with()
    schedule.step.assert_called_once()
    assert len(calls) == engine.num_completed_steps == 1
    expected = torch.zeros(4) if frozen else torch.tensor([-0.0015, 0.0005, 0.0005, 0.0005])
    torch.testing.assert_close(calls[0], expected)
    if not frozen:
        assert not moe.router.tokens_per_expert_E.any()
