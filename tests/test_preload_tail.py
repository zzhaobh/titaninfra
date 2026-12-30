"""Exercise finite quota agreement and the pinned Trainer's empty-rank scalar path."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from titaninfra.engine._preload_tail import _maximum, train_quota_step, verify_preload_plan
from titaninfra.engine.train_step import OfflineTrainer


def _quota(counts=(2,), dp=2, rank=0):
    rows = tuple(NS(loss_tokens=n) for n in (1, 1, 1, 1, *counts))
    plan = NS(steps=2, rows=rows, global_batch_size=4, padding_rows=4 - len(counts), digest="d" * 64)
    return NS(quota_plan=plan, local_bs=1, dp_world_size=dp, dp_rank=rank, config=NS(gas=4 // dp))


def _batch(valid, *, real=False):
    labels = torch.tensor([1, 0] if valid else [-100, -100])
    return NS(
        labels=labels, loss_token_counts=labels.ne(-100).sum(),
        routing_token_counts=torch.tensor([2 if valid or real else 0]),
    )


def _distributed_tail(rank, store):
    """The last of five rows is alone on rank 0. Both ranks see a final empty wave."""
    from torch.distributed.device_mesh import init_device_mesh

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
        context = NS(
            dp_enabled=True,
            dp_cp_enabled=True,
            pp_enabled=False,
            get_mesh=lambda name: mesh,
            get_optional_mesh=lambda name: mesh if name in {"dp", "loss"} else None,
        )
        _check_distributed_plan(rank)
        for full in (False, True):
            _check_loss_and_gradient(rank, context, full)
    finally:
        dist.destroy_process_group()


def _check_distributed_plan(rank):
    trainer = NS(
        dataloader=_quota(rank=rank), config=NS(training=NS(steps=2)), engine=NS(device=torch.device("cpu")),
        gradient_accumulation_steps=2, num_pp_microbatches=1,
    )
    verify_preload_plan(trainer)
    for drift in ("digest", "horizon", "layout", "missing"):
        loader = trainer.dataloader = _quota(rank=rank)
        if rank:
            if drift == "digest":
                loader.quota_plan.digest = "e" * 64
            elif drift == "horizon":
                loader.quota_plan.steps += 1
            elif drift == "layout":
                loader.local_bs = 2
            else:
                loader.quota_plan = None
        with pytest.raises(ValueError, match="quota plan"):
            verify_preload_plan(trainer)


def _check_loss_and_gradient(rank, context, full):
    # An internal update can also have an entirely unsupervised rank
    # despite every slot carrying real inputs and no padding at all.
    logits = torch.tensor([[1.0, -1.0], [0.2, 0.7]], requires_grad=True)
    reference = logits.detach().clone().requires_grad_()
    expected = torch.nn.functional.cross_entropy(reference, torch.tensor([1, 0]))
    expected.backward()
    engine = NS(
        num_completed_steps=0 if full else 1,
        pp_has_last_stage=True,
        parallelism_context=context,
        device=torch.device("cpu"),
        ntokens_seen=0,
        optim=NS(lr_schedulers=NS(get_metrics=lambda: {"lr": 0.1})),
    )

    def forward_backward(*, microbatch_groups, global_loss_token_counts, global_routing_token_counts):
        assert len(microbatch_groups) == 2
        assert int(global_loss_token_counts) == 2 and global_routing_token_counts.tolist() == [8 if full else 2]
        total = 0
        for (batch,) in microbatch_groups:
            numerator = torch.nn.functional.cross_entropy(logits, batch.labels, reduction="sum")
            main = numerator / global_loss_token_counts
            main.backward()
            total += main.detach()
        # MTP keeps a different total for clipping. Report the returned main objective only.
        engine.loss = total + 5
        return NS(loss=total, loss_metrics=[[{}], [{}]], num_flops=1)

    def optim_step():
        if rank == 1:
            assert torch.count_nonzero(logits.grad) == 0
        dist.all_reduce(logits.grad)
        with torch.no_grad():
            logits.add_(logits.grad, alpha=-0.1)
        engine.num_completed_steps += 1
        return logits.grad.norm()

    engine.forward_backward = forward_backward
    engine.optim_step = optim_step
    logged = Mock()
    processor = NS(
        step_last_log=engine.num_completed_steps, should_log=lambda step: True,
        reset=Mock(), flush=Mock(), log_async=logged,
    )
    trainer = object.__new__(OfflineTrainer)
    trainer.engine = engine
    trainer.metrics_processor = processor
    trainer.dataloader = _quota(rank=rank)
    if full:
        plan = trainer.dataloader.quota_plan
        plan.rows = tuple(NS(loss_tokens=n) for n in (2, 0, 0, 0, 1, 1, 1, 1))
        plan.padding_rows = 0
    trainer.gradient_accumulation_steps = 2
    trainer.num_pp_microbatches = 1
    trainer.train_step(iter([_batch(rank == 0, real=full), _batch(False, real=full)]))
    logged.assert_called_once()
    step, average, maximum, norm = logged.call_args.args
    assert step == engine.num_completed_steps == (1 if full else 2)
    torch.testing.assert_close(average, expected.detach())
    torch.testing.assert_close(maximum, expected.detach())
    torch.testing.assert_close(norm, reference.grad.norm())
    torch.testing.assert_close(logits, reference - 0.1 * reference.grad)
    assert int(logged.call_args.kwargs["trace_scalars"]["global_valid_tokens"]) == 2
    assert processor.log_async is logged and engine.forward_backward is forward_backward


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires two CPU ranks")
def test_real_trainer_empty_rank_keeps_loss_gradient_and_update(tmp_path):
    mp.spawn(_distributed_tail, args=((tmp_path / "store").as_uri(),), nprocs=2)


def _distributed_cp(rank, store):
    from torch.distributed.device_mesh import init_device_mesh

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=4, timeout=timedelta(seconds=60))
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "cp"))
        loss_mesh = mesh["dp", "cp"]._flatten("loss_mesh")
        # Both CP shards share the unsplit DP denominator. Only rank 0's
        # DP replica is supervised. The sum 1+2 must survive the maximum.
        dp_rank = rank // 2
        loss = torch.tensor([1.0, 2.0, 0.0, 0.0][rank])
        maximum = _maximum(
            loss, 4 if not dp_rank else 0, torch.tensor(4), (4, 0), dp_rank, loss_mesh, cp_mesh=mesh["cp"]
        )
        assert maximum.item() == 3
        # A cancellation across the two empty CP shards must not hide an error.
        corrupt = torch.tensor([1.0, 2.0, 1.0, -1.0][rank])
        with pytest.raises(RuntimeError, match="quota"):
            _maximum(
                corrupt, 4 if not dp_rank else 0, torch.tensor(4), (4, 0), dp_rank, loss_mesh, cp_mesh=mesh["cp"]
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires four CPU ranks")
def test_cp_shards_restore_complete_dp_means_before_max(tmp_path):
    mp.spawn(_distributed_cp, args=((tmp_path / "cp-store").as_uri(),), nprocs=4)


@pytest.mark.parametrize(
    ("loss", "local", "total"),
    [(float("nan"), 2, 2), (float("inf"), 2, 2), (float("nan"), 0, 2), (1.0, 0, 2), (0.5, 1, 2), (0.5, 2, 3)],
)
def test_bad_local_loss_or_counts_are_never_silently_removed(loss, local, total):
    with pytest.raises(RuntimeError, match="quota loss"):
        _maximum(torch.tensor(loss), local, torch.tensor(total), (2, 0), 0 if local else 1, None)


def test_instance_methods_return_to_their_original_owner_even_on_failure():
    class Engine:
        num_completed_steps = 1
        pp_has_last_stage = True

        def forward_backward(self):
            pass

    engine = Engine()
    existing_logger = Mock()
    trainer = NS(engine=engine, dataloader=_quota(), metrics_processor=NS(log_async=existing_logger))

    def fail(_):
        assert "forward_backward" in vars(engine)
        assert trainer.metrics_processor.log_async is not existing_logger
        raise RuntimeError("injected")

    with pytest.raises(RuntimeError, match="injected"):
        train_quota_step(trainer, fail, iter([]))
    assert "forward_backward" not in vars(engine)
    assert trainer.metrics_processor.log_async is existing_logger


@pytest.mark.parametrize("counts", [(1, 1, 2), (2, 0, 0, 1)])
def test_targets_on_every_rank_leave_the_step_untouched(counts):
    trainer = NS(dataloader=_quota(counts), engine=NS(num_completed_steps=1, pp_has_last_stage=True))
    step = Mock()
    iterator = iter([])
    train_quota_step(trainer, step, iterator)
    step.assert_called_once_with(iterator)


def test_earlier_pipeline_stage_does_not_reduce_the_loss_sentinel():
    trainer = NS(dataloader=_quota(), engine=NS(num_completed_steps=1, pp_has_last_stage=False))
    step = Mock()
    iterator = iter([])
    train_quota_step(trainer, step, iterator)
    step.assert_called_once_with(iterator)


def test_globally_unsupervised_tail_fails_before_optimizer():
    trainer = NS(dataloader=_quota((0,)), engine=NS(num_completed_steps=1, pp_has_last_stage=True))
    step = Mock()
    with pytest.raises(ValueError, match="no supervised tokens"):
        train_quota_step(trainer, step, iter([]))
    step.assert_not_called()


@pytest.mark.parametrize("rows,empty_start,expected", [(4, 0, "step 1"), (5, 4, "tail")])
def test_planner_rejects_an_update_without_supervision_before_any_training(
    tmp_path, monkeypatch, rows, empty_start, expected,
):
    from tests.test_preload_quota import Text, options, stream
    from titaninfra.data import preload_quota

    source = stream(tmp_path / "text.jsonl", ["abc"] * rows, choose=rows)
    encode = preload_quota.process_window

    def masked(*args, **kwargs):
        results = encode(*args, **kwargs)
        for result in results:
            if result.occurrence.index >= empty_start:
                result.document[:] = [(token, -100) for token, _ in result.document]
        return results

    monkeypatch.setattr(preload_quota, "process_window", masked)
    with pytest.raises(ValueError, match=f"finite preload {expected} has no supervised tokens"):
        preload_quota.build_quota_plan([source], Text(), None, **options(global_batch_size=4))
