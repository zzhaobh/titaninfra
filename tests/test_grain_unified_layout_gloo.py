"""Real Grain, TorchTitan mesh and CP sharding with a CPU reference objective.

The objective checks loader and engine accounting. It does not certify decoder
pipeline execution, accelerator collectives or optimizer sharding.
"""

from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from tests.test_grain_loader import config
from tests.test_mtp_loader_targets import _stream

# Five unequal rows contribute 24 supervised tokens per update. The extra
# row belongs only to a full validation pass, whose last DP stripe is short.
_ROWS = ("abcdef", "ghijkl", "mnopqr", "stuvwx", "yzABC", "DEFGHI", "JKLMNO", "PQRSTU", "VWXYZa", "bcdef", "xyz")
_SIZE = 8


def _bind(cfg, context=None):
    dp = 1 if context is None else context.dp_replicate * context.dp_shard
    rank = context.get_mesh("dp").get_local_rank() if dp > 1 else 0
    return closing(
        cfg.build(
            dp_world_size=dp,
            dp_rank=rank,
            parallelism_context=context,
            tokenizer=None,
            max_context_length=_SIZE,
            num_tokens_per_microbatch=_SIZE,
        )
    )


def _ce(scale, tokens, labels):
    logits = tokens[:, None].double() * scale * torch.arange(7, dtype=torch.float64) / 200
    targets = labels.remainder(7).masked_fill(labels == -100, -100)
    return F.cross_entropy(logits, targets, reduction="sum")


def _reference(scale, rows):
    x = torch.tensor([ord(c) for row in rows for c in row[:-1]])
    y = torch.tensor([ord(c) for row in rows for c in row[1:]])
    return _ce(scale, x, y) / len(y)


def _shard(ctx, data):
    from torchtitan.distributed.context_parallel import shard_tensors
    from torchtitan.models.common.decoder_sharding import decoder_input_sharding

    full = {k: data[k] for k in ("input", "labels", "positions", "padding_mask")}
    if ctx.cp == 1:
        return full
    with ctx.activate_spmd():
        shard = shard_tensors(full.copy(), input_shardings=decoder_input_sharding(), permutation=None)
    cp = ctx.get_mesh("cp").get_group()
    for key, expected in full.items():
        actual = shard[key].contiguous()
        parts = [torch.empty_like(actual) for _ in range(ctx.cp)]
        dist.all_gather(parts, actual, group=cp)
        torch.testing.assert_close(torch.cat(parts), expected, rtol=0, atol=0)
    return shard


def _update(ctx, dl):
    from titaninfra.engine import grain

    dp = ctx.dp_replicate * ctx.dp_shard
    stage = ctx.get_mesh("pp").get_local_rank() if ctx.pp > 1 else 0
    last = stage == ctx.pp - 1
    scale = torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float64))
    optim = torch.optim.SGD([scale], lr=0.2)
    metrics = Mock(scalars_enabled=True, data_loading_times=[], step_last_log=0, _pending=None)
    metrics.should_log.return_value = True
    scheduler = Mock()
    scheduler.get_metrics.return_value = {}
    engine = NS(
        num_completed_steps=0,
        device=torch.device("cpu"),
        checkpointer=NS(load_only=True),
        pp_has_last_stage=last,
        optim=NS(
            optimizers=optim,
            lr_schedulers=scheduler,
            ema=None,
            _is_first_step_call=False,
            gradient_clipper=NS(clip_grad_norm_=lambda *a, **k: scale.grad.norm()),
            parameters=[scale],
            config=NS(max_norm=1.0),
            parallelism_context=ctx,
        ),
    )
    trainer = NS(engine=engine, dataloader=dl, metrics_processor=metrics)
    before = dl.state_dict()
    update = dl.prepare_step()
    assert update.global_input_tokens == update.global_loss_tokens == 24
    assert update.physical_slots == update.gas * dp * _SIZE
    assert update.dummy_slots == (update.gas * dp - 5) * _SIZE
    assert update.gas % dl.pipeline_width == 0 and update.gas >= 2
    assert dl.state_dict() == before

    def forward_backward(*, microbatch_groups, global_loss_token_counts, global_routing_token_counts):
        assert len(microbatch_groups) == trainer.gradient_accumulation_steps == update.gas // dl.pipeline_width
        assert all(len(group) == dl.pipeline_width for group in microbatch_groups)
        assert int(global_loss_token_counts) == int(global_routing_token_counts) == 24
        # Reassemble both the inputs and shifted targets before slicing by CP.
        seen = []
        value = scale.new_zeros(())
        for group in microbatch_groups:
            for b in group:
                seen.append((b.input.tolist(), b.labels.tolist(), b.positions.tolist(), b.padding_mask.tolist()))
                part = _shard(ctx, b.as_input_dict())
                value = value + _ce(scale, part["input"], part["labels"]) / global_loss_token_counts
        all_seen = dl.group.collect(lambda: (dl.dp_rank, seen))
        assert all(peer == seen for owner, peer in all_seen if owner == dl.dp_rank)
        rows = [row for rank in dl.producers for row in all_seen[rank][1] if not all(row[3])]
        pair = sorted(([ord(c) for c in s[:-1]], [ord(c) for c in s[1:]]) for s in _ROWS[:5])
        assert sorted((x[: mask.count(False)], y[: mask.count(False)]) for x, y, _, mask in rows) == pair
        # Every model peer computes the same reference objective on its own
        # loss group. Only the final stage reports the result to Grain.
        value.backward()
        mesh = ctx.get_optional_mesh("loss")
        if mesh is not None:
            dist.all_reduce(scale.grad, group=mesh.get_group())
        engine.loss = value.detach()
        return NS(loss=engine.loss if last else None, num_flops=1)

    engine.forward_backward = forward_backward
    # Group.leader broadcasts the writer's return value to every process.
    with patch.object(grain, "record", return_value=None):
        grain.update(trainer, grain.dense_step, iter(dl))
    reference = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    expected = _reference(reference, _ROWS[:5])
    expected.backward()
    torch.testing.assert_close(scale.grad, reference.grad)
    torch.testing.assert_close(scale.detach(), reference.detach() - 0.2 * reference.grad)
    assert float(metrics.log_async.call_args.args[1]) == pytest.approx(float(expected.detach()))
    scheduler.step.assert_called_once()
    assert engine.num_completed_steps == dl.index == 1
    return dl.state_dict()


def _validate(ctx, cfg, rank):
    from titaninfra.engine.grain import DenseValidator

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float64))

        def preprocess_inputs(self, batch, **kwargs):
            # DenseValidator already entered the native SPMD context.
            if ctx.cp > 1:
                from torchtitan.distributed.context_parallel import shard_tensors
                from torchtitan.models.common.decoder_sharding import decoder_input_sharding

                batch = shard_tensors(batch, input_shardings=decoder_input_sharding(), permutation=None)
            return batch["input"], batch["labels"], {}, {}

        def forward(self, inputs):
            return inputs

    model = Model()
    metrics = Mock(scalars_enabled=True)
    validator = NS(
        dl_config=cfg.for_validation(-1),
        dp_world_size=ctx.dp_replicate * ctx.dp_shard,
        dp_rank=rank,
        tokenizer=None,
        seq_len=_SIZE,
        num_tokens_per_microbatch=_SIZE,
        vision_processor=None,
        metrics_processor=metrics,
        parallelism_context=ctx,
        parallelism=None,
        loss_fn=lambda x, y: (_ce(model.scale, x, y), {}),
        config=NS(steps=-1),
    )
    DenseValidator.validate(validator, [model], step=1)
    assert model.training
    result = metrics.log_validation.call_args.kwargs
    assert result["loss"] == pytest.approx(float(_reference(model.scale.detach(), _ROWS)))
    assert result["extra_metrics"]["validation_metrics/weight_sum"] == 50


def _worker(rank, uri, cfg, expected, saved):
    from torch.testing._internal.distributed.fake_pg import FakeStore  # noqa: F401
    from torchtitan.distributed.parallelism_context import ParallelismContext

    from tests.conftest import make_test_model_config
    from titaninfra.planning.mesh import resolve_mesh
    from titaninfra.planning.verification import verify_engine_mesh

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
        # Restore the same logical input cursor on each successive mesh.
        for replicate, shard, cp, tp, pp, ep in (
            (1, 2, 2, 1, 1, 1),
            (1, 2, 1, 2, 1, 2),
            (1, 2, 1, 1, 2, 1),
            (1, 1, 1, 2, 2, 1),
            (2, 2, 1, 1, 1, 2),
        ):
            # Resolve the automatic shard independently of the explicit native layout.
            model = make_test_model_config(
                name="qwen3/30B-A3B", dp_replicate=replicate, dp_shard=-1, enable_sequence_parallel=False,
                cp=cp, tp=tp, pp=pp, ep=ep, num_pp_microbatches=pp,
            )
            planned = resolve_mesh(model, None, dist.get_world_size())
            ctx = ParallelismContext(
                dp_replicate=replicate,
                dp_shard=shard,
                cp=cp,
                tp=tp,
                pp=pp,
                ep=ep,
                world_size=4,
                enable_sequence_parallel=False,
            )
            ctx.build_mesh()
            groups = verify_engine_mesh(planned, ctx, rank=rank)
            assert set(groups) == {"dp", "dp_replicate", "dp_shard", "cp", "tp", "pp", "ep", "edp_shard", "loss"}
            if replicate > 1:
                # All four ranks share the same ordered DP group. Membership
                # alone cannot detect a worker bound to its neighbour's rank.
                with pytest.raises(ValueError, match="dp coordinate="):
                    verify_engine_mesh(planned, ctx, rank=rank ^ 1)
            layout = replace(cfg, pp=pp, tp=tp, num_pp_microbatches=pp)
            with _bind(layout, ctx) as dl:
                assert len(dl.producers) == replicate * shard
                assert dl.pipeline_width == pp
                data_rank = dl.dp_rank
                assert _update(ctx, dl) == saved
            if pp == 1:
                _validate(ctx, layout, data_rank)
            with _bind(layout, ctx) as restored:
                restored.load_state_dict(saved)
                actual = restored.prepare_step()
                assert actual.plan_digest == expected.plan_digest
                assert actual.row_hashes == expected.row_hashes
                assert actual.rank_losses[data_rank] == sum(int(b.loss_token_counts) for b in restored.batches)
                it = iter(restored)
                next(it)
                assert restored.state_dict() == saved
                with pytest.raises(ValueError):
                    restored.commit(1)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_shared_inputs_gradient_denominator_validation_and_resize(tmp_path):
    stream = _stream(tmp_path / "rows.parquet", list(_ROWS), "no_pack")
    cfg = config(stream, steps=2, global_batch_size=3, lookahead=32, window=8)
    with _bind(cfg) as reference:
        first = reference.prepare_step()
        it = iter(reference)
        for _ in range(first.gas):
            next(it)
        reference.commit(0)
        saved = reference.state_dict()
        expected = reference.prepare_step()
    torch.multiprocessing.spawn(
        _worker,
        args=((tmp_path / "store").as_uri(), cfg, expected, saved),
        nprocs=4,
        join=True,
    )


def _pipeline_worker(rank, uri, cfg):
    """Send the real first-stage input and last-stage labels through a two-stage schedule."""
    from torch.distributed.pipelining import PipelineStage
    from torch.testing._internal.distributed.fake_pg import FakeStore  # noqa: F401
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.parallelism_context import ParallelismContext
    from torchtitan.distributed.pipeline_parallel import _build_pipeline_schedule

    from titaninfra.data.grain_layout import pipeline_groups

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        ctx = ParallelismContext(
            dp_replicate=1, dp_shard=1, cp=1, tp=1, pp=2, ep=1, world_size=2, enable_sequence_parallel=False
        )
        ctx.build_mesh()
        parallelism = ParallelismConfig(
            pipeline_parallel_schedule="GPipe", pipeline_parallel_degree=2, num_pp_microbatches=2
        )
        with _bind(cfg, ctx) as dl:
            update = dl.prepare_step()
            assert update.global_loss_tokens == 24 and update.gas == 6 and update.dummy_slots == _SIZE
            it = iter(dl)
            groups = pipeline_groups([next(it) for _ in range(update.gas)], dl.pipeline_width)
            assert [len(g) for g in groups] == [2, 2, 2]

            first = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
            last = torch.nn.Linear(1, 7, bias=False, dtype=torch.float64)
            with torch.no_grad():
                first.weight.fill_(0.1)
                last.weight.copy_(torch.arange(7, dtype=torch.float64).reshape(7, 1) / 200)
            module = (first, last)[rank]
            # Let the schedule infer the actual activation edge. Unconditionally
            # detached example tensors suppress the return gradient in PyTorch.
            stage = PipelineStage(
                module,
                rank,
                2,
                torch.device("cpu"),
                group=ctx.get_mesh("pp").get_group(),
            )

            def ce(logits, target):
                return F.cross_entropy(logits, target, reduction="sum") / update.global_loss_tokens, {}

            schedule = _build_pipeline_schedule(
                parallelism=parallelism, num_microbatches=dl.pipeline_width, stages=[stage], loss_fn=ce
            )
            measured = 0.0
            for group in groups:
                if rank == 0:
                    x = torch.cat([b.input for b in group]).double().reshape(-1, 1)
                    schedule.step(x)
                else:
                    y = torch.cat([b.labels for b in group])
                    losses = []
                    schedule.step(target=y.remainder(7).masked_fill(y.eq(-100), -100), losses=losses)
                    assert len(losses) == dl.pipeline_width
                    measured += sum(float(v.detach()) for v in losses)
            expected_tokens = torch.tensor([ord(c) for row in _ROWS[:5] for c in row[:-1]], dtype=torch.float64)
            expected_labels = torch.tensor([ord(c) % 7 for row in _ROWS[:5] for c in row[1:]])
            baseline, _ = ce(last(first(expected_tokens[:, None])), expected_labels)
            (gradient,) = torch.autograd.grad(baseline, module.weight)
            torch.testing.assert_close(module.weight.grad, gradient)
            if rank == 1:
                assert measured == pytest.approx(float(baseline.detach()))
            dl.commit(0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_native_pipeline_first_stage_inputs_last_stage_labels_and_tail(tmp_path):
    stream = _stream(tmp_path / "rows.parquet", list(_ROWS), "no_pack")
    cfg = config(stream, steps=2, global_batch_size=3, pp=2, num_pp_microbatches=2, lookahead=32, window=8)
    torch.multiprocessing.spawn(_pipeline_worker, args=((tmp_path / "pipe").as_uri(), cfg), nprocs=2, join=True)


def _tensor_worker(rank, uri, cfg):
    """Run the same Grain tokens through a sharded MLP and an unpadded dense control."""
    from copy import deepcopy

    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
    from torch.testing._internal.distributed.fake_pg import FakeStore  # noqa: F401
    from torchtitan.distributed.parallelism_context import ParallelismContext

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        ctx = ParallelismContext(
            dp_replicate=1, dp_shard=1, cp=1, tp=2, pp=1, ep=1, world_size=2, enable_sequence_parallel=False
        )
        ctx.build_mesh()
        mesh = dist.init_device_mesh("cpu", (2,), mesh_dim_names=("tp_test",))
        torch.manual_seed(915)
        full = torch.nn.Sequential(
            torch.nn.Linear(1, 8, bias=False, dtype=torch.float64),
            torch.nn.SiLU(),
            torch.nn.Linear(8, 7, bias=False, dtype=torch.float64),
        )
        shard = parallelize_module(deepcopy(full), mesh, {"0": ColwiseParallel(), "2": RowwiseParallel()})
        with _bind(cfg, ctx) as dl:
            assert dl.tp_rank == mesh.get_local_rank() == rank and dl.producers == [0]
            plan = dl.prepare_step()
            assert plan.global_loss_tokens == 24 and plan.gas == 5
            losses = []
            it = iter(dl)
            for _ in range(plan.gas):
                b = next(it)
                logits = shard(b.input.reshape(-1, 1).double() / 100)
                y = b.labels.remainder(7).masked_fill(b.labels.eq(-100), -100)
                loss = F.cross_entropy(logits, y, reduction="sum") / plan.global_loss_tokens
                loss.backward()
                losses.append(loss.detach())
            tokens = torch.tensor([ord(c) for row in _ROWS[:5] for c in row[:-1]], dtype=torch.float64)
            labels = torch.tensor([ord(c) % 7 for row in _ROWS[:5] for c in row[1:]])
            dense_loss = F.cross_entropy(full(tokens[:, None] / 100), labels)
            dense_loss.backward()
            torch.testing.assert_close(sum(losses), dense_loss)
            for index, (real, reference) in enumerate(zip(shard.parameters(), full.parameters(), strict=True)):
                torch.testing.assert_close(real.grad.to_local(), reference.grad.chunk(2, dim=index)[rank])
            for module in (shard, full):
                torch.optim.SGD(module.parameters(), lr=0.2, foreach=False).step()
            for real, reference in zip(shard.parameters(), full.parameters(), strict=True):
                torch.testing.assert_close(real.full_tensor(), reference)
            dl.commit(0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_tensor_parallel_replicated_input_and_sharded_gradients(tmp_path):
    stream = _stream(tmp_path / "rows.parquet", list(_ROWS), "no_pack")
    cfg = config(stream, steps=2, global_batch_size=3, tp=2, lookahead=32, window=8)
    torch.multiprocessing.spawn(_tensor_worker, args=((tmp_path / "tensor").as_uri(), cfg), nprocs=2, join=True)
