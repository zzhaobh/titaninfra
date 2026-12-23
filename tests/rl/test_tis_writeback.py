import asyncio
import json
import math
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from torchtitan.components.loss import ChunkedLossWrapper

from titaninfra.rl import MonarchConfig, TISConfig
from titaninfra.rl.services.old_policy import OldPolicyMixin, run_tis_correction_writeback
from titaninfra.rl.services.trainer import TrainerService, TrainerStateError


@dataclass(frozen=True, slots=True)
class Batch:
    microbatch_groups: list
    global_loss_token_counts: torch.Tensor
    global_routing_token_counts: torch.Tensor


def packed():
    return SimpleNamespace(
        positions=torch.tensor([0, 1, 2, 0, 1, 0]),
        padding_mask=torch.tensor([False] * 5 + [True]),
        loss_mask=torch.tensor([False, True, True, False, True, False]),
        loss_token_counts=torch.tensor([3]),
        advantages=torch.tensor([0.0, 2.0, 2.0, 0.0, -1.0, 0.0]),
        generator_logprobs=torch.full((6,), -3.0),
    )


def old(ratios=(4.0, 0.25, 3.0)):
    result = torch.full((6,), -3.0)
    result[[1, 2, 4]] += torch.tensor(ratios).log()
    return result


def correct(cfg, values):
    mb = packed()
    engine = SimpleNamespace(
        forward_old_logprobs=lambda **kw: [[values]],
        parallelism_context=SimpleNamespace(dp_enabled=False),
        device="cpu",
    )
    batch = Batch([[[mb]]], torch.tensor([3]), torch.tensor([5]))
    updated, metrics = run_tis_correction_writeback(engine, [[mb]], batch, cfg)
    json.dumps(metrics, allow_nan=False)
    return mb, batch, updated, metrics


@pytest.mark.parametrize("mode", ["none", "geometric"])
def test_nonfinite_behavior_stays_masked_after_replacement(mode):
    mb = packed()
    mb.generator_logprobs[2] = float("nan")
    mb.loss_token_counts = counts = torch.tensor([2])
    batch = Batch([[[mb]]], counts.clone(), torch.tensor([5]))
    values = old((1.0, 0.25, 3.0))
    engine = SimpleNamespace(
        forward_old_logprobs=lambda **kw: [[values]],
        parallelism_context=SimpleNamespace(dp_enabled=False),
    )
    cfg = TISConfig(sequence_mask=mode, replace_denominator=True)
    updated, metrics = run_tis_correction_writeback(engine, [[mb]], batch, cfg)
    assert torch.equal(mb.generator_logprobs, values)
    assert metrics["correction/tis_mean_weight"] == pytest.approx(1.5)
    assert metrics["correction/tis_clip_fraction"] == 0.5
    assert metrics["correction/old_policy_logprob_abs_diff_mean"] == pytest.approx(math.log(3) / 2)
    if mode == "none":
        assert updated is batch and mb.loss_token_counts is counts
        assert mb.loss_mask.tolist() == [False, True, False, False, True, False]
        assert mb.advantages.tolist() == [0, 2, 0, 0, -2, 0]
        assert metrics["correction/ess_fraction"] == pytest.approx(0.9)
    else:
        assert mb.loss_mask.tolist() == [False, True, False, False, False, False]
        assert mb.advantages.tolist() == [0, 2, 0, 0, 0, 0]
        assert metrics["correction/ess_fraction"] == 0.5
    assert updated.global_loss_token_counts.tolist() == mb.loss_token_counts.tolist() == [mb.loss_mask.sum().item()]


def test_token_mask_before_cap():
    cfg = TISConfig(mask_low=0.5, mask_high=2.0, cap=1.25, replace_denominator=False)
    mb, batch, updated, metrics = correct(cfg, old((0.25, 1.5, 4.0)))
    assert mb.loss_mask.tolist() == [False, False, True, False, False, False]
    assert mb.advantages.tolist() == [0, 0, 2.5, 0, 0, 0]
    assert mb.generator_logprobs.tolist() == [-3.0] * 6
    assert batch.global_loss_token_counts.item() == 3
    assert updated.global_loss_token_counts.item() == mb.loss_token_counts.item() == 1
    assert metrics["correction/tis_masked_fraction"] == pytest.approx(2 / 3)
    assert metrics["correction/tis_clip_fraction"] == pytest.approx(2 / 3)
    assert metrics["correction/tis_mean_weight"] == pytest.approx(1.25 / 3)
    assert metrics["correction/ess_fraction"] == pytest.approx(1 / 3)


def test_token_mask_all_rejected():
    with pytest.raises(TrainerStateError, match="zero global loss tokens"):
        correct(TISConfig(mask_low=0.5, mask_high=2.0), old())


def test_token_mask_default_off():
    a, _, _, metrics = correct(TISConfig(), old())
    b, batch, updated, explicit = correct(TISConfig(mask_low=None, mask_high=None), old())
    assert batch is updated and metrics == explicit
    assert "correction/tis_masked_fraction" not in explicit
    for name in ("advantages", "loss_mask", "generator_logprobs", "loss_token_counts"):
        assert torch.equal(getattr(a, name).view(torch.uint8), getattr(b, name).view(torch.uint8))


def test_joint_mask_local_empty_single_reduce(monkeypatch):
    mb = packed()
    mb.generator_logprobs[4] = float("nan")
    routes = mb.routed_experts = torch.arange(6)
    group = object()
    mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: group)
    engine = SimpleNamespace(
        device="cpu",
        parallelism_context=SimpleNamespace(get_optional_mesh=lambda name: mesh),
        forward_old_logprobs=Mock(return_value=[[old((9.0, 1.0, 1.0))]]),
    )
    batch = Batch([[[mb]]], torch.tensor([5]), torch.tensor([10]))
    reduce = Mock(side_effect=lambda counts, **kw: counts.add_(2))
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    cfg = TISConfig(mask_low=0.5, mask_high=2.0, sequence_mask="geometric")
    updated, metrics = run_tis_correction_writeback(engine, [[mb]], batch, cfg)
    assert reduce.call_count == 1
    assert reduce.call_args.kwargs == {"op": torch.distributed.ReduceOp.SUM, "group": group}
    assert updated.global_loss_token_counts.item() == 2 and mb.loss_token_counts.item() == 0
    assert mb.routed_experts is routes and updated.global_routing_token_counts is batch.global_routing_token_counts
    assert metrics["correction/tis_masked_fraction"] == 0.5
    assert metrics["correction/seq_rejected_fraction"] == 1.0


def test_geometric():
    mb, batch, updated, metrics = correct(TISConfig(sequence_mask="geometric"), old())
    assert updated.global_loss_token_counts.tolist() == [2]
    assert batch.global_loss_token_counts.tolist() == [3]
    assert mb.loss_token_counts.tolist() == [2]
    assert mb.loss_mask.tolist() == [False, True, True, False, False, False]
    torch.testing.assert_close(mb.advantages, torch.tensor([0.0, 4.0, 0.5, 0.0, 0.0, 0.0]))
    assert torch.equal(mb.generator_logprobs, old())
    assert metrics["correction/seq_rejected_fraction"] == 0.5
    assert metrics["correction/tis_clip_fraction"] == pytest.approx(2 / 3)
    assert metrics["correction/tis_mean_weight"] == pytest.approx(4.25 / 3)
    assert metrics["correction/old_policy_logprob_abs_diff_mean"] == pytest.approx(math.log(48) / 3)
    assert metrics["correction/ess_fraction"] == pytest.approx(2.25**2 / (3 * 4.0625))


def test_ablation(monkeypatch):
    monkeypatch.setattr(torch.distributed, "all_reduce", Mock(side_effect=AssertionError))
    mb, batch, updated, _ = correct(TISConfig(replace_denominator=False), old())
    assert updated is batch
    assert mb.generator_logprobs.tolist() == [-3.0] * 6
    torch.testing.assert_close(mb.advantages, torch.tensor([0.0, 4.0, 0.5, 0.0, -2.0, 0.0]))


@pytest.mark.parametrize(
    "values,match",
    [(old((4.0, 4.0, 4.0)), "zero"), (torch.zeros(5), "shape"), (torch.full((6,), float("nan")), "finite")],
)
def test_fail_closed(values, match):
    with pytest.raises(TrainerStateError, match=match):
        correct(TISConfig(sequence_mask="geometric"), values)


@pytest.mark.parametrize("rank,enabled", [(0, False), (0, True), (1, True)])
def test_train_local_column(rank, enabled, monkeypatch):
    calls = []
    group = object()
    mesh = SimpleNamespace(get_group=lambda: group, get_local_rank=lambda: rank, size=lambda: 2)
    local = packed()
    row = [Mock(), Mock()]
    row[rank].preprocess_images.return_value = local
    batch = Batch([[row]], torch.tensor([6]), torch.tensor([10]))

    def reduce(count, *, op, group):
        assert group is mesh.get_group() and op == torch.distributed.ReduceOp.SUM
        assert count.dtype == torch.int64 and count.tolist() == [2 - rank]
        count.add_(1 + rank)
        calls.append("reduce")

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)

    class Engine:
        device = "cpu"
        num_completed_steps = 0
        parallelism_context = SimpleNamespace(get_optional_mesh=lambda name: mesh if name == "dp" else None)

        def forward_old_logprobs(self, *, microbatch_groups, **kwargs):
            assert microbatch_groups[0][0] is local
            self.seen = microbatch_groups
            calls.append("old")
            return [[old() if rank == 0 else old((3.0, 3.0, 0.25))]]

        def forward_backward(self, *, microbatch_groups, global_loss_token_counts, **kwargs):
            assert microbatch_groups[0][0] is local
            if enabled:
                assert microbatch_groups is self.seen
                assert local.loss_token_counts.tolist() == [2 - rank]
                assert global_loss_token_counts.tolist() == [3]
            else:
                assert global_loss_token_counts is batch.global_loss_token_counts
            calls.append("train")

        def optim_step(self):
            calls.append("step")
            self.num_completed_steps += 1
            return 1.0

    algo = SimpleNamespace(
        name="grpo", num_prompts_per_step=1, tis=TISConfig(sequence_mask="upper_only") if enabled else None
    )
    from titaninfra.config.diagnostics import DiagnosticsConfig

    service = TrainerService(
        SimpleNamespace(
            algorithm=algo,
            mtp=None,
            generator=SimpleNamespace(inkling2_dspark=None),
            resources=MonarchConfig(trainer_gpus=2, generator_gpus=1, rollout_workers=1, max_concurrent_rollouts=2),
            diagnostics=DiagnosticsConfig(),
            # TIS must keep its original local column even with single-document packing.
            max_num_documents=1 if enabled else None,
            balance_packed_rows=False,
            model=SimpleNamespace(dp_replicate=2, dp_shard=1),
        ),
        "unused",
        group_bridge=lambda g, a: g,
    )
    service._initialized = True
    service._engine = Engine()
    service._batcher = SimpleNamespace(
        add_training_samples=lambda **kw: (batch, True), maybe_release_oldest_batch=AsyncMock()
    )
    result = asyncio.run(service.train_with_metrics([object()], 0))
    assert calls == (["old", "reduce", "train", "step"] if enabled else ["train", "step"])
    assert ("correction/tis_mean_weight" in result.metrics) == enabled
    row[1 - rank].preprocess_images.assert_not_called()


def test_chunked_parity():
    wrapper = ChunkedLossWrapper(ChunkedLossWrapper.Config(num_chunks=2))
    wrapper.set_lm_head(torch.nn.Linear(3, 5))
    inputs = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 10
    labels = torch.tensor([1, 2, 3, 0, 4, -100])

    class Engine(OldPolicyMixin):
        device = "cpu"
        parallelism_context = SimpleNamespace(activate_spmd=nullcontext)
        loss_fn = wrapper
        model_parts = [torch.nn.Identity()]
        ntokens_seen = 7
        _forward_backward_num_flops = 11

        def _preprocess_microbatch_groups(self, groups, **kwargs):
            assert not torch.is_grad_enabled()
            self.ntokens_seen += 6
            self._forward_backward_num_flops += 9
            return [(inputs, labels, {}, {})]

    engine = Engine()
    actual = engine.forward_old_logprobs(microbatch_groups=[[packed()]], global_routing_token_counts=torch.tensor([5]))[
        0
    ][0]
    assert (engine.ntokens_seen, engine._forward_backward_num_flops) == (7, 11)
    assert not actual.requires_grad and actual[-1] == 0
    expected = []

    def reference(logits, target, counts):
        assert torch.is_grad_enabled()
        lp = -torch.nn.functional.cross_entropy(logits.float(), target, reduction="none")
        expected.append(lp.detach())
        return -lp.sum(), {}

    wrapper.loss_fn = reference
    loss, _ = wrapper(inputs.requires_grad_(), labels, torch.ones(1, dtype=torch.long))
    loss.backward()
    assert torch.equal(actual, torch.cat(expected))


def test_old_policy_restores_wrapped_observer():
    wrapper = ChunkedLossWrapper(ChunkedLossWrapper.Config(num_chunks=2))
    wrapper.set_lm_head(torch.nn.Linear(3, 5))
    observer = Mock(side_effect=AssertionError("observer must not run during old-policy pre-pass"))
    wrapper.loss_fn = observer
    inputs = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 10
    labels = torch.tensor([1, 2, 3, 0, 4, -100])

    class Engine(OldPolicyMixin):
        device = "cpu"
        parallelism_context = SimpleNamespace(activate_spmd=nullcontext)
        loss_fn = wrapper
        model_parts = [torch.nn.Identity()]
        ntokens_seen = 0
        _forward_backward_num_flops = 0

        def _preprocess_microbatch_groups(self, groups, **kwargs):
            return [(inputs, labels, {}, {})]

    actual = Engine().forward_old_logprobs(
        microbatch_groups=[[packed()]], global_routing_token_counts=torch.tensor([5])
    )[0][0]
    assert wrapper.loss_fn is observer
    observer.assert_not_called()
    assert actual.shape == (6,) and torch.isfinite(actual).all()


@pytest.mark.parametrize("shape", [(), (1,)])
def test_recount_keeps_the_batch_shape_across_scalar_and_singleton_leaves(shape):
    from titaninfra.rl.services.old_policy import _recount

    a, b = packed(), packed()
    b.loss_token_counts = torch.tensor(2)
    batch = Batch([[[a]], [[b]]], torch.tensor(9).reshape(shape), torch.tensor([10]))
    engine = SimpleNamespace(parallelism_context=SimpleNamespace(dp_enabled=False))
    result = _recount(engine, [[a], [b]], batch)
    assert result.global_loss_token_counts.shape == shape
    assert result.global_loss_token_counts.item() == 5
    assert batch.global_loss_token_counts.item() == 9
    assert result.global_routing_token_counts is batch.global_routing_token_counts
