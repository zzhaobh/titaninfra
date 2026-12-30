"""Compare the production two-rank draft update to a centralized TorchTitan oracle."""

import time
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn

from titaninfra.config import MTPConfig
from titaninfra.monitoring.mtp_loss import draft_loss_scalar
from titaninfra.rl.diagnostics.draft_loss import DraftLossReference
from titaninfra.rl.inkling2_draft_step import DraftRows, train_draft_step

_TOKENS = (((0, 1, 0, 1), (1, 1, 0)), ((1, 0, 0, 0, 1, 1, 1, 0, 1),))
# Seven of eight eligible anchors in the last microbatch, including both endpoints.
_ANCHORS = ((0, 1, 2), (0, 1), (0, 1, 2, 3, 4, 5, 7))
_SELECTED_COUNTS = [12, 9, 7, 5, 4, 3, 2]
_ELIGIBLE_COUNTS = [13, 10, 7, 5, 4, 3, 2]


class _Decoder(nn.Module):
    block_size = 8
    hidden = 2

    def __init__(self):
        super().__init__()
        self.scores = nn.Parameter(torch.arange(28, dtype=torch.float32).sin().reshape(2, 7, 2))
        self.calls = []

    def forward(self, batch, **weights):
        assert not batch.context_taps.requires_grad
        assert all(not value.requires_grad for value in weights.values())
        self.calls.append(batch.anchor_ids.numel())
        return self.scores[batch.anchor_ids]


def _optimizer(decoder):
    return torch.optim.AdamW(decoder.parameters(), lr=0.002, weight_decay=0.01, foreach=False)


def _oracle(decoder, config, clip, *, rank_zero_empty, counts_expected):
    from torchtitan.components.loss import IGNORE_INDEX
    from torchtitan.models.common.mtp import MTPCrossEntropyLoss

    samples = [tokens for rank in _TOKENS for tokens in rank]
    pairs = [(tokens, index) for tokens, anchors in zip(samples, _ANCHORS, strict=True) for index in anchors]
    if rank_zero_empty:
        pairs = [(samples[-1], i) for i in _ANCHORS[-1]]
    labels = [torch.full((len(pairs),), IGNORE_INDEX)]
    for depth in range(1, 8):
        labels.append(
            torch.tensor([tokens[i + depth] if i + depth < len(tokens) else IGNORE_INDEX for tokens, i in pairs])
        )
    counts = torch.stack([target.ne(IGNORE_INDEX).sum() for target in labels])
    assert counts.tolist() == [0, *counts_expected]
    scores = decoder.scores[torch.tensor([tokens[i] for tokens, i in pairs])]
    predictions = (scores.new_zeros((len(pairs), 2)), *scores.unbind(dim=1))
    objective = MTPCrossEntropyLoss.Config(mtp_scale=config.mtp_scale).build()
    loss, _ = objective(predictions, tuple(labels), counts)
    # Keep a per-depth oracle independent of the production reducer.
    metrics = {
        f"mtp/depth-{depth}/loss/mean": torch.nn.functional.cross_entropy(
            predictions[depth].detach(), labels[depth], ignore_index=IGNORE_INDEX, reduction="sum"
        ) / counts[depth].clamp_min(1)
        for depth in range(1, 8)
    }
    loss.backward()
    unclipped = decoder.scores.grad.detach().clone()
    norm = clip(decoder.parameters(), config.max_grad_norm)
    assert norm.item() > config.max_grad_norm
    return loss, metrics, unclipped, norm


def _worker(rank, rendezvous, probe_pair=False):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        config = MTPConfig(
            raw_model_path="/models/Mini-raw", anchors_per_microbatch=7, anchor_chunk_size=2, max_grad_norm=0.015
        )
        decoder, reference = _Decoder(), _Decoder()
        optimizer, reference_optimizer = _optimizer(decoder), _optimizer(reference)
        audited = _Decoder() if probe_pair else None
        audited_optimizer = _optimizer(audited) if audited is not None else None
        rows = [
            DraftRows(
                torch.tensor(tokens),
                torch.ones(len(tokens), dtype=torch.bool),
                torch.zeros(len(tokens), dtype=torch.long),
                torch.zeros(len(tokens), dtype=torch.long),
                torch.arange(len(tokens)),
                torch.zeros(len(tokens), 4, 2, requires_grad=True),
            )
            for tokens in _TOKENS[rank]
        ]
        shared = {
            "embed_weight": nn.Parameter(torch.ones(2, 2)),
            "embed_norm_weight": nn.Parameter(torch.ones(2)),
            "lm_head_weight": nn.Parameter(torch.ones(2, 2)),
        }
        clip = torch.nn.utils.clip_grad_norm_
        observed_preclip = []

        def observe(parameters, *args, **kwargs):
            parameters = tuple(parameters)
            (parameter,) = parameters
            observed_preclip.append(parameter.grad.detach().clone())
            return clip(parameters, *args, **kwargs)

        def check_probe(local_rows, baseline_metrics, *, empty_ranks, captured_calls):
            audited.calls.clear()
            rng = torch.random.get_rng_state()
            inputs = {key: value.detach().clone() for key, value in shared.items()}
            probe = DraftLossReference()
            metrics = train_draft_step(
                audited, audited_optimizer, local_rows, config=config, group=dist.group.WORLD,
                loss_reference=probe, **shared,
            )
            witness = probe.finish(depths=7, scale=config.mtp_scale, device="cpu")
            assert torch.equal(torch.random.get_rng_state(), rng)
            assert metrics == baseline_metrics
            assert audited.calls == decoder.calls
            assert torch.equal(audited.scores.grad, decoder.scores.grad)
            assert torch.equal(audited.scores, decoder.scores)
            baseline_state = optimizer.state[decoder.scores]
            observed_state = audited_optimizer.state[audited.scores]
            assert baseline_state.keys() == observed_state.keys() == {"step", "exp_avg", "exp_avg_sq"}
            assert all(torch.equal(value, observed_state[key]) for key, value in baseline_state.items())
            assert all(torch.equal(value, shared[key]) and shared[key].grad is None for key, value in inputs.items())
            assert all(row.taps.grad is None for row in rows)
            assert witness["empty_ranks"] == empty_ranks
            assert witness["captured_calls"] == captured_calls
            assert witness["ranks"] == 2
            assert witness["counts"] == [metrics[f"mtp/depth-{depth}/count"] for depth in range(1, 8)]
            scalar = draft_loss_scalar(metrics)
            if empty_ranks == 2:
                assert witness["loss"] is scalar is None
                assert witness["sums"] == [0.0] * 7
            else:
                assert scalar > 0 and witness["loss"] == pytest.approx(scalar, rel=2e-6)

        # The previous non-empty step deliberately leaves real gradients on rank zero.
        # Its next contribution must be zero while both optimizers advance identically.
        for step, (selected_counts, eligible_counts) in enumerate(
            ((_SELECTED_COUNTS, _ELIGIBLE_COUNTS), ([7, 6, 6, 5, 4, 3, 2], [8, 7, 6, 5, 4, 3, 2])), start=1
        ):
            local_rows = [] if step == 2 and rank == 0 else rows
            decoder.calls.clear()
            reference_optimizer.zero_grad(set_to_none=True)
            loss, expected, preclip, norm = _oracle(
                reference, config, clip, rank_zero_empty=step == 2, counts_expected=selected_counts
            )
            reference_optimizer.step()
            observed_preclip.clear()
            with patch.object(torch.nn.utils, "clip_grad_norm_", observe):
                metrics = train_draft_step(
                    decoder, optimizer, local_rows, config=config, group=dist.group.WORLD, **shared
                )
            assert decoder.calls == ([] if not local_rows else [2, 1, 2] if rank == 0 else [2, 2, 2, 1])
            assert metrics["mtp/updated"] == 1
            for index, (selected, eligible) in enumerate(zip(selected_counts, eligible_counts, strict=True), start=1):
                key = f"mtp/depth-{index}"
                assert metrics[f"{key}/count"] == selected
                assert metrics[f"{key}/eligible_count"] == eligible
                assert metrics[f"{key}/loss/mean"] == pytest.approx(expected[f"{key}/loss/mean"].item(), abs=1e-7)
            assert metrics["mtp/loss"] == pytest.approx(loss.item(), abs=1e-7)
            assert metrics["mtp/grad_norm"] == pytest.approx(norm.item(), abs=1e-7)
            assert metrics["mtp/clip_coefficient"] < 1
            (actual_preclip,) = observed_preclip
            torch.testing.assert_close(actual_preclip, preclip)
            torch.testing.assert_close(decoder.scores.grad, reference.scores.grad)
            torch.testing.assert_close(decoder.scores, reference.scores)
            actual_slots, reference_slots = optimizer.state[decoder.scores], reference_optimizer.state[reference.scores]
            assert actual_slots.keys() == reference_slots.keys() == {"step", "exp_avg", "exp_avg_sq"}
            assert actual_slots["step"].item() == reference_slots["step"].item() == step
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(actual_slots[key], reference_slots[key], rtol=1e-6, atol=1e-12)
            assert all(weight.grad is None for weight in shared.values())
            assert all(row.taps.grad is None for row in rows)
            if probe_pair:
                check_probe(local_rows, metrics, empty_ranks=step - 1, captured_calls=7 if step == 1 else 4)

        # Globally empty means no AdamW decay, moment or step changes, even after real work.
        decoder.calls.clear()
        before = decoder.scores.detach().clone()
        previous = {name: value.clone() for name, value in optimizer.state[decoder.scores].items()}
        empty = train_draft_step(decoder, optimizer, [], config=config, group=dist.group.WORLD, **shared)
        assert empty["mtp/updated"] == 0
        assert empty["mtp/loss"] == empty["mtp/grad_norm"] == 0
        assert all(empty[f"mtp/depth-{depth}/count"] == 0 for depth in range(1, 8))
        assert not decoder.calls and torch.equal(before, decoder.scores)
        assert all(torch.equal(value, optimizer.state[decoder.scores][key]) for key, value in previous.items())
        if probe_pair:
            check_probe([], empty, empty_ranks=2, captured_calls=0)
    finally:
        dist.destroy_process_group()


def _matrix_worker(rank, rendezvous):
    from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
    from tests.test_mtp_matrix import _config, _decoder
    from titaninfra.optimizers._matrix_update import build_draft_optimizer
    from titaninfra.optimizers.dist_muon_core import LocalMatrixDistMuon

    torch.set_num_threads(1)
    config = _config()
    mtp = MTPConfig(
        raw_model_path="/models/Mini-raw",
        lr=config.lr,
        beta1=config.beta1,
        beta2=config.beta2,
        eps=config.eps,
        weight_decay=config.weight_decay,
        anchors_per_microbatch=4,
        anchor_chunk_size=2,
    )
    rng = torch.Generator().manual_seed(81)
    shared = {
        "embed_weight": nn.Parameter(torch.randn(96, 64, generator=rng)),
        "embed_norm_weight": nn.Parameter(torch.ones(64)),
        "lm_head_weight": nn.Parameter(torch.randn(96, 64, generator=rng)),
    }
    rows = [
        DraftRows(
            labels=torch.arange(10),
            action_mask=torch.ones(10, dtype=torch.bool),
            document_ids=torch.zeros(10, dtype=torch.long),
            turn_ids=torch.zeros(10, dtype=torch.long),
            positions=torch.arange(10),
            taps=torch.randn(10, 4, 64, generator=rng),
        )
    ]
    # Compute a true world-size-one reference before initializing Gloo.
    reference = _decoder()
    central = build_draft_optimizer(reference, config, shared_weights=shared.values())
    expected = train_draft_step(reference, central, rows, config=mtp, **shared)
    assert expected["mtp/updated"] == 1

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        decoder = _decoder()
        optimizer = build_draft_optimizer(decoder, config, group=dist.group.WORLD, shared_weights=shared.values())
        assert type(optimizer.optimizers[0]) is LocalMatrixDistMuon
        # Count the actual gradient objects. Scalar failure flags, target
        # counts and detached loss totals are separate reductions.
        reduced = []
        all_reduce = dist.all_reduce

        def observe(tensor, *args, **kwargs):
            reduced.append(tensor)
            return all_reduce(tensor, *args, **kwargs)

        at_step = []
        optimizer.register_step_pre_hook(lambda *_: at_step.append(len(reduced)))
        with patch.object(dist, "all_reduce", observe):
            result = train_draft_step(
                decoder, optimizer, rows if rank else [], config=mtp, group=dist.group.WORLD, **shared
            )
        assert at_step == [len(reduced)]
        assert result["mtp/updated"] == 1 and result["mtp/loss"] == expected["mtp/loss"]
        for p, ref in zip(decoder.parameters(), reference.parameters(), strict=True):
            assert sum(t is p.grad for t in reduced) == 1
            torch.testing.assert_close(p.grad, ref.grad, rtol=0, atol=0)
        _assert_equal_state(decoder.state_dict(), reference.state_dict())
        _assert_equal_state(optimizer.state_dict(), central.state_dict())
        assert all(p.grad is None for p in shared.values())

        # A globally empty update must not decay any parameter or momentum.
        empty = train_draft_step(decoder, optimizer, [], config=mtp, group=dist.group.WORLD, **shared)
        assert empty["mtp/updated"] == 0 and len(at_step) == 1
        _assert_equal_state(decoder.state_dict(), reference.state_dict())
        _assert_equal_state(optimizer.state_dict(), central.state_dict())
    finally:
        dist.destroy_process_group()


def _run_gloo(tmp_path, worker, *args):
    ctx = torch.multiprocessing.spawn(worker, args=((tmp_path / "gloo").as_uri(), *args), nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not ctx.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("Two-rank draft update did not finish within 60 seconds")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires distributed Gloo")
def test_two_rank_draft_update_matches_centralized_torchtitan(tmp_path):
    _run_gloo(tmp_path, _worker, False)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires distributed Gloo")
def test_two_rank_fp64_probe_preserves_warm_draft_state_with_empty_ranks(tmp_path):
    _run_gloo(tmp_path, _worker, True)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires distributed Gloo")
def test_replicated_matrix_update_synchronizes_once_with_an_empty_rank(tmp_path):
    _run_gloo(tmp_path, _matrix_worker)
