"""Check a private Mini DistMuon step with unequal, nonempty packed contributions.

The same two rows run as one accumulated CPU update and on two Gloo ranks.
Only the factory asset is reduced in size. The recorded logits and gradients
come from the actual decoder, anchor selector and detached optimizer step.
"""

from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tests.rl.test_inkling2_draft_distributed import _run_gloo
from tests.rl.test_inkling2_mtp_checkpoint import _assert_equal_state
from tests.rl.test_mtp_draft_replicas import _policy, _row
from tests.test_mtp_matrix import _config, _decoder
from titaninfra.config import MTPConfig
from titaninfra.speculative.binding import bind_draft_optimizer
from titaninfra.speculative.draft import DetachedDraft
from titaninfra.speculative.dspark import Inkling2DSparkDecoder
from titaninfra.optimizers.dist_muon_core import LocalMatrixDistMuon

# (Anchor index, number of uninterrupted successors). Row 0 keeps four
# of seven candidates. Row 1 stops at a mask gap, a document and a turn.
_ANCHORS = (((0, 7), (2, 5), (4, 3), (6, 1)), ((0, 2), (1, 1), (6, 1)))
_ELIGIBLE = (10, 7, 5, 4, 3, 2, 1)
_SELECTED = (7, 4, 3, 2, 2, 1, 1)


def _rows():
    first = replace(
        _row(list(range(1, 9)), seed=842),
        loss_weights=torch.tensor([0.5, 0.125, 0.25, 2.0, 1.5, 1.0, 0.75, 1.25]),
    )
    weights = torch.tensor([1.0, 0.25, 1.5, 0.0, 0.0, 2.0, 1.0, 0.125, 2.0])
    second = replace(
        _row(list(range(9, 18)), seed=731),
        action_mask=weights.gt(0),
        loss_weights=weights,
        document_ids=torch.tensor([0] * 6 + [1] * 3),
        positions=torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2]),
        turn_ids=torch.tensor([0] * 8 + [1]),
    )
    return first, second


def _runtime():
    # Disable decay so the observed parameter changes require real gradients.
    policy = _config().model_copy(update={"lr": 0.003, "muon_lr": 0.006, "muon_weight_decay": 0.0})
    config = MTPConfig(
        raw_model_path="/fixture",
        anchors_per_microbatch=4,
        anchor_chunk_size=4,
        lr=0.0007,
        max_grad_norm=0.025,
        mtp_scale=0.35,
        weight_decay=0.0,
    )
    binding = bind_draft_optimizer(config, policy)
    draft = DetachedDraft(config, optimizer=binding.optimizer)
    with patch.object(Inkling2DSparkDecoder, "from_raw", return_value=_decoder()):
        draft.initialize(torch.device("cpu"))
    assert draft.identity == binding.recipe_sha256
    matrix, auxiliary = draft.optimizer.optimizers
    assert type(matrix) is LocalMatrixDistMuon and isinstance(auxiliary, torch.optim.AdamW)
    assert matrix.param_groups[0]["lr"] == auxiliary.param_groups[0]["lr"] == config.lr
    return draft


def _observe_predictions(rows, anchors, batch, logits, *, scale, world):
    """Score each future token in double precision using the original packed rows."""
    assert batch.anchor_ids.tolist() == [int(rows.labels[i]) for i, _ in anchors]
    assert batch.anchor_positions.tolist() == [int(rows.positions[i]) + 1 for i, _ in anchors]
    expected_grad = torch.zeros_like(logits, dtype=torch.float64)
    numerators = torch.zeros(7, dtype=torch.float64)
    distribution = logits.detach().double().log_softmax(-1)
    for index, (anchor, length) in enumerate(anchors):
        assert batch.targets.valid_mask[index].tolist() == [True] * length + [False] * (7 - length)
        for depth in range(length):
            target = anchor + depth + 1
            token = int(rows.labels[target])
            assert batch.targets.token_ids[index, depth].item() == token
            weight = float(rows.loss_weights[target])
            logp = distribution[index, depth]
            numerators[depth] -= logp[token] * weight
            slope = logp.exp()
            slope[token] -= 1
            expected_grad[index, depth] = slope * (world * scale * weight / (7 * _SELECTED[depth]))
    torch.testing.assert_close(logits.grad, expected_grad.float(), atol=1e-7, rtol=1e-5)
    return numerators


def _update(indices):
    world = dist.get_world_size() if dist.is_initialized() else 1
    policy = _policy()
    # A real policy backward has already populated gradients when the private
    # step starts. Neither clearing nor accumulating onto them is permissible.
    for i, param in enumerate(policy.parameters(), 1):
        param.grad = torch.full_like(param, i / 8)
    target_weights = deepcopy(policy.state_dict())
    target_grads = [p.grad.clone() for p in policy.parameters()]
    draft = _runtime()
    decoder, opt = draft.decoder, draft.optimizer
    before = deepcopy(decoder.state_dict())
    private = dict(decoder.named_parameters())
    owned = [p for group in opt.param_groups for p in group["params"]]
    assert len(owned) == len(private) and set(owned) == set(private.values())
    assert set(owned).isdisjoint(policy.parameters())
    source = _rows()
    calls, reductions, gradients, unclipped, clipped = [], [], [], {}, {}
    reduce, clip = dist.all_reduce, torch.nn.utils.clip_grad_norm_

    def forward(_model, args, logits):
        logits.retain_grad()
        calls.append((args[0], logits))

    def observe_reduce(tensor, *args, **kwargs):
        reductions.append(tensor)
        return reduce(tensor, *args, **kwargs)

    def observe_clip(params, *args, **kwargs):
        assert not unclipped
        unclipped.update({key: p.grad.clone() for key, p in private.items()})
        return clip(params, *args, **kwargs)

    def before_step(_opt, _args, _kwargs):
        assert not clipped
        gradients.extend(p.grad for p in private.values())
        clipped.update({key: p.grad.clone() for key, p in private.items()})

    with (
        decoder.register_forward_hook(forward),
        opt.register_step_pre_hook(before_step),
        patch.object(dist, "all_reduce", observe_reduce),
        patch.object(torch.nn.utils, "clip_grad_norm_", observe_clip),
    ):
        metrics = draft.update_rows(policy, lambda: [source[index] for index in indices], expected_version=0)
    assert metrics["mtp/updated"] == 1
    assert len(gradients) == len(private)
    for grad in gradients:
        assert sum(value is grad for value in reductions) == int(world > 1)
    assert draft.commit(1) == 1
    _assert_equal_state(policy.state_dict(), target_weights)
    _assert_equal_state([p.grad for p in policy.parameters()], target_grads)

    sums = torch.zeros(7, dtype=torch.float64)
    for index, (batch, logits) in zip(indices, calls, strict=True):
        sums += _observe_predictions(
            source[index], _ANCHORS[index], batch, logits, scale=draft.config.mtp_scale, world=world
        )
    if world > 1:
        # The reference reduction happens outside the instrumented update.
        dist.all_reduce(sums)
    for d, (count, eligible) in enumerate(zip(_SELECTED, _ELIGIBLE, strict=True), 1):
        key = f"mtp/depth-{d}"
        assert metrics[f"{key}/count"] == count and metrics[f"{key}/eligible_count"] == eligible
        assert metrics[f"{key}/loss/mean"] * count == pytest.approx(sums[d - 1].item(), rel=2e-6)
    expected = (sums / torch.tensor(_SELECTED)).mean().item() * draft.config.mtp_scale
    assert metrics["mtp/loss"] == pytest.approx(expected, rel=2e-6)

    coefficient = metrics["mtp/clip_coefficient"]
    assert 0 < coefficient < 1
    for name in private:
        torch.testing.assert_close(clipped[name], unclipped[name] * coefficient)
    for name in (
        "layers.0.self_attn.k_proj_ctx.weight",
        "layers.1.mlp.down_proj.weight",
        "markov_head.rnn_proj.weight",
        "markov_head.hidden_out.weight",
        "fuse_weight",
        "norm.weight",
    ):
        assert unclipped[name].abs().sum() > 0 and not torch.equal(private[name], before[name]), name
    # Only predecessors of scored successors contribute to this lookup.
    lookup = "markov_head.markov_w1.weight"
    changed = (private[lookup] != before[lookup]).any(1).nonzero().flatten().tolist()
    assert changed == [1, 2, 3, 4, 5, 6, 7, 9, 10, 15]
    return unclipped, clipped, draft.state_dict()


def test_weighted_native_draft_update_keeps_policy_gradients():
    _update((0, 1))


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    central = _update((0, 1))
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=30))
    try:
        distributed = _update((rank,))
        _assert_equal_state(distributed, central)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires distributed Gloo")
def test_weighted_two_nonempty_ranks_match_central_gradients_updates_and_moments(tmp_path):
    _run_gloo(tmp_path, _worker)
