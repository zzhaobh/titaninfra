"""DSpark supervision over the real action side of shifted RL rows."""

import pytest
import torch
import torch.nn.functional as F

from titaninfra.rl.draft_supervision import build_draft_targets, draft_cross_entropy

_BLOCK_SIZE = 8


def test_anchor_is_a_sampled_label_and_block_has_seven_candidates():
    # The RL batcher shifts both raw tokens and the raw action mask by one
    # for labels. The first action (20) is the anchor, even though the model
    # input at that row is the final prompt token (11).
    raw = torch.tensor([10, 11, 20, 21, 22, 23, 24, 25, 26, 27, 28])
    raw_action_mask = torch.tensor([False, False, *([True] * 9)])
    labels = raw[1:]
    ids = torch.zeros_like(labels)
    targets = build_draft_targets(labels, raw_action_mask[1:], ids, ids, block_size=_BLOCK_SIZE)

    assert targets.token_ids.shape == (10, 7)
    assert targets.valid_mask.shape == (10, 7)
    assert not targets.valid_mask[0].any()
    assert labels[1].item() == 20
    assert targets.token_ids[1].tolist() == [21, 22, 23, 24, 25, 26, 27]
    assert targets.token_ids[2].tolist() == [22, 23, 24, 25, 26, 27, 28]
    assert targets.valid_mask[-2].tolist() == [True, False, False, False, False, False, False]
    assert targets.token_ids[-2, 0].item() == 28
    assert not targets.valid_mask[-1].any()
    assert targets.counts.tolist() == [8, 7, 6, 5, 4, 3, 2]


def test_action_prefix_breaks_at_ineligible_token_turn_document_and_padding():
    labels = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, -100, -100])
    # The final action mask incorporates whole-rollout eligibility upstream.
    # Even the previously valid actions (20, 21) from the rollout with a
    # length-finished turn (22) are ineligible. Padding IDs use -1.
    eligible = torch.tensor([1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=torch.bool)
    docs = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, -1, -1])
    turns = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, -1, -1])
    targets = build_draft_targets(labels, eligible, docs, turns, block_size=_BLOCK_SIZE)

    assert targets.valid_mask.nonzero().tolist() == [[0, 0], [3, 0], [5, 0], [7, 0], [7, 1], [8, 0]]
    assert targets.token_ids[targets.valid_mask].tolist() == [11, 14, 16, 18, 19, 19]
    assert targets.counts.tolist() == [5, 1, 0, 0, 0, 0, 0]


def test_short_rows_keep_separate_anchors_and_count_token_zero():
    labels = torch.tensor([[30, 0], [40, 41]])
    ids = torch.zeros_like(labels)
    targets = build_draft_targets(labels, torch.ones_like(labels, dtype=torch.bool), ids, ids, block_size=3)

    assert targets.token_ids.shape == (2, 2, 2)
    assert targets.valid_mask.nonzero().tolist() == [[0, 0, 0], [1, 0, 0]]
    assert targets.token_ids[targets.valid_mask].tolist() == [0, 41]
    assert targets.counts.tolist() == [2, 0]


@pytest.mark.parametrize("empty_shape", [(0,), (4,)])
def test_global_depth_counts_match_ddp_average_with_an_empty_rank(empty_shape):
    rank_labels = (
        torch.tensor([1, 2, 3, 4]),
        torch.tensor([2, 0, -789]),
        torch.full(empty_shape, -789, dtype=torch.long),
    )
    rank_targets = [
        build_draft_targets(
            labels, labels >= 0, torch.zeros_like(labels), torch.zeros_like(labels), block_size=_BLOCK_SIZE
        )
        for labels in rank_labels
    ]
    global_counts = torch.stack([targets.counts for targets in rank_targets]).sum(dim=0)
    assert global_counts.tolist() == [4, 2, 1, 0, 0, 0, 0]

    # Reuse the same trainable logits on all ranks so averaging the local
    # gradients models DDP's treatment of a shared drafter parameter.
    rank_logits = torch.arange(4 * 7 * 5, dtype=torch.float32).sin().reshape(4, 7, 5).requires_grad_()
    local_losses = []
    local_grads = []
    for labels, targets in zip(rank_labels, rank_targets, strict=True):
        # Invalid target slots may carry a label outside the vocabulary.
        targets.token_ids.masked_fill_(~targets.valid_mask, -789)
        loss = draft_cross_entropy(rank_logits[: labels.numel()], targets, global_counts, dp_degree=3)
        local_losses.append(loss.detach())
        local_grads.append(torch.autograd.grad(loss, rank_logits)[0])

    depth_means = []
    for depth in range(3):
        step_logits = []
        step_labels = []
        for labels, targets in zip(rank_labels, rank_targets, strict=True):
            mask = targets.valid_mask[:, depth]
            step_logits.append(rank_logits[: labels.numel(), depth][mask])
            step_labels.append(targets.token_ids[:, depth][mask])
        depth_means.append(F.cross_entropy(torch.cat(step_logits), torch.cat(step_labels)))
    expected = torch.stack(depth_means).sum() / (_BLOCK_SIZE - 1)

    assert local_losses[-1].item() == 0.0
    assert not local_grads[-1].any()
    torch.testing.assert_close(torch.stack(local_losses).mean(), expected.detach())
    expected_grad = torch.autograd.grad(expected, rank_logits)[0]
    torch.testing.assert_close(torch.stack(local_grads).mean(dim=0), expected_grad)


def test_globally_empty_loss_is_finite_with_zero_gradient():
    labels = torch.full((2,), -789, dtype=torch.long)
    targets = build_draft_targets(labels, torch.zeros(2, dtype=torch.bool), labels, labels, block_size=_BLOCK_SIZE)
    logits = torch.zeros(2, 7, 5, requires_grad=True)
    loss = draft_cross_entropy(logits, targets, targets.counts, dp_degree=2)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None
    assert not logits.grad.any()


def test_torchtitan_shift_counts_require_contiguous_action_spans_for_dspark():
    from torchtitan.models.common.mtp import get_mtp_token_counts, roll_mtp_sequence

    # Two packed documents. The first has an internal gap and two adjacent
    # assistant turns. Shifted endpoints alone would permit invalid anchors.
    labels = torch.arange(16)
    docs = torch.tensor([0] * 11 + [1] * 3 + [-1] * 2)
    turns = torch.tensor([-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1])
    eligible = turns >= 0
    eligible[3] = False
    targets = build_draft_targets(labels, eligible, docs, turns, block_size=_BLOCK_SIZE)
    positions = torch.tensor([*range(11), *range(3), 0, 0])
    raw, _ = get_mtp_token_counts(target_mask=eligible, positions=positions, padding_mask=~eligible, num_mtp_layers=7)
    assert raw[1] > targets.counts[0]  # The turn transition.
    assert raw[2] > targets.counts[1]  # Includes jumping over a masked action.

    # Reset positions per continuous action span, with a padding slot at
    # each ineligible position. This oracle uses the pinned upstream code.
    spans = torch.tensor([0, 0, 1, 0, 0, 1, 0, 1, 2, 3, 4, 0, 1, 2, 0, 0])
    counts, _ = get_mtp_token_counts(target_mask=eligible, positions=spans, padding_mask=~eligible, num_mtp_layers=7)
    assert counts[1:].tolist() == targets.counts.tolist() == [8, 4, 2, 1, 0, 0, 0]
    for depth in range(1, 8):
        shifted = roll_mtp_sequence(labels, shift=depth, fill_value=-1, positions=spans, padding_mask=~eligible)
        observed = targets.token_ids[:, depth - 1].masked_fill(~targets.valid_mask[:, depth - 1], -1)
        assert torch.equal(observed, shifted)
