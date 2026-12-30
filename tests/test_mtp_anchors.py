"""Preserve Mini draft sampling and causal prefixes on the trainer's original rows."""

from dataclasses import replace

import pytest
import torch

from titaninfra.speculative.anchors import _select_anchors
from titaninfra.speculative.draft import DraftRows
from titaninfra.speculative.dspark import INKLING2_TARGET_TAPS, packed_draft_batch, stack_target_taps


def _rows(span: slice = slice(None)) -> DraftRows:
    # Two already shifted documents. Zero is a valid label. Only -100 is ignored.
    labels = torch.tensor([0, 1, 1, 0, 1, 0, 1, -100])[span]
    return DraftRows(
        labels=labels,
        action_mask=labels.ne(-100),
        document_ids=torch.tensor([5, 5, 5, 5, 8, 8, 8, -1])[span],
        turn_ids=torch.tensor([0, 0, 0, 0, 0, 0, 0, -1])[span],
        positions=torch.tensor([0, 1, 2, 3, 0, 1, 2, -1])[span],
        taps=torch.arange(64, dtype=torch.float32).view(8, 4, 2)[span].requires_grad_(),
    )


def _select(rows, limit, *, per_document=None):
    return _select_anchors(
        rows, device=rows.labels.device, hidden=2, block_size=4, limit=limit, per_document=per_document
    )


def _gather(rows, anchors, targets):
    return packed_draft_batch(
        rows.labels,
        rows.action_mask,
        rows.document_ids,
        rows.turn_ids,
        rows.positions,
        rows.taps,
        anchors,
        block_size=4,
        prepared_targets=targets,
    )


@pytest.mark.parametrize(
    ("limit", "expected_anchors", "selected_counts"),
    [(4, [0, 1, 2, 5], [4, 2, 1]), (5, [0, 1, 2, 4, 5], [5, 3, 1])],
)
def test_legacy_microbatch_budget_changes_sampling_without_changing_eligible_targets(
    limit, expected_anchors, selected_counts
):
    joined = _rows()
    anchors, targets = _select(joined, limit)
    assert anchors.tolist() == expected_anchors
    assert targets.counts.tolist() == [5, 3, 1]
    assert _gather(joined, anchors, targets).targets.counts.tolist() == selected_counts

    # The same budget independently applies to each of the two microbatches.
    split_counts = torch.zeros_like(targets.counts)
    for span in (slice(0, 4), slice(4, 8)):
        rows = _rows(span)
        selected, eligible = _select(rows, limit)
        assert torch.equal(eligible.valid_mask, targets.valid_mask[span])
        assert torch.equal(eligible.token_ids, targets.token_ids[span])
        split_counts += _gather(rows, selected, eligible).targets.counts
    assert split_counts.tolist() == [5, 3, 1]


def test_document_budget_and_detached_prefix_are_independent_of_chunk_padding():
    rows = _rows()
    anchors, targets = _select(rows, 4, per_document=2)
    assert anchors.tolist() == [0, 2, 4, 5]
    batch = _gather(rows, anchors, targets)
    assert not batch.context_taps.requires_grad
    assert batch.context_positions.tolist() == [[-1, -1, 0], [0, 1, 2], [-1, -1, 0], [-1, 0, 1]]
    assert not batch.context_taps[batch.context_positions < 0].any()
    for i, prefix in enumerate((slice(0, 1), slice(0, 3), slice(4, 5), slice(4, 6))):
        single = _gather(rows, anchors[i : i + 1], targets)
        valid = batch.context_positions[i] >= 0
        assert torch.equal(batch.context_taps[i, valid], rows.taps[prefix])
        assert torch.equal(single.context_taps[0], rows.taps[prefix])
        assert torch.equal(single.targets.token_ids[0], batch.targets.token_ids[i])
        assert torch.equal(single.targets.valid_mask[0], batch.targets.valid_mask[i])


def test_missing_prefix_cannot_borrow_a_tap_from_the_previous_document():
    rows = replace(_rows(), positions=torch.tensor([0, 1, 2, 3, 1, 2, 3, -1]))
    anchors, targets = _select(rows, 5)
    with pytest.raises(ValueError, match="context crosses a document or position gap"):
        _gather(rows, anchors, targets)


def test_model_visit_order_is_preserved_and_wrong_tap_layout_is_rejected():
    from titaninfra.models.inkling2_loop.draft_taps import TARGET_LAYER_IDS

    assert TARGET_LAYER_IDS == INKLING2_TARGET_TAPS == (5, 23, 41, 48)
    values = {i: torch.full((8, 2), float(i), requires_grad=True) for i in reversed(TARGET_LAYER_IDS)}
    stacked = stack_target_taps(values)
    assert not stacked.requires_grad
    assert stacked[0, :, 0].tolist() == [5, 23, 41, 48]
    with pytest.raises(ValueError, match="invalid aligned packed rows"):
        _select(replace(_rows(), taps=stacked[:, :-1]), 4)
    values[47] = values.pop(48)
    with pytest.raises(ValueError, match="effective visit IDs"):
        stack_target_taps(values)
