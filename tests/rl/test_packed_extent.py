"""Read-only extent planning across complete DP rows."""

from dataclasses import replace

import pytest
import torch

from titaninfra.rl.diagnostics.packed_extent import PackedExtentInput, plan_packed_extent


def _rank(positions, padding):
    positions = torch.tensor(positions, dtype=torch.long)
    padding = torch.tensor(padding, dtype=torch.bool)
    return PackedExtentInput(
        positions,
        padding,
        ~padding,
        torch.full(positions.shape, -0.125),
    )


def test_common_extent_preserves_documents_and_counts_without_mutating_ranks():
    first = _rank(
        [0, 1, 0, 1, 2, 0, 1, 2, 3, 4, 5, 6],
        [False, False, False, False, False, True, True, True, True, True, True, True],
    )
    second = _rank(
        [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 4],
        [False, False, False, False, False, False, False, True, True, True, True, True],
    )
    original = first.positions.clone()
    second.generator_logprobs[0] = float("nan")
    plan = plan_packed_extent({1: second, 0: first}, dp_degree=2, alignment=4)
    assert (plan.original_width, plan.proposed_width, plan.removed_padding_slots) == (12, 8, 8)
    assert [receipt.real_extents for receipt in plan.ranks] == [(5,), (7,)]
    assert [receipt.real_documents for receipt in plan.ranks] == [(((0, 2), (2, 5)),), (((0, 4), (4, 7)),)]
    assert [receipt.effective_loss_tokens for receipt in plan.ranks] == [5, 6]
    assert [receipt.routing_tokens for receipt in plan.ranks] == [5, 7]
    assert (plan.routing_tokens, plan.effective_loss_tokens) == (12, 11)
    assert torch.equal(first.positions, original)
    assert first.padding_mask.shape == second.loss_mask.shape == (12,)


def test_varlen_keeps_empty_rank_and_uses_actual_dp_maximum():
    empty = _rank([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3], [True] * 12)
    active = _rank(
        [0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 0],
        [False, False, False] + [True] * 9,
    )
    plan = plan_packed_extent(
        {0: empty, 1: active},
        dp_degree=2,
        alignment=4,
        max_context_length=8,
        max_num_documents=1,
    )
    assert plan.proposed_width == 4
    assert plan.ranks[0].routing_tokens == plan.ranks[0].effective_loss_tokens == 0
    assert plan.ranks[1].real_documents == (((0, 3),),)


def test_all_padding_never_proposes_zero_tokens():
    rank = _rank(list(range(8)), [True] * 8)
    plan = plan_packed_extent(
        {0: rank},
        dp_degree=1,
        alignment=2,
        max_context_length=8,
        max_num_documents=1,
    )
    assert plan.proposed_width == 2
    assert plan.ranks[0].real_documents == ((),)


def test_2d_rows_preserve_r3_image_and_loss_coordinates():
    source = _rank(
        [[0, 1, 2, 0, 1, 2, 3, 4], list(range(8))],
        [[False, False, False, True, True, True, True, True], [True] * 8],
    )
    routes = torch.full((2, 8, 3, 2), -1, dtype=torch.int16)
    routes[0, :3] = 3
    bank = torch.full((2, 8), -1, dtype=torch.long)
    bank[0, 1] = 0
    source = replace(
        source,
        routed_experts=routes,
        image_bank_indices=bank,
        image_token_mask=bank >= 0,
        compact_topk_rows=3,
    )
    plan = plan_packed_extent({0: source}, dp_degree=1, alignment=2)
    assert plan.rows_per_rank == 2 and plan.proposed_width == 4
    assert plan.ranks[0].real_extents == (3, 0)
    assert plan.ranks[0].image_tokens == 1
    assert plan.removed_padding_slots == 8
    assert source.routed_experts.shape == (2, 8, 3, 2)
    assert source.image_bank_indices[0, 1].item() == 0


@pytest.mark.parametrize("kind", ["loss", "image", "route", "topk", "position", "shape"])
def test_rejects_inconsistent_padding_layout(kind):
    source = _rank([0, 1, 0, 1, 2, 3, 4, 5], [False, False] + [True] * 6)
    if kind == "loss":
        source.loss_mask[-1] = True
    elif kind == "image":
        source = replace(source, image_token_mask=torch.tensor([False] * 7 + [True]))
    elif kind == "route":
        routes = torch.full((8, 3, 2), -1, dtype=torch.int16)
        routes[:2] = 7
        routes[-1] = 9
        source = replace(source, routed_experts=routes)
    elif kind == "topk":
        source = replace(source, compact_topk_rows=3)
    elif kind == "position":
        source.positions[1] = 4
    else:
        source = replace(source, loss_mask=source.loss_mask[None])
    with pytest.raises(ValueError):
        plan_packed_extent({0: source}, dp_degree=1, alignment=2)


def test_rejects_when_smaller_extent_cannot_hold_existing_varlen_offsets():
    # The original capacity permits two padding offsets. Both are retained
    # by the aligned cut, where the smaller varlen packer only reserves one.
    source = _rank([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [False] + [True] * 11)
    with pytest.raises(ValueError, match="varlen metadata capacity"):
        plan_packed_extent(
            {0: source},
            dp_degree=1,
            alignment=4,
            max_context_length=10,
            max_num_documents=1,
        )


def test_rejects_partial_dp_row_and_unaligned_width():
    source = _rank([0, 1, 2], [False, True, True])
    with pytest.raises(ValueError, match="every DP rank"):
        plan_packed_extent({0: source}, dp_degree=2, alignment=1)
    with pytest.raises(ValueError, match="aligned"):
        plan_packed_extent({0: source}, dp_degree=1, alignment=2)
