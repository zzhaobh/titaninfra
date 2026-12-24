"""Joint sizing and rejection for mixed-orientation Mini image groups."""

import pytest

from titaninfra.config import Inkling2ImageBudgetConfig
from titaninfra.data.multimodal.inkling2_image_budget import plan_inkling2_image_budget


def test_mixed_extreme_views_share_budget_without_reordering_or_stretching():
    sizes = [(4097, 40), (800, 400), (40, 4097)]
    config = Inkling2ImageBudgetConfig(
        min_side=40,
        max_side=4096,
        max_tokens_per_image=103,
        max_tokens_total=210,
    )

    plan = plan_inkling2_image_budget(sizes, config, available_prompt_tokens=260)

    assert plan.effective_token_limit == 210
    assert plan.visual_tokens <= 210
    assert [decision.original_size for decision in plan.decisions] == sizes
    assert [decision.grid_thw[0] for decision in plan.decisions] == [1, 1, 1]
    assert plan.decisions[0].grid_thw[1] == 1
    assert plan.decisions[0].grid_thw[2] > 1
    assert plan.decisions[2].grid_thw[1] > 1
    assert plan.decisions[2].grid_thw[2] == 1
    assert all(decision.visual_tokens <= 103 for decision in plan.decisions)

    for decision in plan.decisions:
        original_width, original_height = decision.original_size
        resized_width, resized_height = decision.resized_size
        scale_x, scale_y = decision.scale_xy
        assert scale_x == pytest.approx(resized_width / original_width)
        assert scale_y == pytest.approx(resized_height / original_height)
        assert scale_x == pytest.approx(scale_y, rel=0.02)
        point = (original_width * 0.37, original_height * 0.63)
        mapped = decision.map_point(*point)
        assert decision.map_point(*mapped, inverse=True) == pytest.approx(point)

    assert plan.decisions[0].resized_size[0] >= plan.decisions[0].resized_size[1]
    assert plan.decisions[2].resized_size[1] >= plan.decisions[2].resized_size[0]


def test_mixed_view_group_is_rejected_when_joint_minimum_cannot_fit():
    sizes = [(4097, 40), (800, 400), (40, 4097)]
    config = Inkling2ImageBudgetConfig(
        min_side=40,
        max_side=4096,
        max_tokens_per_image=103,
        max_tokens_total=300,
    )

    # The panoramas need 102 cells each at their minimum legal sizes; the
    # 2:1 middle view needs two. 205 is one below that exact joint minimum.
    # Reject instead of dropping a view or exceeding the prompt reservation.
    with pytest.raises(ValueError, match="without dropping an image"):
        plan_inkling2_image_budget(sizes, config, available_prompt_tokens=205)


@pytest.mark.parametrize("sizes", [[(4097, 39), (40, 4097)], [(4097, 40), (39, 4097)]])
def test_mixed_view_group_rejects_an_unfit_aspect_ratio(sizes):
    with pytest.raises(ValueError, match="aspect ratio"):
        plan_inkling2_image_budget(
            sizes,
            Inkling2ImageBudgetConfig(max_tokens_total=300),
            available_prompt_tokens=300,
        )
