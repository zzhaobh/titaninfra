import io
import json

import pytest
from PIL import Image
from pydantic import ValidationError

from titaninfra.config import Inkling2ImageBudgetConfig
from titaninfra.data.multimodal.image_processor import preprocess_image
from titaninfra.data.multimodal.inkling2_image_budget import (
    apply_inkling2_image_budget,
    plan_inkling2_image_budget,
)


@pytest.mark.parametrize(
    ("side", "expected", "grid", "transform"),
    [
        (39, 40, 1, "upsample"),
        (40, 40, 1, "unchanged"),
        (41, 41, 2, "unchanged"),
        (4095, 4095, 103, "unchanged"),
        (4096, 4096, 103, "unchanged"),
        (4097, 4096, 103, "downsample"),
    ],
)
def test_model_card_boundaries(side, expected, grid, transform):
    config = Inkling2ImageBudgetConfig(max_tokens_per_image=10609, max_tokens_total=10609)
    plan = plan_inkling2_image_budget([(side, side)], config, available_prompt_tokens=10609)
    (decision,) = plan.decisions
    assert decision.resized_size == (expected, expected)
    assert decision.grid_thw == (1, grid, grid)
    assert decision.visual_tokens == grid**2
    assert decision.transform == transform


def test_prompt_and_group_budgets_preserve_every_view_and_coordinates():
    config = Inkling2ImageBudgetConfig(max_tokens_per_image=16, max_tokens_total=8)
    sizes = [(480, 240), (240, 480), (39, 39)]
    plan = plan_inkling2_image_budget(sizes, config, available_prompt_tokens=5)
    assert plan.effective_token_limit == plan.visual_tokens == 5
    assert [d.original_size for d in plan.decisions] == sizes
    assert [d.resized_size for d in plan.decisions] == [(80, 40), (40, 80), (40, 40)]
    assert [d.visual_tokens for d in plan.decisions] == [2, 2, 1]
    decision = plan.decisions[0]
    assert decision.map_point(240, 120) == (40, 20)
    assert decision.map_point(80, 40, inverse=True) == (480, 240)
    with pytest.raises(ValueError, match="outside"):
        decision.map_point(481, 120)
    assert json.loads(json.dumps(plan.audit()))["visual_tokens"] == 5


def test_per_image_and_total_limits_are_independent():
    sizes = [(400, 400), (400, 400)]
    config = Inkling2ImageBudgetConfig(max_tokens_per_image=4, max_tokens_total=7)
    plan = plan_inkling2_image_budget(sizes, config, available_prompt_tokens=20)
    assert plan.effective_token_limit == 7
    assert [d.visual_tokens for d in plan.decisions] == [4, 1]
    single = plan_inkling2_image_budget(sizes[:1], config, available_prompt_tokens=20)
    assert single.decisions[0].resized_size == (80, 80)


def test_impossible_group_and_panorama_fail_explicitly():
    config = Inkling2ImageBudgetConfig()
    with pytest.raises(ValueError, match="dropping an image"):
        plan_inkling2_image_budget([(100, 100), (100, 100)], config, available_prompt_tokens=1)
    with pytest.raises(ValueError, match="aspect ratio"):
        plan_inkling2_image_budget([(1, 4096)], config, available_prompt_tokens=4096)
    with pytest.raises(ValueError, match="per-image"):
        plan_inkling2_image_budget(
            [(400, 40)], Inkling2ImageBudgetConfig(max_tokens_per_image=1), available_prompt_tokens=4096
        )
    assert plan_inkling2_image_budget([], config, available_prompt_tokens=0).visual_tokens == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_side": 39},
        {"max_side": 4097},
        {"min_side": 80, "max_side": 40},
        {"min_side": 41, "max_tokens_total": 2},
        {"max_tokens_per_image": True},
        {"max_tokens_total": "10"},
    ],
)
def test_invalid_budget_settings(kwargs):
    with pytest.raises(ValidationError):
        Inkling2ImageBudgetConfig(**kwargs)


def test_apply_preserves_transparency_and_native_grid():
    opaque = Image.new("RGB", (40, 40), "blue")
    palette = Image.new("P", (39, 39), 0)
    palette.putpalette([0, 0, 0] * 256)
    palette.info["transparency"] = 0
    images = [opaque, palette]
    plan = plan_inkling2_image_budget(
        [im.size for im in images], Inkling2ImageBudgetConfig(), available_prompt_tokens=2
    )
    output = apply_inkling2_image_budget(images, plan)
    assert output[0] is opaque
    assert output[1].mode == "RGBA"
    assert output[1].getchannel("A").getextrema() == (0, 0)
    assert palette.mode == "P" and palette.size == (39, 39)
    with pytest.raises(ValueError, match="order"):
        apply_inkling2_image_budget(images[::-1], plan)
    for image, decision in zip(output, plan.decisions, strict=True):
        with io.BytesIO() as f:
            image.save(f, format="PNG")
            patches, grid = preprocess_image(f.getvalue(), family="inkling2_loop")
        assert tuple(grid.tolist()) == decision.grid_thw
        assert patches.shape == (decision.visual_tokens, 40, 40, 3)


def test_common_planner_does_not_assume_mini_grid_or_minimum():
    from titaninfra.config import ImageBudgetConfig
    from titaninfra.data.multimodal.image_budget import ImageTokenMeasurement, plan_image_budget

    config = ImageBudgetConfig(min_side=16, max_side=512, max_tokens_per_image=4, max_tokens_total=8)

    def measure(width, height):
        return ImageTokenMeasurement(((width + 15) // 16) * ((height + 15) // 16))

    plan = plan_image_budget([(80, 80)], config, available_prompt_tokens=6, measure=measure)
    assert plan.decisions[0].resized_size == (32, 32)
    assert plan.decisions[0].grid_thw is None
    assert plan.visual_tokens == 4
