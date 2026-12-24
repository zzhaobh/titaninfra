"""Boundary contracts for the Mini budget and existing Kimi-VL patchifier."""

import io

import pytest
import torch
from PIL import Image

from titaninfra.config import Inkling2ImageBudgetConfig
from titaninfra.data.multimodal.image_processor import estimate_image_tokens, preprocess_image
from titaninfra.data.multimodal.inkling2_image_budget import budget_image_bytes, plan_inkling2_image_budget


def _png(image):
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return buffer.getvalue()


@pytest.mark.parametrize("portrait", [False, True])
def test_mini_side_boundaries_reject_unfit_panorama_without_stretch(portrait):
    feasible = (40, 4097) if portrait else (4097, 40)
    infeasible = (39, 4097) if portrait else (4097, 39)
    config = Inkling2ImageBudgetConfig()
    plan = plan_inkling2_image_budget([feasible], config, available_prompt_tokens=103)
    (decision,) = plan.decisions
    assert decision.original_size == feasible
    assert decision.resized_size == ((40, 4096) if portrait else (4096, 40))
    assert decision.grid_thw == ((1, 103, 1) if portrait else (1, 1, 103))
    assert decision.transform == "downsample"
    assert decision.map_point(*decision.resized_size, inverse=True) == feasible
    with pytest.raises(ValueError, match="aspect ratio"):
        plan_inkling2_image_budget([infeasible], config, available_prompt_tokens=103)


def test_mini_png_handoff_preserves_partial_alpha_and_native_padding_in_view_order():
    color = (10, 80, 230, 127)
    wide = _png(Image.new("RGBA", (81, 41), color))
    square = _png(Image.new("RGBA", (41, 41), color))
    # Four text/wrapper tokens and one marker plus one test cell per view.
    config = Inkling2ImageBudgetConfig(max_tokens_per_image=4, max_tokens_total=8)
    handoff, plan = budget_image_bytes([wide, square], config, token_limit=12, measure_tokens=lambda cells: 4 + 2 * len(cells))
    assert plan.effective_token_limit == plan.visual_tokens == 6
    assert [entry.resized_size for entry in plan.decisions] == [(80, 40), (41, 41)]
    for raw, entry in zip(handoff, plan.decisions, strict=True):
        with Image.open(io.BytesIO(raw)) as image:
            assert image.mode == "RGBA"
            assert image.getchannel("A").getextrema() == (127, 127)
        patches, grid = preprocess_image(raw, family="inkling2_loop")
        assert tuple(grid.tolist()) == entry.grid_thw
        with Image.open(io.BytesIO(raw)) as image:
            for x, background in ((0, 204), (9, 153)):
                red, green, blue, alpha = image.getpixel((x, 0))
                composite = [(value * alpha + background * (255 - alpha) + 127) // 255 for value in (red, green, blue)]
                torch.testing.assert_close(patches[0, 0, x], (torch.tensor(composite) - 127.5) / 127.5)
    patches, _ = preprocess_image(handoff[-1], family="inkling2_loop")
    assert patches[-1, 0, 1].tolist() == pytest.approx([-128.5 / 127.5] * 3)


def test_mini_rejects_an_animated_view_before_measurement():
    still = Image.new("RGB", (40, 40), "black")
    other = Image.new("RGB", (40, 40), "white")
    with io.BytesIO() as buffer:
        still.save(buffer, format="GIF", save_all=True, append_images=[other])
        animated = buffer.getvalue()

    def no_measurement(_):
        pytest.fail("the whole request must be refused before measuring placeholders")

    with pytest.raises(ValueError, match="single-frame"):
        budget_image_bytes([_png(still), animated], Inkling2ImageBudgetConfig(), token_limit=16, measure_tokens=no_measurement)


def test_kimi_vl_existing_pixel_cap_uses_its_native_merged_token_grid():
    options = {"family": "kimi_vl", "min_pixels": 28**2, "max_pixels": 56**2}
    raw = _png(Image.new("RGB", (112, 112), "blue"))
    pixels, grid = preprocess_image(raw, **options)
    assert grid.tolist() == [1, 4, 4]
    assert pixels.shape == (16, 3 * 14 * 14)
    assert estimate_image_tokens(112, 112, **options) == 4
