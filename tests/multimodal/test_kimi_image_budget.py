"""Whole-view budgets measured against Kimi's native padded and merged image grid."""

import io
from unittest.mock import patch

import pytest
import torch
from PIL import Image, PngImagePlugin

from titaninfra.config import ImageBudgetConfig
from titaninfra.data.message_family import THINKING_2506
from titaninfra.data.multimodal.image_budget import ImageBudgetExceeded, budget_image_bytes, plan_kimi_image_budget
from titaninfra.data.multimodal.image_processor import preprocess_image
from titaninfra.data.schema import InvalidSampleError

_CONFIG = ImageBudgetConfig(min_side=1, max_side=4096, max_tokens_per_image=1024, max_tokens_total=2048)


def _raw(size, color="blue", fmt="PNG", mode="RGB"):
    out = io.BytesIO()
    Image.new(mode, size, color).save(out, fmt)
    return out.getvalue()


def _render(cells):
    # Thirteen nonvisual tokens including the answer and all media wrappers.
    for patches, grid in cells:
        assert grid.tolist() == [1, 2, 2]
        assert patches.dtype == torch.float32 and patches.shape == (4, 588)
    return 13 + len(cells)


@pytest.mark.parametrize("family", ["kimi_vl", THINKING_2506])
def test_exact_fit_preserves_bytes_and_one_over_resizes_only_as_needed(family):
    # Kimi discards alpha before filtering, so a transparent blue view stays blue.
    raw = [_raw((56, 28), "red", "JPEG"), _raw((28, 56), (0, 0, 255, 0), mode="RGBA")]
    exact, plan = budget_image_bytes(raw, _CONFIG, family=family, token_limit=17, measure_tokens=_render)
    assert exact == raw
    assert plan.available_prompt_tokens == plan.visual_tokens == 4
    assert [view.grid_thw for view in plan.decisions] == [(1, 2, 4), (1, 4, 2)]
    bounded, plan = budget_image_bytes(raw, _CONFIG, family=family, token_limit=16, measure_tokens=_render)
    assert plan.available_prompt_tokens == plan.visual_tokens == 3
    assert [view.original_size for view in plan.decisions] == [(56, 28), (28, 56)]
    assert [view.resized_size for view in plan.decisions] == [(56, 28), (14, 28)]
    assert bounded[0] == raw[0]
    counts = []
    for encoded, view in zip(bounded, plan.decisions, strict=True):
        pixels, grid = preprocess_image(encoded, family=family)
        assert tuple(grid.tolist()) == view.grid_thw
        assert pixels.shape == (view.visual_tokens * 4, 588)
        counts.append(len(pixels) // 4)
    assert 13 + sum(counts) == 16
    # A blue half-width portrait and black right padding, in native row-major order.
    expected = torch.full((4, 3, 14, 14), -1.0)
    expected[::2, 2] = 1.0
    assert torch.equal(pixels, expected.flatten(1))


def test_two_minimum_views_exact_and_one_over_reject_whole_group_before_decoding():
    config = ImageBudgetConfig(min_side=28, max_side=112, max_tokens_per_image=4, max_tokens_total=4)
    raw = [_raw((56, 28)), _raw((28, 56))]
    with patch.object(PngImagePlugin.PngImageFile, "load", side_effect=AssertionError("unnecessary decode")):
        exact, plan = budget_image_bytes(raw, config, family="kimi_vl", token_limit=17, measure_tokens=_render)
        assert exact == raw and plan.visual_tokens == 4
        with pytest.raises(ImageBudgetExceeded, match="without dropping an image"):
            budget_image_bytes(raw, config, family="kimi_vl", token_limit=16, measure_tokens=_render)
        with pytest.raises(ImageBudgetExceeded, match="image markers"):
            budget_image_bytes(raw, config, family="kimi_vl", token_limit=12, measure_tokens=_render)


def test_native_resize_threshold_and_per_image_limit_with_a_shared_budget():
    # A 910px source is resized to 896 by native Kimi. A 897px source instead
    # needs 33x33 placeholders without the optional budget, one grid jump larger.
    raw = [_raw((910, 910)), _raw((897, 897))]
    output, plan = budget_image_bytes(raw, _CONFIG, family="kimi_vl", token_limit=4096, measure_tokens=_render)
    assert output[0] == raw[0] and output[1] != raw[1]
    assert [view.resized_size for view in plan.decisions] == [(910, 910), (896, 896)]
    assert plan.visual_tokens == plan.effective_token_limit == 2048
    for encoded, view in zip(output, plan.decisions, strict=True):
        pixels, grid = preprocess_image(encoded, family="kimi_vl")
        assert tuple(grid.tolist()) == view.grid_thw == (1, 64, 64)
        assert len(pixels) == view.visual_tokens * 4 == 4096
    # An intermediate common scale may cross the same jump. Enforce both
    # limits even with spare group space for that view.
    plan = plan_kimi_image_budget([(910, 910), (910, 910)], _CONFIG, available_prompt_tokens=2047)
    assert plan.visual_tokens <= 2047
    assert all(view.visual_tokens <= 1024 for view in plan.decisions)


def test_bad_dimensions_and_unbounded_upsampling_rejected_before_decode():
    config = ImageBudgetConfig(min_side=1400, max_side=2048, max_tokens_per_image=4096, max_tokens_total=4096)
    with patch.object(PngImagePlugin.PngImageFile, "load", side_effect=AssertionError("decoded before admission")):
        with pytest.raises(ImageBudgetExceeded, match="aspect ratio"):
            budget_image_bytes([_raw((201, 1))], _CONFIG, family="kimi_vl", token_limit=512, measure_tokens=_render)
        with pytest.raises(ImageBudgetExceeded, match="upsampling"):
            budget_image_bytes([_raw((7, 7))], config, family="kimi_vl", token_limit=4096, measure_tokens=_render)


def test_unsupported_pixel_policy_and_empty_or_invalid_measurement():
    options = dict(family="kimi_vl", token_limit=100, measure_tokens=_render)
    assert budget_image_bytes([], _CONFIG, **options) == ([], None)
    with pytest.raises(ValueError, match="positive integer"):
        budget_image_bytes([], _CONFIG, family="kimi_vl", token_limit=0, measure_tokens=_render)
    with pytest.raises(ValueError, match="smart_resize"):
        budget_image_bytes([b"not decoded"], _CONFIG, min_pixels=784, max_pixels=3136, **options)
    with pytest.raises(InvalidSampleError, match="invalid image"):
        budget_image_bytes([b"not a png"], _CONFIG, **options)
    with pytest.raises(ValueError, match="invalid native image token measurement"):
        budget_image_bytes([_raw((28, 28))], _CONFIG, family="kimi_vl", token_limit=100, measure_tokens=lambda _: 0)
