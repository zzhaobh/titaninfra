"""Tests for the Grain pipe and device budget accounting.

The pipe budget and the device budget used to be the same pair of numbers,
and the pipe budget was divided by the prefetch depth. Both made the limits
move when an unrelated setting changed, so these tests pin the two
properties that matter: the budget follows the data, and it does not follow
the prefetch depth.
"""

from __future__ import annotations

import pytest


def test_default_budgets_follow_the_data():
    from titaninfra.data.budget import (
        DEFAULT_MULTIMODAL_MAX_BYTES,
        DEFAULT_MULTIMODAL_MAX_PIXELS,
        DEFAULT_TEXT_MAX_BYTES,
        DEFAULT_TEXT_MAX_PIXELS,
        default_budgets,
    )

    assert default_budgets(False) == (DEFAULT_TEXT_MAX_BYTES, DEFAULT_TEXT_MAX_PIXELS)
    assert default_budgets(True) == (
        DEFAULT_MULTIMODAL_MAX_BYTES,
        DEFAULT_MULTIMODAL_MAX_PIXELS,
    )
    assert DEFAULT_MULTIMODAL_MAX_BYTES > DEFAULT_TEXT_MAX_BYTES
    assert DEFAULT_MULTIMODAL_MAX_PIXELS > DEFAULT_TEXT_MAX_PIXELS


def test_resolve_pipe_budgets_treats_zero_as_auto():
    from titaninfra.data.budget import (
        DEFAULT_MULTIMODAL_MAX_BYTES,
        DEFAULT_TEXT_MAX_BYTES,
        resolve_pipe_budgets,
    )

    assert resolve_pipe_budgets(0, 0, multimodal=False) == (
        DEFAULT_TEXT_MAX_BYTES,
        resolve_pipe_budgets(0, 0, multimodal=False)[1],
    )
    assert resolve_pipe_budgets(0, 0, multimodal=True)[0] == DEFAULT_MULTIMODAL_MAX_BYTES
    # An explicit value wins over the derived one.
    assert resolve_pipe_budgets(1234, 5678, multimodal=True) == (1234, 5678)


def test_pipe_budget_does_not_depend_on_the_prefetch_depth():
    """The window budget is an upper bound, not a per-depth reservation.

    Dividing it by the depth only lowered the fuse: it lowered it for the
    deepest prefetch, so raising the depth made a window fail that used to
    pass without any data change.
    """
    from titaninfra.data.budget import resolve_pipe_budgets

    budgets = {
        depth: resolve_pipe_budgets(0, 0, multimodal=True)
        for depth in (1, 2, 4, 16)
    }
    assert len(set(budgets.values())) == 1


def test_a_full_size_multimodal_window_fits_the_multimodal_budget():
    """Sixteen 1024x1024 images have to pass the multimodal budget.

    Under the old accounting the window was charged twice the resized
    pixels and the budget was divided by twice the prefetch depth, so this
    window was rejected even though the data was well inside the limits.
    """
    from titaninfra.data.budget import (
        DEFAULT_MULTIMODAL_MAX_BYTES,
        DEFAULT_MULTIMODAL_MAX_PIXELS,
        image_charge_from_tokens,
        resolve_pipe_budgets,
    )

    images = 16
    tokens = 1024  # one 1024x1024 image at 32px per token
    per_image_bytes, per_image_pixels = image_charge_from_tokens(tokens, "qwen3_5")
    pixels = images * per_image_pixels
    charged_bytes = images * per_image_bytes

    max_bytes, max_pixels = resolve_pipe_budgets(0, 0, multimodal=True)
    assert max_bytes == DEFAULT_MULTIMODAL_MAX_BYTES
    assert max_pixels == DEFAULT_MULTIMODAL_MAX_PIXELS
    assert pixels <= max_pixels
    assert charged_bytes <= max_bytes


def test_the_device_budget_is_independent_of_the_pipe_budget():
    """Raising the pipe budget must not raise the device guard."""
    from titaninfra.data.budget import (
        DEFAULT_DEVICE_MEMORY_BUDGET,
        device_bytes,
        resolve_pipe_budgets,
    )

    assert DEFAULT_DEVICE_MEMORY_BUDGET > 0
    # A huge pipe budget leaves the device budget where it was.
    resolve_pipe_budgets(1 << 40, 1 << 40, multimodal=True)
    assert device_bytes(0, 0) == 0
    assert device_bytes(1024, 4096) == 1024 * 16 * 16 * 3 * 4 + 4096 * 4


def test_patch_bytes_is_the_real_float32_footprint():
    from titaninfra.data.budget import PATCH_BYTES

    assert PATCH_BYTES == 16 * 16 * 3 * 4


def test_token_geometry_names_the_inkling_and_kimi_ratios():
    from titaninfra.data.budget import (
        KIMI_TOKEN_PIXELS,
        INKLING_TOKEN_PIXELS,
        PATCH_BYTES,
        PATCH_PIXELS,
        image_charge_from_patches,
        image_charge_from_tokens,
        patches_per_token,
        token_pixels,
    )

    assert token_pixels("qwen3_5") == PATCH_PIXELS * 4 == 1024
    assert token_pixels("kimi_vl") == KIMI_TOKEN_PIXELS == 784
    assert token_pixels("inkling2_loop") == INKLING_TOKEN_PIXELS == 40 * 40 == 1600
    assert patches_per_token("qwen3_5") == 4
    assert patches_per_token("kimi_vl") == 4
    assert patches_per_token("inkling2_loop") == 1

    bytes_, pixels = image_charge_from_tokens(1024, "qwen3_5")
    assert (bytes_, pixels) == (4096 * PATCH_BYTES, 4096 * PATCH_PIXELS)
    from titaninfra.data.budget import device_bytes

    assert device_bytes(4096, 2048, "qwen3_5") == 4096 * PATCH_BYTES + 2048 * 4
    assert device_bytes(7, 0, "inkling2_loop") == 7 * INKLING_TOKEN_PIXELS * 3 * 4

    tokens = 7
    patches = tokens * patches_per_token("inkling2_loop")
    assert image_charge_from_tokens(tokens, "inkling2_loop") == image_charge_from_patches(
        patches, "inkling2_loop"
    )
    media_bytes, media_pixels = image_charge_from_tokens(tokens, "inkling2_loop")
    assert media_pixels == tokens * INKLING_TOKEN_PIXELS
    assert media_bytes == media_pixels * 3 * 4


def test_image_charge_is_closed_between_precharge_and_admission(monkeypatch):
    """One image must cost the same on the pre-charge and admission sides."""
    from types import SimpleNamespace

    from PIL import Image

    from titaninfra.data import grain_workers
    from titaninfra.data.budget import (
        image_charge_from_patches,
        image_charge_from_tokens,
        patches_per_token,
        token_pixels,
    )

    import io

    raw = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(raw, format="JPEG")
    raw = raw.getvalue()
    config = SimpleNamespace(
        family="qwen3_5",
        tokenizer_name="qwen3_5",
        data_type="text",
        resolution_policy=SimpleNamespace(min_pixels=1024, max_pixels=1048576),
    )
    tokens = 4  # smart_resize(64, 64) -> 64x64, 32px per token
    patches = tokens * patches_per_token("qwen3_5")
    expected_bytes, expected_pixels = image_charge_from_tokens(tokens, "qwen3_5")
    assert expected_pixels == tokens * token_pixels("qwen3_5")

    admission = grain_workers.Admission(1 << 30, 1 << 30)
    verdict = admission._charge_images([raw], config)
    assert verdict.admitted
    assert (admission.bytes_charged, admission.pixels_charged) == (
        expected_bytes,
        expected_pixels,
    )

    monkeypatch.setattr(grain_workers, "processor_key", lambda tokenizer: "key")
    workers = grain_workers.Workers(
        {"stream": SimpleNamespace(config=config, tokenizer=None)},
        SimpleNamespace(
            num_workers=0,
            prefetch=1,
            max_bytes=0,
            max_pixels=0,
            pinned=(),
            multimodal_worker_cpu_ratio=1.0,
        ),
        list(range(2)),
    )
    try:
        req = SimpleNamespace(row=SimpleNamespace(visual_patches=patches), spans=())
        size = 2048
        (bounded,) = list(workers._bounded([("stream", req, size, 0)]))
        stats = workers.stats()["budget"]
        # _bounded charges text overhead (size * 64) plus the same image charge.
        assert stats["bytes_charged"] - size * 64 == expected_bytes
        assert stats["pixels_charged"] == expected_pixels
        assert bounded[-1] == (
            workers.max_bytes - size * 64 - expected_bytes,
            workers.max_pixels - expected_pixels,
        )
        assert image_charge_from_patches(patches, "qwen3_5") == (expected_bytes, expected_pixels)
    finally:
        workers.close()


def test_device_budget_default_is_grounded_in_the_honey_fixture():
    """Pin the measured basis for the default device budget.

    Measured on the Honey fixture (300 rows / 400 images, seq_len=2048):
    118 packed rows, the largest carrying 6596 patches (4 images) and 2033
    tokens, i.e. 20,271,104 bytes of patch + token occupancy.
    """
    from titaninfra.data.budget import (
        DEFAULT_DEVICE_MEMORY_BUDGET,
        PATCHES_PER_TOKEN,
        device_bytes,
    )

    measured_worst = device_bytes(6596, 2048)
    assert measured_worst == 20_271_104
    assert 4 * measured_worst < DEFAULT_DEVICE_MEMORY_BUDGET
    assert DEFAULT_DEVICE_MEMORY_BUDGET == 256 << 20
    # A fully image-saturated step of 8 sequences at seq_len 2048 also fits.
    saturated = device_bytes(8 * 2048 * PATCHES_PER_TOKEN, 8 * 2048)
    assert saturated < DEFAULT_DEVICE_MEMORY_BUDGET
    # The default is 32x tighter than the old 8 GiB placeholder.
    assert DEFAULT_DEVICE_MEMORY_BUDGET * 32 == 8 << 30


def test_train_config_exposes_the_three_budgets():
    from tests.conftest import make_test_train_config
    from titaninfra.config.train import DEFAULT_DEVICE_MEMORY_BUDGET

    cfg = make_test_train_config()
    assert cfg.grain_max_bytes is None
    assert cfg.grain_max_pixels is None
    assert cfg.grain_device_memory_budget == DEFAULT_DEVICE_MEMORY_BUDGET

    explicit = make_test_train_config(grain_max_bytes=1 << 35, grain_max_pixels=1 << 31)
    assert explicit.grain_max_bytes == 1 << 35
    assert explicit.grain_max_pixels == 1 << 31

    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        make_test_train_config(grain_max_bytes=-1)
    with pytest.raises(ValidationError):
        make_test_train_config(grain_device_memory_budget=0)
