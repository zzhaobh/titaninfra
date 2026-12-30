"""CPU coverage for the default Kimi-VL Instruct 398eede image contract."""

import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from PIL import Image, PngImagePlugin
from torchvision.transforms import functional as tf

from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data.budget import BYTES_PER_PIXEL, image_charge_from_tokens
from titaninfra.data.grain_documents import _decode
from titaninfra.data.grain_packing import Stream, digest
from titaninfra.data.grain_workers import Admission
from titaninfra.data.message_family import THINKING_2506
from titaninfra.data.multimodal.image_processor import estimate_image_tokens, preprocess_image
from titaninfra.data.multimodal.mm_collate import MMCollator
from titaninfra.data.schema import InvalidSampleError


def _png(image):
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _stream(family="kimi_vl", policy=None):
    return StreamConfig(
        local="fixture",
        stream_id="photos",
        data_type="messages",
        family=family,
        tokenizer_name="kimi_vl",
        resolution_policy=policy or ResolutionPolicy(),
    )


def _vision_input(pixels, grid, dtype):
    from titaninfra.models.kimi_k2_7 import model as kimi

    class Capture:
        patch_embed = SimpleNamespace(weight=torch.empty(1, dtype=dtype))
        merge_kernel_size = (2, 2)

        def __call__(self, values, *, grid_thw):
            assert torch.equal(grid_thw, grid[None])
            self.values = values
            return values.new_ones((len(values) // 4, 1))

    instance = SimpleNamespace(vision_encoder=Capture(), tok_embeddings=lambda x: torch.zeros(len(x), 1))
    ids = torch.tensor([1] + [163605] * (len(pixels) // 4) + [2])
    # The CPU fixture has no distributed mesh. Keep the local model's casting,
    # placeholder validation and vision scatter with a sentinel feature.
    with (
        patch.object(kimi, "maybe_gather_tp_input", lambda _, x: x),
        patch.object(kimi, "invariant_to_replicate", lambda x, _: x),
    ):
        embedded = kimi.KimiK25Model._prepare_multimodal_embeds(
            instance, ids, pixel_values=pixels, grid_thw=grid[None],
            special_tokens={"image_id": 163605, "video_id": 163605},
        )
    assert torch.equal(embedded[:, 0], ids.eq(163605).float())
    return instance.vision_encoder.values


@pytest.mark.parametrize("family", ["kimi_vl", THINKING_2506])
@pytest.mark.parametrize(
    ("width", "height", "h", "w"),
    [
        (1, 1, 2, 2),
        (28, 28, 2, 2),
        (29, 55, 4, 4),
        (56, 84, 6, 4),
        (896, 896, 64, 64),
        (897, 897, 66, 66),
        (910, 910, 64, 64),
        (1200, 900, 56, 76),
    ],
)
def test_default_grid_and_admission(family, width, height, h, w):
    raw = _png(Image.new("RGB", (width, height), (37, 123, 249)))
    cfg = _stream(family)
    pixels, grid = _decode(raw, cfg)
    assert grid.tolist() == [1, h, w]
    assert pixels.dtype == torch.float32 and pixels.shape == (h * w, 588)
    count = estimate_image_tokens(width, height, family=family)
    assert count == h * w // 4
    admission = Admission(1 << 30, 1 << 30)
    assert admission._charge_images([raw], cfg).admitted
    charged = max(width * height, h * w * 14**2)
    assert (admission.bytes_charged, admission.pixels_charged) == (charged * BYTES_PER_PIXEL, charged)


def test_kimi_compressed_source_must_fit_before_decode():
    raw = _png(Image.new("RGB", (2800, 2800)))
    assert len(raw) < 100_000
    block = {"type": "image", "source": {"type": "bytes", "data": raw}}
    row = {"messages": [
        {"role": "user", "blocks": [block]},
        {"role": "assistant", "blocks": [{"type": "text", "text": "answer"}]},
    ]}
    cfg = _stream()
    header = Admission(1 << 30, 0)
    header.charge(row)
    pixels = 2800**2
    total = header.bytes_charged + pixels * BYTES_PER_PIXEL
    with patch.object(PngImagePlugin.PngImageFile, "load", side_effect=AssertionError("decoded before admission")):
        for size, limit in ((total, 1_000_000), (total - 1, pixels)):
            verdict = Admission(size, limit).admit(row, cfg)
            assert verdict.fatal and verdict.reason == "raw or resized media budget"
        exact = Admission(total, pixels)
        assert exact.admit(row, cfg).admitted
        assert exact.remaining == exact.pixels == 0


@pytest.mark.parametrize(("size", "charged"), [((56, 28), 56 * 28), ((57, 28), 84 * 28)])
def test_kimi_one_grid_charge_includes_padding(size, charged):
    raw = _png(Image.new("RGB", size))
    exact = Admission(charged * BYTES_PER_PIXEL, charged)
    assert exact._charge_images([raw], _stream()).admitted
    assert exact.remaining == exact.pixels == 0
    assert Admission(1 << 30, charged - 1)._charge_images([raw], _stream()).fatal


def test_nondefault_kimi_and_qwen_keep_resized_budget():
    raw = _png(Image.new("RGB", (112, 112)))
    policy = ResolutionPolicy(min_pixels=784, max_pixels=3136)
    for family in ("kimi_vl", "qwen3_5"):
        cfg = SimpleNamespace(family=family, resolution_policy=policy)
        count = estimate_image_tokens(112, 112, family=family, min_pixels=784, max_pixels=3136)
        size, pixels = image_charge_from_tokens(count, family)
        assert pixels < 112**2
        exact = Admission(size, pixels)
        assert exact._charge_images([raw], cfg).admitted
        assert exact.remaining == exact.pixels == 0


def test_invalid_kimi_headers_and_geometry_remain_sample_rejections():
    # Invalid header, aspect ratio > 200 and grid width >= 512 patches.
    invalid = [b"bad", _png(Image.new("RGB", (201, 1))), _png(Image.new("RGB", (7141, 42)))]
    with patch.object(PngImagePlugin.PngImageFile, "load", side_effect=AssertionError("decoded invalid image")):
        for raw in invalid:
            assert Admission(0, 0)._charge_images([raw], _stream()).admitted
            with pytest.raises(InvalidSampleError):
                _decode(raw, _stream())
        with patch.object(Image, "MAX_IMAGE_PIXELS", 10):
            with pytest.raises(InvalidSampleError, match="invalid_image"):
                _decode(invalid[1], _stream())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("source", "resized", "pad"),
    [
        ((29, 17), (29, 17), (27, 11)),
        ((1120, 1120), (896, 896), (0, 0)),
        ((1120, 280), (1120, 280), (0, 0)),
    ],
)
def test_real_vision_boundary_matches_rgb_processor(tmp_path, dtype, source, resized, pad):
    # Exercise all byte values, ordered patches, and a nonuniform bicubic downsample.
    size = source[0] * source[1] * 3
    image = Image.frombytes("RGB", source, (bytes(range(256)) * ((size + 255) // 256))[:size])
    path = tmp_path / "image.png"
    path.write_bytes(_png(image))
    pixels, grid = preprocess_image(str(path), family="kimi_vl")
    original = pixels.clone()
    ref = tf.pad(image.resize(resized, Image.Resampling.BICUBIC), (0, 0, *pad))
    ref = tf.normalize(tf.to_tensor(ref), [0.5] * 3, [0.5] * 3)
    ref = ref.unfold(1, 14, 14).unfold(2, 14, 14).permute(1, 2, 0, 3, 4).reshape(-1, 3, 14, 14)
    actual = _vision_input(pixels, grid, dtype)
    assert actual.dtype == dtype and torch.equal(actual, ref.flatten(1).to(dtype))
    assert torch.equal(pixels, original)
    assert torch.equal(_vision_input(ref.flatten(1), grid, dtype), actual)


def test_nondefault_budget_keeps_existing_resize_and_bytes():
    image = Image.new("RGB", (112, 112), "blue")
    raw = _png(image)
    pixels, grid = preprocess_image(raw, family="kimi_vl", min_pixels=784, max_pixels=3136)
    batch_pixels, batch_grid = _decode(raw, _stream(policy=ResolutionPolicy(min_pixels=784, max_pixels=3136)))
    assert torch.equal(grid, batch_grid)
    assert batch_pixels.dtype == torch.float32
    assert torch.equal(batch_pixels, pixels.float().div(255).sub(0.5).div(0.5))
    assert grid.tolist() == [1, 4, 4]
    assert pixels.dtype == torch.uint8 and pixels.shape == (16, 588)
    assert torch.equal(
        pixels, torch.tensor([[0, 0, 255]], dtype=torch.uint8).repeat_interleave(196, dim=1).expand_as(pixels)
    )
    assert estimate_image_tokens(112, 112, family="kimi_vl", min_pixels=784, max_pixels=3136) == 4


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_budget_collation_preserves_scale_and_order(reverse):
    raw = _png(Image.new("RGB", (28, 28), (8, 76, 237)))
    normal, grid = preprocess_image(raw, family="kimi_vl")
    custom, other = preprocess_image(raw, family="kimi_vl", min_pixels=1)
    assert grid.tolist() == other.tolist() == [1, 2, 2]
    tok = SimpleNamespace(get_vocab=lambda: {"<|media_pad|>": 163605, "<|media_start|>": 163603})
    collate = MMCollator(tok, num_tokens_per_microbatch=6, max_context_length=3, pad_id=0)

    def item(pixels):
        data = {"input": torch.tensor([1, 163605, 2]), "grid_thw": [(1, 2, 2)], "pixel_values": pixels}
        return data, torch.tensor([-100, -100, 2])

    inputs = [item(normal), item(255 - custom)]
    if reverse:
        inputs.reverse()
    kw = collate(inputs).model_kwargs
    assert kw["special_tokens"] == {"image_id": 163605, "video_id": 163605, "media_start_id": 163603}
    assert kw["grid_thw"].tolist() == [[1, 2, 2]] * 2
    expected = [normal, (255 - custom).float().div(255).sub(0.5).div(0.5)]
    if reverse:
        expected.reverse()
    assert kw["pixel_values"].dtype == torch.float32
    assert torch.equal(kw["pixel_values"], torch.cat(expected))


def test_spatial_limit_precedes_pixel_decode_and_does_not_abort_admission():
    # 510 patches fit. Even padding 511 patches would reach the excluded 512.
    assert estimate_image_tokens(7140, 42, family="kimi_vl") == 510
    raw = _png(Image.new("RGB", (7141, 42), "white"))
    cfg = _stream()
    with pytest.raises(InvalidSampleError, match="spatial"):
        _decode(raw, cfg)
    with pytest.raises(InvalidSampleError, match="spatial"):
        estimate_image_tokens(7141, 42, family="kimi_vl")
    admission = Admission(1 << 30, 1 << 30)
    assert admission._charge_images([raw], cfg).admitted
    assert admission.pixels_charged == 0
    with pytest.raises(InvalidSampleError):
        preprocess_image(b"not an image", family="kimi_vl")


@pytest.mark.parametrize(
    ("family", "policy", "changed"),
    [
        ("kimi_vl", ResolutionPolicy(), True),
        (THINKING_2506, ResolutionPolicy(), True),
        ("kimi_vl", ResolutionPolicy(min_pixels=1), True),
        ("kimi_vl", None, False),
        ("qwen3_5", ResolutionPolicy(), False),
        ("inkling2_loop", ResolutionPolicy(), False),
    ],
)
def test_grain_identity_invalidates_only_kimi_image_streams(family, policy, changed):
    cfg = StreamConfig(
        local="fixture", stream_id="photos", data_type="messages", family=family, resolution_policy=policy
    )
    source = SimpleNamespace(digest="source")
    old = digest(
        (
            "photos",
            source.digest,
            "assets",
            cfg.replay_options(mode="json", exclude={"local", "remote", "cache_limit"}),
        )
    )
    stream = Stream(cfg, source, None, "assets")
    assert (stream.identity != old) == changed
