"""Record-local image ownership in the unshifted no-pack queue."""

import pytest
import torch

from titaninfra.data.packer import PackMode, StreamingPacker, strategy_to_pack_mode


@pytest.mark.parametrize("patch_shape", [(8,), (40, 40, 3)])
def test_no_pack_keeps_multiple_images_and_weights_on_the_same_record(patch_shape):
    packer = StreamingPacker(seq_len=5, mode=strategy_to_pack_mode("no_pack"))
    grids = [(1, 1, 2), (1, 1, 1)]
    pixels = torch.cat([torch.full((2, *patch_shape), 0.25), torch.full((1, *patch_shape), 0.75)])
    tokens = [(8, -100, 0.0), (9, -100, 0.0), (9, -100, 0.0), (9, -100, 0.0), (2, 2, 0.5), (3, 3, 1.0)]
    packer.add_document(tokens, images=(pixels, grids))
    # A producer may reuse its grid list while the first record is still queued.
    grids.clear()
    packer.add_document([(12, -100), (13, 13)])
    last = torch.full((1, *patch_shape), 0.5)
    packer.add_document([(9, -100), (15, 15)], images=(last, [(1, 1, 1)]))

    first, text, third = packer.flush_all()
    assert first.input_ids == [8, 9, 9, 9, 2, 3]
    assert first.labels == [-100, -100, -100, -100, 2, 3]
    assert first.loss_weights == [0, 0, 0, 0, 0.5, 1]
    assert first.positions == list(range(6))
    assert first.grid_thw == [(1, 1, 2), (1, 1, 1)]
    assert torch.equal(first.pixel_values, pixels)
    assert text.input_ids == [12, 13]
    assert text.grid_thw is text.pixel_values is text.loss_weights is None
    assert third.input_ids == [9, 15] and third.loss_weights is None
    assert third.grid_thw == [(1, 1, 1)]
    assert torch.equal(third.pixel_values, last)
    assert packer.get_total_tokens_seen() == 10
    assert packer._image_buffer == []
    assert list(packer.flush_ready()) == []


def test_no_pack_partial_flush_and_reset_do_not_replay_media():
    packer = StreamingPacker(seq_len=3, mode=PackMode.NONE)
    for i in range(3):
        packer.add_document([(9, -100), (i, i)], images=(torch.full((1, 2), i), [(1, 1, 1)]))
    first = next(packer.flush_ready())
    assert first.input_ids == [9, 0]
    second = next(packer.flush_all())
    assert second.input_ids == [9, 1] and torch.all(second.pixel_values == 1)
    packer.reset()
    packer.add_document([(40, 40), (41, 41)], images=(None, []))
    (text,) = packer.flush_all()
    assert text.input_ids == [40, 41] and text.pixel_values is text.grid_thw is None
    assert packer._image_buffer == []


@pytest.mark.parametrize(
    "length, pixels, grids, reason",
    [
        (2, None, [(1, 1, 1)], "supplied together"),
        (2, torch.ones(1, 3), [], "supplied together"),
        (2, torch.ones(1, 3), None, "supplied together"),
        (2, torch.ones(1, 3), [(1, 1)], "invalid image grid"),
        (2, torch.ones(1, 3), [(1, 0, 1)], "invalid image grid"),
        (2, torch.ones(1, 3), [(1, -1, -1)], "invalid image grid"),
        (2, torch.ones(1, 3), [(1, 1.0, 1)], "invalid image grid"),
        (2, torch.ones(1, 3), [(1, True, 1)], "invalid image grid"),
        (2, torch.ones(()), [(1, 1, 1)], "image patch"),
        (2, torch.ones(2, 3), [(1, 1, 1)], "image patch"),
        (2, torch.ones(2, 3), [(1, 1, 1), (1, 1, 2)], "image patch"),
        (0, torch.ones(1, 3), [(1, 1, 1)], "image document"),
        (1, torch.ones(1, 3), [(1, 1, 1)], "image document"),
        (5, torch.ones(1, 3), [(1, 1, 1)], "oversized image document"),
    ],
)
def test_bad_media_does_not_commit_tokens_weights_or_patches(length, pixels, grids, reason):
    packer = StreamingPacker(seq_len=3, mode=PackMode.NONE)
    before = torch.full((1, 3), 0.25)
    after = torch.full((1, 3), 0.75)
    packer.add_document([(9, -100), (31, 31)], images=(before, [(1, 1, 1)]))
    with pytest.raises(ValueError, match=reason):
        packer.add_document([(9, -100, 0.0)] * length, images=(pixels, grids))
    assert packer.get_total_tokens_seen() == 2
    packer.add_document([(9, -100), (41, 41)], images=(after, [(1, 1, 1)]))
    a, b = packer.flush_ready()
    assert a.input_ids == [9, 31] and b.input_ids == [9, 41]
    assert a.loss_weights is b.loss_weights is None
    assert torch.equal(a.pixel_values, before) and torch.equal(b.pixel_values, after)
    assert packer._image_buffer == []
    assert list(packer.flush_all()) == []


def test_malformed_record_cannot_attach_to_next_weighted_sample():
    packer = StreamingPacker(seq_len=3, mode=PackMode.NONE)
    pixels = torch.ones(1, 2)
    with pytest.raises(ValueError, match="supplied together"):
        packer.add_document([(1, 1), (2, 2)], images=(pixels,))
    with pytest.raises(ValueError):
        packer.add_document([(9, -100), (3, 3, 0.5)], images=(pixels, [(1, 1, 1)]))
    packer.add_document([(i, i, i / 5) for i in range(6)])
    (text,) = packer.flush_all()
    assert text.input_ids == [0, 1, 2, 3]
    assert text.loss_weights == [0, 0.2, 0.4, 0.6]
    assert text.pixel_values is text.grid_thw is None
    assert packer.get_total_tokens_seen() == 6


def test_no_pack_text_still_truncates_and_full_sample_still_concatenates_images():
    packer = StreamingPacker(seq_len=3, mode=PackMode.NONE)
    packer.add_document([])
    packer.add_document([(i, i) for i in range(6)], images=(None, []))
    (text,) = packer.flush_all()
    assert text.input_ids == text.labels == text.positions == [0, 1, 2, 3]
    assert packer.get_total_tokens_seen() == 6
    assert text.pixel_values is text.grid_thw is None

    packed = StreamingPacker(seq_len=3, mode=strategy_to_pack_mode("full_sample"))
    packed.add_document([(9, -100), (1, 1)], images=(torch.ones(1, 3), [(1, 1, 1)]))
    packed.add_document([(9, -100), (2, 2)], images=(torch.zeros(2, 3), [(1, 1, 2)]))
    (sample,) = packed.flush_all()
    assert sample.positions == [0, 1, 0, 1]
    assert sample.grid_thw == [(1, 1, 1), (1, 1, 2)]
    assert sample.pixel_values[:, 0].tolist() == [1, 0, 0]
