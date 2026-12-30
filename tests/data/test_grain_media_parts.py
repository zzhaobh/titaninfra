"""An executor may finish images in any order. The native row still owns delivery."""

import pickle
from dataclasses import replace

import pytest
import torch

from tests.data.test_split_decode import (
    _assert_outcome_equal,
    _binary_image_block,
    _image_block,
    _interleaved_config,
    _jpeg,
    _qwen_config,
    _rows,
    _vision_tokenizer,
)
from titaninfra.config import Inkling2ImageBudgetConfig
from titaninfra.data import grain_documents as docs
from titaninfra.data.error_wire import unpack_error
from titaninfra.data.grain_sources import RawRow
from titaninfra.data.multimodal.image_processor import preprocess_image


def _pair(layout):
    first, last = _jpeg("red", (64, 32)), _jpeg("blue", (32, 64))
    if layout in ("messages", "mini"):
        cfg = _qwen_config("fixture")
        if layout == "mini":
            cfg = cfg.model_copy(update={"family": "inkling2_loop", "tokenizer_name": "inkling2_loop"})
        data = _rows()[1].data
        data["messages"][0]["blocks"].extend([_image_block(first), _binary_image_block(last)])
    else:
        cfg = _interleaved_config()
        data = {"id": "pair", "image_sizes": [[64, 32], {"width": 32, "height": 64}]}
        if layout == "mml":
            data.update(metadata={"mml_text": "q[IMG_0][IMG_1]a"}, media=[{"media_bytes": x} for x in (first, last)])
        else:
            data.update(text_segments=["q", "a"], images=[first, last], image_positions=[1, 1])
    row = RawRow("snap", 4, data)
    occurrence = docs.Occurrence(row.digest, cfg.resolve_stream_id(), 2, 7, row.index)
    return row, occurrence, cfg


def _finish(row, cfg, tokenizer, image):
    occ = image.occurrence
    if cfg.data_type == "text":
        text = docs.split_interleaved_text_row(row, occ, cfg)
        return docs.split_interleaved_finish(cfg, tokenizer, occ, text.business_id, text, image, seq_len=512)
    text = docs.split_text_row(row, occ, cfg, tokenizer, 512)
    return docs.split_finish_window(cfg, tokenizer, [[occ]], [[text]], [[image]], 512)[0][0]


@pytest.mark.parametrize("layout", ["messages", "interleaved", "mml"])
def test_out_of_order_images_match_whole_document(layout):
    row, occ, cfg = _pair(layout)
    tokenizer = _vision_tokenizer()
    (expected,) = docs.process_window([row], cfg, tokenizer, seq_len=512, epoch=2, start_ordinal=7)
    assert expected.reason is None and len(expected.document.images[1]) == 2
    parts = docs.split_image_parts(row, occ, cfg, 512)
    tasks = list(parts.tasks())
    assert [task.index for task in tasks] == [0, 1]
    assert [task.size for task in tasks] == row.data.get("image_sizes", [None, None])
    assert all(task.occurrence == occ and isinstance(task.raw, bytes) for task in tasks)
    # Exercise the original local process-pool transport without passing a stream or a window.
    tasks = pickle.loads(pickle.dumps(tasks))
    image = docs.join_image_parts(parts, (docs.decode_image_task(task, cfg) for task in reversed(tasks)))
    assert image.error is None
    _assert_outcome_equal(_finish(row, cfg, tokenizer, image), expected)


def test_mini_keeps_native_pixel_transform_and_patch_order():
    row, occ, cfg = _pair("mini")
    parts = docs.split_image_parts(row, occ, cfg, 512)
    tasks = list(parts.tasks())
    assert len(tasks) == 2
    image = docs.join_image_parts(parts, (docs.decode_image_task(task, cfg) for task in reversed(tasks)))
    assert image.error is None
    for task, (pixels, grid) in zip(tasks, image.decoded, strict=True):
        reference, grid_thw = preprocess_image(task.raw, family="inkling2_loop")
        assert torch.equal(grid, grid_thw) and grid.dtype == torch.int64
        assert torch.equal(pixels, reference) and pixels.dtype == torch.float32


def test_text_only_and_invalid_message_rows_keep_native_disposition():
    cfg = _qwen_config("fixture")
    tokenizer = _vision_tokenizer()
    rows = _rows()[1:]
    serial = docs.process_window(rows, cfg, tokenizer, seq_len=512, epoch=2, start_ordinal=7)
    assert [out.reason for out in serial] == [None, "invalid_image", "invalid_messages", "invalid_sample"]
    for row, expected in zip(rows, serial, strict=True):
        parts = docs.split_image_parts(row, expected.occurrence, cfg, 512)
        tasks = list(parts.tasks())
        assert len(tasks) == int(expected.reason == "invalid_image")
        image = docs.join_image_parts(parts, (docs.decode_image_task(t, cfg) for t in tasks))
        if expected.reason is None:
            assert image.decoded == [] and image.error is None
        _assert_outcome_equal(_finish(row, cfg, tokenizer, image), expected)


def test_first_source_error_wins_even_if_it_completes_last(monkeypatch):
    row, occ, cfg = _pair("interleaved")
    row.data["image_sizes"][0] = [1, 1]
    row.data["images"][1] = b"bad"
    parts = docs.split_image_parts(row, occ, cfg, 512)
    results = [docs.decode_image_task(task, cfg) for task in parts.tasks()]
    assert [str(unpack_error(result[2][1])) for result in results] == ["image_size", "invalid_image"]
    image = docs.join_image_parts(parts, reversed(results))
    assert str(unpack_error(image.error)) == "image_size"
    assert _finish(row, cfg, _vision_tokenizer(), image).reason == "image_size"

    # Serial execution can still stop before opening the second medium.
    seen = []
    decode = docs._decode

    def record(raw, config, size):
        seen.append(raw)
        return decode(raw, config, size)

    monkeypatch.setattr(docs, "_decode", record)
    serial = docs.split_interleaved_image_row(row, occ, cfg)
    assert str(unpack_error(serial.error)) == "image_size"
    assert seen == row.data["images"][:1]


def test_bad_interleaved_layout_dispatches_nothing():
    row, occ, cfg = _pair("mml")
    row.data["metadata"]["mml_text"] = "q[IMG_1][IMG_0]a"
    parts = docs.split_image_parts(row, occ, cfg, 512)
    assert not list(parts.tasks())
    assert str(unpack_error(docs.join_image_parts(parts, []).error)) == "image_order"


def test_destination_and_delivery_are_bound_to_one_draw():
    row, occ, cfg = _pair("messages")
    with pytest.raises(ValueError, match="occurrence"):
        docs.split_image_parts(row, occ._replace(index=5), cfg, 512)
    parts = docs.split_image_parts(row, occ, cfg, 512)
    with pytest.raises(ValueError, match="stream"):
        docs.decode_image_task(next(parts.tasks()), cfg.model_copy(update={"stream_id": "other"}))
    first, second = [docs.decode_image_task(task, cfg) for task in parts.tasks()]
    with pytest.raises(ValueError, match="occurrence"):
        docs.join_image_parts(parts, [first, (occ._replace(epoch=3), 1, second[2])])
    with pytest.raises(ValueError, match="missing"):
        docs.join_image_parts(parts, [second])
    for bad in (0, -1, 2, True):
        with pytest.raises(ValueError, match="index"):
            docs.join_image_parts(parts, [first, (occ, bad, second[2])])
    for invalid in ((None, None), (second[2][0], ("error",))):
        with pytest.raises(ValueError, match="invalid image task result"):
            docs.join_image_parts(parts, [first, (occ, 1, invalid)])


def test_unsupported_inputs_are_rejected_before_dispatch():
    row, occ, cfg = _pair("mini")
    with pytest.raises(ValueError, match="JSONL"):
        docs.split_image_parts(replace(row, source_format="jsonl"), occ, cfg, 512)
    budget = cfg.model_copy(update={"image_budget": Inkling2ImageBudgetConfig()})
    with pytest.raises(ValueError, match="image_budget requires whole-row"):
        docs.split_image_parts(row, occ, budget, 512)


def test_decoder_fault_is_not_reclassified_as_a_bad_sample(monkeypatch):
    row, occ, cfg = _pair("messages")
    parts = docs.split_image_parts(row, occ, cfg, 512)

    def fail(*_):
        raise RuntimeError("decoder worker failed")

    monkeypatch.setattr(docs, "_decode", fail)
    image = docs.join_image_parts(parts, (docs.decode_image_task(task, cfg) for task in parts.tasks()))
    with pytest.raises(RuntimeError, match="decoder worker failed"):
        _finish(row, cfg, _vision_tokenizer(), image)
