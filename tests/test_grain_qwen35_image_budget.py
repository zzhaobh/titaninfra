"""Qwen3.5 image messages must fit before either worker path decodes pixels."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.data.test_split_decode import (
    _binary_image_block,
    _image_block,
    _jpeg,
    _qwen_config,
    _vision_tokenizer,
    _window_images,
)
from titaninfra.data import grain_documents, grain_workers
from titaninfra.data.budget import BYTES_PER_PIXEL
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_packing import Stream
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.data.grain_workers import Admission

_BYTES = 8 << 20


def _turn(*images):
    return [
        {"role": "user", "blocks": [*images, {"type": "text", "text": "q"}]},
        {"role": "assistant", "blocks": [{"type": "text", "text": "a"}]},
    ]


def _stream(tmp_path, *rows):
    path = tmp_path / "chat.parquet"
    pq.write_table(pa.Table.from_pylist([dict(id=i, messages=row) for i, row in enumerate(rows)]), path)
    config = _qwen_config(path)
    stream = Stream(config, IndexedSource.from_stream(config), _vision_tokenizer(), "local")
    request = tuple(Occurrence(stream.source.digest, stream.sid, 0, i, i) for i in range(len(rows)))
    return stream, request


def _split(stream, request, limits):
    local = {stream.sid: stream}
    job = stream.sid, request, 512, None, limits
    windows = grain_workers._prepare_split_windows(stream, (request,), limits, 512)
    text = grain_workers._split_text_run(local, job, windows)
    images = _window_images(local, job, windows)
    return grain_workers._split_finish_run(local, job, text, images)


def test_parquet_binary_jpegs_are_charged_once_and_bad_image_isolated(tmp_path):
    stream, request = _stream(
        tmp_path,
        _turn(_binary_image_block(_jpeg("red", (64, 64))), _binary_image_block(_jpeg("blue"))),
        _turn(_binary_image_block(b"broken jpeg")),
        _turn(_binary_image_block(_jpeg("green"))),
    )
    assert grain_workers._is_split_stream(stream.config)
    limits = _BYTES, 64 * 64 + 2 * 64 * 32
    budget = Admission(*limits)
    serial = stream._read(request, 512, admit=budget)
    assert budget.pixels == 0
    assert [item.reason for item in serial] == [None, "invalid_image", None]
    assert serial[0].document.images[1] == [(1, 4, 4), (1, 2, 4)]
    assert serial[0].document.images[0].shape[0] == 24
    pad = stream.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert [label for token, label in serial[0].document.tokens if token == pad] == [-100] * 6
    expected = stream._probe_outcomes(serial, stream.boundaries())
    assert _split(stream, request, limits) == expected
    assert stream.probe(request[:1], expected[0].length - 2)[0].reason == "overlength"


def test_history_and_custom_key_charge_only_the_retained_images():
    config = _qwen_config("fixture").model_copy(update={"max_turns": 1, "messages_key": "chat"})
    first = _turn(_image_block(_jpeg("red", (256, 256))))
    last = _turn(_image_block(_jpeg("blue")))
    data = {"chat": json.dumps(first + last)}
    budget = Admission(_BYTES, 64 * 32)
    assert budget.admit(data, config).admitted
    assert budget.pixels == 0
    assert grain_documents.message_image_sources(data, config, seq_len=512) == [_jpeg("blue")]


@pytest.mark.parametrize("size", [(16, 16), (128, 128)])
def test_source_and_resized_extent_must_both_fit_before_decode(size, tmp_path, monkeypatch):
    stream, request = _stream(tmp_path, _turn(_binary_image_block(_jpeg("red", size))))
    config = stream.config.model_copy(update={"resolution_policy": {"min_pixels": 1024, "max_pixels": 1024}})
    stream = Stream(config, stream.source, stream.tokenizer, stream.assets)
    row = stream.source.take([0])[0]
    raw = Admission(_BYTES, 0)
    raw.charge(row.data)
    pixels = max(size[0] * size[1], 32 * 32)
    total = raw.bytes_charged + pixels * BYTES_PER_PIXEL
    exact = Admission(total, pixels)
    assert exact.admit(row.data, config).admitted
    assert exact.remaining == exact.pixels == 0

    def fail(*args, **kwargs):
        pytest.fail("image decoded before enforcing the window budget")

    monkeypatch.setattr(grain_documents, "preprocess_image", fail)
    for limits in ((total - 1, pixels), (_BYTES, pixels - 1)):
        verdict = Admission(*limits).admit(row.data, config)
        assert verdict.fatal and verdict.reason == "raw or resized media budget"
        with pytest.raises(ValueError, match="budget"):
            stream._read(request, 512, admit=Admission(*limits))
        with pytest.raises(ValueError, match="budget"):
            _split(stream, request, limits)
