"""Charge the larger of the decoded source and resized grid before dispatch."""

from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from tests.data.test_split_decode import _jpeg, _vision_tokenizer
from tests.multimodal.test_kimi_image_processor import _png
from tests.test_grain_documents import TextTokenizer
from tests.test_grain_prepared_media import _stream
from titaninfra.config import StreamConfig
from titaninfra.data import grain_documents
from titaninfra.data.budget import BYTES_PER_PIXEL
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_kimi_tokenizer import KimiProcessor
from titaninfra.data.grain_workers import Admission, _prepare_split_windows


@pytest.mark.parametrize("family,side", [("qwen3_5", 32), ("kimi_vl", 28)])
@pytest.mark.parametrize("source_side", [1024, 16])
@pytest.mark.parametrize("mml", [False, True], ids=["segments", "mml"])
def test_interleaved_decode_limits(tmp_path, monkeypatch, family, side, source_side, mml):
    raw = _jpeg("red", (source_side, source_side))
    if mml:
        row = dict(
            id=0, metadata={"mml_text": "q[IMG_0]a"},
            media=[{"media_bytes": raw}], image_sizes=[[source_side, source_side]],
        )
    else:
        row = dict(id=0, text_segments=["q", "a"], images=[raw], image_positions=[1])
    tokenizer = (
        KimiProcessor(str(Path(__file__).parent / "fixtures/tokenizers/kimi_vl"), False)()
        if family == "kimi_vl" else TextTokenizer(_vision_tokenizer())
    )
    stream = _stream(tmp_path, row, family, tokenizer, data_type="text")
    policy = dict(min_pixels=side**2, max_pixels=side**2)
    config = stream.config.model_copy(update={"resolution_policy": policy})
    stream = replace(stream, config=config, continuous_interleaved=True)
    request = (Occurrence(stream.source.digest, stream.sid, 0, 0, 0),)
    pixels = max(source_side, side) ** 2
    header = Admission(1 << 20, 0)
    header.charge(stream.source[0].data)
    total = header.bytes_charged + pixels * BYTES_PER_PIXEL
    exact = Admission(total, pixels)
    (outcome,) = stream._read(request, 64, admit=exact)
    assert outcome.reason is None and outcome.document.images[1] == [(1, 2, 2)]
    assert exact.remaining == exact.pixels == 0
    _prepare_split_windows(stream, (request,), (total, pixels), 64)

    def fail(*args, **kwargs):
        pytest.fail("decoded pixels before admission")

    monkeypatch.setattr(grain_documents, "preprocess_image", fail)
    for limits in ((total - 1, pixels), (total, pixels - 1)):
        with pytest.raises(ValueError, match="raw bytes or pixels budget"):
            stream._read(request, 64, admit=Admission(*limits))
        with pytest.raises(ValueError, match="raw bytes or pixels budget"):
            _prepare_split_windows(stream, (request,), limits, 64)


def test_kimi_custom_grid_message_charges_source_before_resize():
    cfg = StreamConfig(
        local="fixture", data_type="messages", family="kimi_vl",
        resolution_policy={"min_pixels": 784, "max_pixels": 784},
    )
    raw = _png(Image.new("RGB", (112, 112)))
    row = {"messages": [
        {"role": "user", "blocks": [{"type": "image", "source": {"type": "bytes", "data": raw}}]},
        {"role": "assistant", "blocks": [{"type": "text", "text": "a"}]},
    ]}
    header = Admission(1 << 20, 0)
    header.charge(row)
    total = header.bytes_charged + 112**2 * BYTES_PER_PIXEL
    assert Admission(total, 112**2 - 1).admit(row, cfg).fatal
    assert Admission(total - 1, 112**2).admit(row, cfg).fatal
    exact = Admission(total, 112**2)
    assert exact.admit(row, cfg).admitted
    assert exact.remaining == exact.pixels == 0
