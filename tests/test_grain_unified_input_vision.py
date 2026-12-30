"""Validate interleaved document boundaries across native Grain worker paths."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from tests.data.test_split_decode import _window_images
from tests.test_grain_documents import jpeg
from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data import grain_workers as workers
from titaninfra.data.grain_documents import Occurrence, process_window
from titaninfra.data.grain_kimi_tokenizer import KimiProcessor
from titaninfra.data.grain_loader import _evaluation
from titaninfra.data.grain_packing import Stream
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.data.inkling2_tokenizer import MiniInterleavedText, MiniText

_ASSETS = Path(__file__).parent / "fixtures/tokenizers"
_LIMITS = (16 << 20, 1 << 20)


@pytest.fixture(params=["inkling2_loop", "kimi_vl"])
def stream(request, tmp_path):
    family = request.param
    root = _ASSETS / family
    if family == "inkling2_loop":
        tokenizer = MiniInterleavedText(str(root))
        plain = MiniText(str(root))
        assert workers.processor_key(plain) != workers.processor_key(tokenizer)
        assert tokenizer.encode("a", add_bos=True, add_eos=True) == plain.encode("a", add_bos=True, add_eos=True)
    else:
        tokenizer = KimiProcessor(str(root), False)()
    path = tmp_path / "images.parquet"
    rows = [
        dict(id=i, text_segments=["before", "after"], images=[jpeg(color)], image_positions=[1])
        for i, color in enumerate(("red", "blue"))
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    cfg = StreamConfig(
        local=str(path),
        stream_id="visual",
        tokenizer_name=family,
        family=family,
        data_type="text",
        resolution_policy=ResolutionPolicy(min_pixels=1),
        add_bos_eos=True,
    )
    return Stream(cfg, IndexedSource.from_stream(cfg), tokenizer, "local")


def _split(stream, request, size, *, pad=None, rejected=False, swap_images=False):
    local = {stream.sid: stream}
    job = (stream.sid, request, size, pad, _LIMITS)
    groups = workers._split_job_parts(job)[-1]
    windows = workers._prepare_split_windows(stream, groups, _LIMITS, size)
    if rejected:
        windows[0][-1][0] = "unsupported medium"
    text = workers._split_text_run(local, job, windows)
    images = _window_images(local, job, windows)
    if swap_images:
        images[0].reverse()
    return workers._split_finish_run(local, job, text, images)


def _occurrences(stream):
    return tuple(Occurrence(stream.source.digest, stream.sid, 0, i, i) for i in range(2))


def test_interleaved_admission_rejects_drift_and_preserves_other_rows(stream):
    req = _occurrences(stream)
    length = stream.probe(req, 512)[0].length
    assert length > 2
    for size, reason in ((length - 1, None), (length - 2, "overlength")):
        actual = _split(stream, req, size)
        assert actual == stream.probe(req, size)
        assert [probe.reason for probe in actual] == [reason, reason]
    with pytest.raises(ValueError, match="native occurrence drift"):
        _split(stream, req, 512, swap_images=True)
    rejected, kept = _split(stream, req, 512, rejected=True)
    assert rejected.reason == "unsupported medium" and rejected.length == 0
    assert kept == stream.probe(req, 512)[1]


def test_packed_interleaved_inputs_shift_masks_and_reset_positions(stream):
    rows = stream.source.take([0, 1])
    outcomes = process_window(rows, stream.config, stream.tokenizer, seq_len=512, epoch=0, start_ordinal=0)
    assert [outcome.reason for outcome in outcomes] == [None, None]
    first, second = [outcome.document for outcome in outcomes]
    assert not torch.equal(first.images[0], second.images[0])
    tokens = first.tokens + second.tokens
    size = len(tokens) - 1
    (ref,) = _evaluation([stream], size=size, repeat=False, window=2)
    assert [s.occurrence.index for s in ref.spans] == [0, 1]
    output, labels, seal = _split(stream, ref, size, pad=0)
    assert seal == stream.materialize(ref, size, pad_id=0, sealed=True)[2]
    assert output["input"].tolist() == [t[0] for t in tokens[:-1]]
    assert labels.tolist() == [t[1] for t in tokens[1:]]
    assert output["positions"].tolist() == list(range(len(first.tokens))) + list(range(len(second.tokens) - 1))
    assert not output["padding_mask"].any()
    assert output["grid_thw"] == first.images[1] + second.images[1]
    assert torch.equal(output["pixel_values"], torch.cat([first.images[0], second.images[0]]))
    image_id = 200054 if stream.config.family == "inkling2_loop" else 163605
    assert sum(t[0] == image_id for t in tokens) > 0
    assert all(label == -100 for token, label in tokens if token == image_id)
    assert ref.row.loss_tokens == labels.ne(-100).sum().item()


def test_split_rejects_supervised_image_placeholder(stream, monkeypatch):
    from titaninfra.data import grain_documents

    build = grain_documents._build_interleaved_doc

    def broken(*args, **kwargs):
        doc = build(*args, **kwargs)
        image_id = 200054 if stream.config.family == "inkling2_loop" else 163605
        index = next(i for i, (token, _) in enumerate(doc.tokens) if token == image_id)
        doc.tokens[index] = (image_id, image_id)
        return doc

    monkeypatch.setattr(grain_documents, "_build_interleaved_doc", broken)
    req = _occurrences(stream)
    actual = _split(stream, req, 512)
    assert actual == stream.probe(req, 512)
    assert [probe.reason for probe in actual] == ["image_span", "image_span"]


def test_split_rejects_short_document_and_wrong_tokenizer(stream):
    from dataclasses import replace

    from titaninfra.data.grain_documents import SplitInterleavedImage, SplitInterleavedText, split_interleaved_finish

    occ = _occurrences(stream)[0]
    text = SplitInterleavedText(occ, 0, segments=[], positions=[])
    image = SplitInterleavedImage(occ, decoded=[])
    config = stream.config.model_copy(update={"add_bos_eos": False})
    result = split_interleaved_finish(config, stream.tokenizer, occ, 0, text, image, seq_len=512)
    assert result.document is None and result.reason == "too_short"
    wrong_family = config.model_copy(update={"family": "qwen3_5", "tokenizer_name": "qwen3_5"})
    with pytest.raises(ValueError, match="image family and tokenizer mismatch"):
        split_interleaved_finish(wrong_family, stream.tokenizer, occ, 0, text, image, seq_len=512)
    with pytest.raises(ValueError, match="native occurrence drift"):
        split_interleaved_finish(config, stream.tokenizer, occ, 0, replace(text, business_id=1), image, seq_len=512)
