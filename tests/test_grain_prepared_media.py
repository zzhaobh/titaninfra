"""Prepared media must replay the actual processor output without persisting pixels."""

import io
import json
from contextlib import closing
from copy import deepcopy
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from tests.test_grain_documents import jpeg
from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.config.image_budget import Inkling2ImageBudgetConfig
from titaninfra.data import grain_documents, grain_prepare
from titaninfra.data.cpu_affinity import available_cpus
from titaninfra.data.grain_documents import Occurrence
from titaninfra.data.grain_kimi_tokenizer import KimiProcessor
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.data.grain_packing import Span, Stream
from titaninfra.data.grain_preparation import encode_records, reuse_records
from titaninfra.data.grain_processors import Processor
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.data.grain_workers import Admission, Workers
from titaninfra.data.inkling2_tokenizer import MiniInterleavedText

_ASSETS = Path(__file__).parent / "fixtures/tokenizers"
_BYTES, _PIXELS = 16 << 20, 1 << 20


def _stream(tmp_path, row, family, tokenizer, **options):
    path = tmp_path / "images.parquet"
    pq.write_table(pa.Table.from_pylist([row]), path)
    config = StreamConfig(
        local=str(path),
        stream_id="visual",
        tokenizer_name=family,
        family=family,
        resolution_policy=ResolutionPolicy(min_pixels=1),
        **options,
    )
    return Stream(config, IndexedSource.from_stream(config), tokenizer, "local")


def _record(stream):
    (record,) = encode_records(stream, 512, max_bytes=_BYTES, max_pixels=_PIXELS)
    assert record["reason"] is None and record["live"]
    return json.loads(json.dumps(record))


def _read(stream, record=None):
    request = (Occurrence(stream.source.digest, stream.sid, 1, 7, 0),)
    process = None if record is None else partial(reuse_records, stream, [record])
    (result,) = stream._read(request, 512, admit=Admission(_BYTES, _PIXELS), process=process)
    return result


def _interleaved(tmp_path, family):
    root = str(_ASSETS / family)
    tokenizer = MiniInterleavedText(root) if family == "inkling2_loop" else KimiProcessor(root, False)()
    row = dict(id=0, text_segments=["a", "b", "c"], images=[jpeg("red"), jpeg("blue")], image_positions=[1, 2])
    return _stream(tmp_path, row, family, tokenizer, data_type="text", add_bos_eos=True)


def _inline_delivery(stream):
    cfg = GrainLoader.Config(
        streams=[stream.config], processors=[], asset_files=[], label_vocab_size=200058, num_workers=0
    )
    sid = stream.sid
    request = (Occurrence(stream.source.digest, sid, 1, 7, 0),)
    with closing(Workers({sid: stream}, cfg, available_cpus()[:1])) as pool:
        ((probe,),) = pool.ordered([(sid, request, 512, None)])
        assert probe.reason is None and probe.patches > 0
        spans = (Span(probe.occurrence, probe.digest, 0, probe.length),)
        ref = stream.reference(0, spans, 512, probe.labels - probe.first, probe.patches)
        # Observe only delivery so work during preparation or probing cannot mask a skipped decode.
        with patch.object(grain_documents, "preprocess_image", wraps=grain_documents.preprocess_image) as process:
            (batch,) = pool.ordered([(sid, ref, 512, cfg.pad_id)])
        assert [call.args[0] for call in process.call_args_list] == [jpeg("red"), jpeg("blue")]
        cache = pool.stats()["cache"][sid]
        assert cache["materialization"] == "streaming"
        assert cache["offline_records"] == cache["offline_rows"] == 0
        return probe, batch, cache["offline_media_checks"]


@pytest.mark.parametrize("family", ["inkling2_loop", "kimi_vl"])
def test_inline_workers_audit_media_and_still_materialize_live_pixels(tmp_path, monkeypatch, family):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source = tmp_path / "source"
    source.mkdir()
    stream = _interleaved(source, family)
    probe, (raw, labels, seal), checks = _inline_delivery(stream)
    assert checks == 0
    assert grain_prepare.prepare(stream, 512, 0)["count"] == 1
    actual, (batch, targets, signature), checks = _inline_delivery(stream)
    assert checks > 0 and actual == probe
    assert signature == seal and torch.equal(targets, labels)
    assert batch.keys() == raw.keys() and batch["grid_thw"] == raw["grid_thw"]
    assert len(batch["pixel_values"]) == probe.patches
    for key in raw.keys() - {"grid_thw"}:
        assert torch.equal(batch[key], raw[key]), key


@pytest.mark.parametrize("family", ["inkling2_loop", "kimi_vl"])
def test_interleaved_media_keeps_source_order_and_exact_native_layout(tmp_path, family):
    stream = _interleaved(tmp_path, family)
    record = _record(stream)
    oracle, actual = _read(stream), _read(stream, record)
    assert actual.digest == oracle.digest != record["digest"]
    doc = actual.document
    assert doc.tokens == oracle.document.tokens
    assert torch.equal(doc.images[0], oracle.document.images[0])
    sources, layout = record["media"]["inputs"], record["media"]["layout"]
    assert [im["sha256"] for im in sources["images"]] == [sha256(jpeg(c)).hexdigest() for c in ("red", "blue")]
    assert [tuple(span["grid_thw"]) for span in layout] == doc.images[1]
    assert sum(span["patches"] for span in layout) == doc.images[0].shape[0]
    for image, span in zip(sources["images"], layout, strict=True):
        assert image["size"] == [64, 32]
        start, size = span["pad_start"], span["visual_tokens"]
        assert image["estimated_tokens"] == size
        assert doc.tokens[start : start + size] == [(sources["pad_id"], -100)] * size


def test_source_order_and_invalid_patch_count_fail_before_processing(tmp_path, monkeypatch):
    stream = _interleaved(tmp_path, "inkling2_loop")
    record = _record(stream)

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected live decode of incompatible metadata")

    monkeypatch.setattr("titaninfra.data.grain_preparation.process_window", unexpected)
    swapped = deepcopy(record)
    swapped["media"]["inputs"]["images"].reverse()
    with pytest.raises(ValueError, match="media source"):
        _read(stream, swapped)
    record["media"]["layout"][0]["patches"] += 1
    with pytest.raises(ValueError, match="media grid"):
        _read(stream, record)


def test_wrong_grid_with_same_patch_count_fails_against_live_processor(tmp_path):
    stream = _interleaved(tmp_path, "inkling2_loop")
    record = _record(stream)
    span = record["media"]["layout"][0]
    assert span["grid_thw"] == [1, 1, 2]
    span["grid_thw"] = [1, 2, 1]
    with pytest.raises(ValueError, match="media layout"):
        _read(stream, record)


def test_message_metadata_keeps_source_size_and_live_budgeted_grid(tmp_path):
    png = io.BytesIO()
    Image.new("RGB", (80, 80), "green").save(png, format="PNG")
    image = {"type": "image", "source": {"type": "bytes", "data": png.getvalue()}}
    row = dict(
        messages=[
            {"role": "user", "blocks": [image, {"type": "text", "text": "Which color?"}]},
            {"role": "assistant", "blocks": [{"type": "text", "text": "Green."}]},
        ]
    )
    family = "inkling2_loop"
    stream = _stream(
        tmp_path,
        row,
        family,
        Processor(str(_ASSETS / family), True, family)(),
        data_type="messages",
        sft_mask_mode="manual",
        image_budget=Inkling2ImageBudgetConfig(max_tokens_per_image=1, max_tokens_total=1),
    )
    record = _record(stream)
    assert _read(stream, record).digest == _read(stream).digest
    (source,) = record["media"]["inputs"]["images"]
    (span,) = record["media"]["layout"]
    assert source["size"] == [80, 80]
    assert span["grid_thw"] == [1, 1, 1] and span["visual_tokens"] == 1
