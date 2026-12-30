"""RecordV1 path changes at committed finite Grain cursors."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests import test_grain_finite_text_tail as text
from tests import test_grain_record_loader as chat
from tests import test_grain_record_workers as vision
from titaninfra.data.grain_records import convert
from titaninfra.engine.grain import bind_bundle


def _bound(cfg, path, *, split=None):
    """Exercise the recipe entry point without supplying a stream ID or split."""
    (stream,) = cfg.streams
    entry = stream.model_copy(update={"local": str(path), "stream_id": None, "split": None})
    bound = bind_bundle(entry)
    assert (bound.stream_id, bound.split) == (stream.stream_id, split)
    return replace(cfg, streams=[bound])


def test_text_restart_across_formats_keeps_partial_record_and_shifted_tail(tmp_path):
    cfg = text._source(tmp_path, ["ABCDEFG", "", "HIJKLMNOPQRSTU", "VWXYZab", "unused"], choose=3)
    root = tmp_path / "first.parquet"
    convert(cfg.streams[0].local, root, stream_id="x")
    payload = convert(root, tmp_path / "second copy.lance").data_path
    selected = "ABCDEFGHIJKLMNOPQRSTUVWXYZab"
    rows = [selected[i : i + 5] for i in range(0, len(selected), 5)]
    with text.build(_bound(cfg, root), 4) as reader:
        text._consume(reader, rows[:2])
        text._consume(reader, rows[2:4])
        cursor = reader.state_dict()
        assert json.loads(cursor["data_plan"])["occurrences"]["x"]["partial_tokens"] == 13
        expected = text._consume(reader, rows[4:])
        final = reader.state_dict()
    with pytest.raises(ValueError, match="local requires a filesystem path"):
        _bound(cfg, payload.as_uri())
    with text.build(_bound(cfg, payload), 4) as resumed:
        resumed.load_state_dict(cursor)
        actual = text._consume(resumed, rows[4:])
        assert actual == expected
        assert resumed.state_dict() == final
        assert resumed.prepare_step() is None
        assert resumed.terminal_audit["totals"]["trained"] == [22, 22, 0]


def test_message_quota_excludes_overlength_and_zero_supervision_before_restart(tmp_path):
    source = tmp_path / "source"
    (source / "train").mkdir(parents=True)
    cfg, admitted = chat._text(source / "train", choose=8)
    path = Path(cfg.streams[0].local)
    rows = path.read_text().splitlines()
    # The fixture already contains one overlength conversation. Neither it
    # nor a fully masked reply may displace the eighth supervised example.
    masked = [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4", "weight": 0},
    ]
    rows.insert(2, json.dumps({"id": "masked", "messages": masked}))
    path.write_text("\n".join(rows) + "\n")
    root = tmp_path / "chat.parquet"
    payload = convert(source, root, split="train", stream_id="chat").data_path
    with chat._reader(_bound(cfg, payload, split="train")) as reader:
        assert reader.main_steps == 2
        chat._consume(reader, admitted[:4], 0)
        cursor = reader.state_dict()
        expected, _ = chat._consume(reader, admitted[4:], 1)
        final = reader.state_dict()
        assert json.loads(final["data_plan"])["occurrences"]["chat"]["excluded"] == 2
    with chat._reader(_bound(cfg, root, split="train")) as resumed:
        resumed.load_state_dict(cursor)
        actual, _ = chat._consume(resumed, admitted[4:], 1)
        assert actual == expected
        assert resumed.state_dict() == final
        assert resumed.prepare_step() is None
    for mismatch in ({"split": "validation"}, {"stream_id": "other"}):
        with pytest.raises(ValueError, match="conflicts with bundle"):
            bind_bundle(cfg.streams[0].model_copy(update={"local": str(payload), **mismatch}))


def test_inline_image_payload_restores_original_pixels_and_labels(tmp_path):
    source = tmp_path / "images.parquet"
    cfg = vision._config(source, "choose")
    tokenizer = cfg.processors[0]()
    root = tmp_path / "pictures.jsonl"
    bundle = convert(source, root, stream_id="diagrams")
    assert bundle.encoding == "escaped"
    # Compare the collated inputs (including pixels and grids) and shifted
    # labels to the original binary Parquet, independently of cursor identity.
    with vision._open(cfg, tokenizer, workers=0) as raw:
        first, second = (vision._advance(raw)[-1] for _ in range(2))
    with vision._open(_bound(cfg, root), tokenizer, workers=0) as reader:
        assert vision._advance(reader)[-1] == first
        cursor = reader.state_dict()
        expected = vision._advance(reader)
        assert expected[-1] == second
        final = reader.state_dict()
    with vision._open(_bound(cfg, bundle.data_path), tokenizer, workers=0) as resumed:
        resumed.load_state_dict(cursor)
        assert vision._advance(resumed) == expected
        assert resumed.state_dict() == final
        assert resumed.prepare_step() is None
