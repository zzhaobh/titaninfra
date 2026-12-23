"""Exercise the local Geometry3K prompt source on small, real Parquet shards."""

import base64
import hashlib
import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from titaninfra.rl import vision
from titaninfra.rl.datasets import geometry3k
from titaninfra.rl.trainer import _resolve_dataset_iterator


def _row(problem="<image>Find x.", color="red", answer="3"):
    png = io.BytesIO()
    Image.new("RGB", (56, 28), color).save(png, "PNG")
    return {"problem": problem, "images": [{"bytes": png.getvalue(), "path": None}], "answer": answer}


@pytest.fixture
def rows():
    first = _row("Given <image> find x.", answer=r"2 \sqrt { 221 }")
    validation = _row(color="green")
    test = _row(color="blue")
    return {
        "train": [first, test, first, validation, _row(), _row("<image>Find y.")],
        "validation": [validation],
        "test": [test],
    }


def _write(root, rows):
    data = root / "data"
    data.mkdir()
    pins = {}
    for split, records in rows.items():
        shard = data / f"{split}-00000-of-00001.parquet"
        pq.write_table(pa.Table.from_pylist(records), shard)
        pins[split] = len(records), hashlib.sha256(shard.read_bytes()).hexdigest()
    return pins


def test_native_prompt_preserves_image_position_bytes_and_raw_gold(tmp_path, rows, monkeypatch):
    pins = _write(tmp_path, rows)
    monkeypatch.setattr(geometry3k, "_SPLITS", pins)
    (sample,) = _resolve_dataset_iterator(
        "titaninfra.rl.datasets.geometry3k:tasks", {"path": str(tmp_path), "max_samples": 1}
    )
    assert sample.sample_id == "geometry3k:train:0"
    raw = rows["train"][0]["images"][0]["bytes"]
    assert sample.metadata["source"] == "hiyouga/geometry3k"
    assert sample.metadata["revision"] == "fd21e533e1e50d0662a2bf7b223e60511bd5f8b7"
    assert sample.metadata["split"] == "train"
    assert sample.metadata["ordinal"] == 0
    assert sample.metadata["answer"] == r"2 \sqrt { 221 }"
    assert sample.metadata["image_sha256"] == hashlib.sha256(raw).hexdigest()
    assert sample.metadata["parquet_sha256"] == pins["train"][1]
    assert sample.messages == (
        {
            "role": "user",
            "blocks": [
                {"type": "text", "text": "Given "},
                {"type": "image", "source": {"type": "base64", "data": base64.b64encode(raw).decode("ascii")}},
                {"type": "text", "text": " find x.\nGive your final answer in \\boxed{...}."},
            ],
        },
    )
    messages = [dict(sample.messages[0])]
    (rendered,) = vision.prepare_images(messages)
    assert rendered.length == 2
    assert messages[0]["blocks"][1]["text"].count("<|media_pad|>") == 2


def test_dedup_uses_both_fields_prefers_heldout_and_keeps_source_order(tmp_path, rows, monkeypatch):
    pins = _write(tmp_path, rows)
    monkeypatch.setattr(geometry3k, "_SPLITS", pins)
    train = list(geometry3k.tasks(path=str(tmp_path)))
    assert [s.sample_id for s in train] == ["geometry3k:train:0", "geometry3k:train:4", "geometry3k:train:5"]
    assert len({s.metadata["content_sha256"] for s in train}) == 3
    (validation,) = geometry3k.tasks(path=str(tmp_path), split="validation")
    assert validation.sample_id == "geometry3k:validation:0"
    assert validation.messages[0]["blocks"][0]["type"] == "image"
    assert validation.metadata["content_sha256"] not in {s.metadata["content_sha256"] for s in train}
    report = json.loads(json.dumps(geometry3k.audit(str(tmp_path))))
    assert report["sample_ids"] == {
        "train": [s.sample_id for s in train],
        "validation": [validation.sample_id],
        "test": ["geometry3k:test:0"],
    }
    assert report["splits"]["train"] == {"rows": 6, "sha256": pins["train"][1]}
    assert [(e["sample_id"], e["reason"], e["duplicate_of"]) for e in report["exclusions"]] == [
        ("geometry3k:train:1", "heldout_overlap", "geometry3k:test:0"),
        ("geometry3k:train:2", "train_duplicate", "geometry3k:train:0"),
        ("geometry3k:train:3", "heldout_overlap", "geometry3k:validation:0"),
    ]
    assert report["exclusions"][1]["content_sha256"] == train[0].metadata["content_sha256"]
    assert list(geometry3k.tasks(path=str(tmp_path), max_samples=2)) == train[:2]
    with pytest.raises(ValueError, match="max_samples"):
        list(geometry3k.tasks(path=str(tmp_path), max_samples=4))


@pytest.mark.parametrize("kwargs", [{"split": "test"}, {"split": "dev"}, {"max_samples": True}, {"max_samples": 0}])
def test_invalid_selection_rejected_before_io(tmp_path, kwargs):
    with pytest.raises(ValueError, match="split|max_samples"):
        list(geometry3k.tasks(path=str(tmp_path), **kwargs))


def test_local_shards_cannot_override_production_pins(tmp_path, rows):
    _write(tmp_path, rows)
    with pytest.raises(ValueError, match="SHA256"):
        list(geometry3k.tasks(path=str(tmp_path)))


@pytest.mark.parametrize("failure", ["missing", "SHA256", "rows"])
def test_heldout_pin_failure_stops_training_before_first_prompt(tmp_path, rows, monkeypatch, failure):
    if failure == "missing":
        rows.pop("test")
    pins = _write(tmp_path, rows)
    pins["test"] = (2 if failure == "rows" else 1, pins["test"][1] if failure == "rows" else "0" * 64)
    monkeypatch.setattr(geometry3k, "_SPLITS", pins)
    with pytest.raises(
        FileNotFoundError if failure == "missing" else ValueError, match=failure if failure != "missing" else "test"
    ):
        next(geometry3k.tasks(path=str(tmp_path), max_samples=1))


@pytest.mark.parametrize(
    "bad",
    [
        {"problem": "Find x."},
        {"problem": " <image> "},
        {"problem": "<image>Find <image>x."},
        {"answer": " "},
        {"answer": None},
        {"images": []},
        {"images": [None]},
        {"images": [{"bytes": None, "path": "/not/an/allowed/input.png"}]},
        {"images": [{"bytes": b"not a PNG"}]},
        {"images": _row()["images"] * 2},
    ],
)
def test_bad_tail_row_rejected_even_when_only_first_prompt_requested(tmp_path, rows, monkeypatch, bad):
    rows["train"][-1].update(bad)
    monkeypatch.setattr(geometry3k, "_SPLITS", _write(tmp_path, rows))
    with pytest.raises(ValueError, match="geometry3k:train:5"):
        next(geometry3k.tasks(path=str(tmp_path), max_samples=1))


def test_heldout_overlap_fails_closed(tmp_path, rows, monkeypatch):
    rows["test"] = rows["validation"]
    monkeypatch.setattr(geometry3k, "_SPLITS", _write(tmp_path, rows))
    with pytest.raises(ValueError, match="heldout"):
        geometry3k.audit(str(tmp_path))


def test_conflicting_duplicate_gold_fails_closed(tmp_path, rows, monkeypatch):
    rows["train"][2] = dict(rows["train"][0], answer="7")
    monkeypatch.setattr(geometry3k, "_SPLITS", _write(tmp_path, rows))
    with pytest.raises(ValueError, match="conflicting"):
        geometry3k.audit(str(tmp_path))
