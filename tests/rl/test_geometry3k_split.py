"""The sealed Geometry3K adapter reads exactly one synthetic shard per request."""

import base64
import hashlib
import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from titaninfra.rl.datasets import geometry3k
from titaninfra.rl.trainer import _resolve_dataset_iterator, _skip_samples

_DATASET = "titaninfra.rl.datasets.geometry3k:split_tasks"


def test_sealed_exclusions_are_bound_to_the_audited_shards():
    assert geometry3k.GEOMETRY3K_DATASET == "hiyouga/geometry3k"
    assert geometry3k.GEOMETRY3K_REVISION == "fd21e533e1e50d0662a2bf7b223e60511bd5f8b7"
    assert geometry3k._SPLITS == {
        "train": (2101, "83f540e29dea49f6a7ef4e6e09cb79b79d3c0f975dfd742c669f863038045de9"),
        "validation": (300, "5fc4781a84c089e4cdbb3f020f30f4819d11bc314e92642c18501ad58e47689e"),
        "test": (601, "86d76af5feffd642dac209acb9ea31ecbd6b0fdcd87004f501c272a39eabdb5c"),
    }
    assert geometry3k._TRAIN_EXCLUSIONS == {
        "geometry3k:train:867": "geometry3k:test:231",
        "geometry3k:train:1033": "geometry3k:train:289",
    }


def test_dist_muon_recipe_uses_isolated_paths_and_full_validation():
    from examples.rl.kimi_geometry3k_dist_muon import build_config

    config = build_config()
    assert config.generator.seed == config.rollout.seed == config.evaluation.seed == 0
    assert config.environment.dataset == config.evaluation.dataset == _DATASET
    assert config.environment.dataset_kwargs["split"] == "train"
    assert config.evaluation.dataset_kwargs["split"] == "validation"
    assert config.evaluation.sample_count == 300
    assert geometry3k.is_geometry3k_dataset(_DATASET)
    assert geometry3k.is_geometry3k_dataset("titaninfra.rl.datasets.geometry3k:tasks")
    for invalid in (None, [], _DATASET + ".other", " " + _DATASET, "other.geometry3k:tasks"):
        assert not geometry3k.is_geometry3k_dataset(invalid)


def _synthetic_rows(split):
    buf = io.BytesIO()
    Image.new("RGB", (4, 3), "green").save(buf, format="PNG")
    images = [{"bytes": buf.getvalue()}]
    count = 2101 if split == "train" else 300
    rows = [{"images": images, "problem": f"Q{i}<image>?", "answer": f" {i} "} for i in range(count)]
    if split == "train":
        rows[1033] = rows[289].copy()
    return rows


def _single_shard(root, monkeypatch, split, rows):
    data = root / "data"
    data.mkdir()
    shard = data / f"{split}-00000-of-00001.parquet"
    pq.write_table(pa.Table.from_pylist(rows), shard)
    sha = hashlib.sha256(shard.read_bytes()).hexdigest()
    monkeypatch.setitem(geometry3k._SPLITS, split, (len(rows), sha))
    read = geometry3k._rows
    calls = []

    def checked_rows(directory, requested):
        assert (directory, requested) == (root, split)
        calls.append(requested)
        return read(directory, requested)

    monkeypatch.setattr(geometry3k, "_rows", checked_rows)
    return calls, sha


def test_task_pair_pins_selected_order_without_reading_heldout(tmp_path, monkeypatch):
    from examples.rl.kimi_geometry3k_dist_muon import build_config
    from titaninfra.config.task_pair import uses_task_pair_binding
    from titaninfra.rl.task_pair import resolve_task_pair, verify_task_pair

    calls, sha = _single_shard(tmp_path, monkeypatch, "train", _synthetic_rows("train"))
    config = build_config()
    ids = ["geometry3k:train:41", "geometry3k:train:7"]
    config.environment.dataset_kwargs.update(path=str(tmp_path), train_ids=ids)
    config.evaluation.dataset_kwargs.update(path=str(tmp_path))
    assert uses_task_pair_binding(config)
    pair = resolve_task_pair(config)
    assert calls == ["train"]
    assert pair.content["sample_ids"] == ids
    assert pair.content["splits"]["train"]["sha256"] == sha
    assert len(pair.content["evaluation"]["sample_ids"]) == 300
    config.environment.dataset_kwargs["train_ids"] = ids[::-1]
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_task_pair(config, pair.digest)
    assert calls == ["train", "train"]


@pytest.mark.parametrize("case", ["duplicate", "wrong_split", "legacy_limit", "mixed_reader", "wrong_reward"])
def test_split_pair_rejects_inconsistent_config_before_io(case):
    from examples.rl.kimi_geometry3k_dist_muon import build_config
    from titaninfra.config import RLConfig

    data = build_config().model_dump()
    kwargs = data["environment"]["dataset_kwargs"]
    if case == "duplicate":
        kwargs["train_ids"] = ["geometry3k:train:41"] * 2
    elif case == "wrong_split":
        kwargs["train_ids"] = ["geometry3k:validation:1"]
    elif case == "legacy_limit":
        kwargs["max_samples"] = 16
    elif case == "mixed_reader":
        data["evaluation"]["dataset"] = "titaninfra.rl.datasets.geometry3k:tasks"
    else:
        data["rubric"]["fn"] = "titaninfra.rl.gym:image_qa_reward"
    with pytest.raises(ValueError, match="task pair"):
        RLConfig.model_validate(data)


@pytest.mark.parametrize("split", ["train", "validation"])
def test_only_requested_shard_is_opened_once_in_original_order(tmp_path, monkeypatch, split):
    rows = _synthetic_rows(split)
    calls, sha = _single_shard(tmp_path, monkeypatch, split, rows)
    samples = list(_resolve_dataset_iterator(_DATASET, {"path": str(tmp_path), "split": split}))
    assert calls == [split]
    ordinals = [i for i in range(2101) if i not in (867, 1033)] if split == "train" else list(range(300))
    assert [s.sample_id for s in samples] == [f"geometry3k:{split}:{i}" for i in ordinals]
    assert len({s.metadata["content_sha256"] for s in samples}) == len(ordinals)
    sample = samples[-1]
    i = ordinals[-1]
    raw = rows[i]["images"][0]["bytes"]
    image_sha = hashlib.sha256(raw).hexdigest()
    identity = json.dumps([f"Q{i}<image>?", image_sha], separators=(",", ":"))
    assert sample.metadata == {
        "source": "hiyouga/geometry3k",
        "revision": "fd21e533e1e50d0662a2bf7b223e60511bd5f8b7",
        "split": split,
        "ordinal": i,
        "answer": f" {i} ",
        "image_sha256": image_sha,
        "parquet_sha256": sha,
        "content_sha256": hashlib.sha256(identity.encode()).hexdigest(),
    }
    blocks = sample.messages[0]["blocks"]
    assert blocks[0] == {"type": "text", "text": f"Q{i}"}
    assert base64.b64decode(blocks[1]["source"]["data"], validate=True) == raw
    assert blocks[2]["text"] == "?\nGive your final answer in \\boxed{...}."


def test_screened_train_cursor_is_finite_and_preserves_original_ids(tmp_path, monkeypatch):
    _single_shard(tmp_path, monkeypatch, "train", _synthetic_rows("train"))
    ids = ["geometry3k:train:2100", "geometry3k:train:289", "geometry3k:train:0"]
    kwargs = {"path": str(tmp_path), "split": "train", "train_ids": ids}
    samples = _resolve_dataset_iterator(_DATASET, kwargs)
    assert next(samples).sample_id == ids[0]
    _skip_samples(samples, 1, _DATASET)
    assert next(samples).sample_id == ids[2]
    assert list(samples) == []
    with pytest.raises(RuntimeError, match="only 3 samples"):
        _skip_samples(_resolve_dataset_iterator(_DATASET, kwargs), 4, _DATASET)


def test_validation_duplicate_cannot_shrink_the_denominator(tmp_path, monkeypatch):
    rows = _synthetic_rows("validation")
    rows[-1] = rows[0].copy()
    _single_shard(tmp_path, monkeypatch, "validation", rows)
    with pytest.raises(ValueError, match="unexpected duplicate"):
        geometry3k.split_tasks(path=str(tmp_path), split="validation")


@pytest.mark.parametrize(
    "split, ids",
    [
        ("test", None),
        ("validation", ["geometry3k:validation:0"]),
        ("train", []),
        ("train", "geometry3k:train:0"),
        ("train", [0]),
        ("train", ["geometry3k:train:0", "geometry3k:train:0"]),
        ("train", ["geometry3k:train:00"]),
        ("train", ["geometry3k:train:-1"]),
        ("train", ["geometry3k:train:867"]),
        ("train", ["geometry3k:train:1033"]),
        ("train", ["geometry3k:train:2101"]),
        ("train", ["geometry3k:validation:0"]),
        ("train", ["geometry3k:test:231"]),
    ],
)
def test_invalid_selection_rejected_before_io(tmp_path, monkeypatch, split, ids):
    monkeypatch.setattr(geometry3k, "_rows", lambda *_: pytest.fail("unexpected shard read"))
    with pytest.raises(ValueError, match="split|train_ids"):
        geometry3k.split_tasks(path=str(tmp_path), split=split, train_ids=ids)


@pytest.mark.parametrize("failure", ["wrong_id", "wrong_answer", "extra_duplicate", "invalid_tail", "wrong_pin"])
def test_bad_shard_stops_even_a_one_prompt_selection(tmp_path, monkeypatch, failure):
    rows = _synthetic_rows("train")
    if failure == "wrong_id":
        rows[1033] = rows[288].copy()
    elif failure == "wrong_answer":
        rows[1033]["answer"] = "different"
    elif failure == "extra_duplicate":
        rows[-1] = rows[867].copy()
    elif failure == "invalid_tail":
        rows[-1]["answer"] = ""
    _single_shard(tmp_path, monkeypatch, "train", rows)
    if failure == "wrong_pin":
        monkeypatch.setitem(geometry3k._SPLITS, "train", (2101, "0" * 64))
    with pytest.raises(ValueError, match="duplicate|nonempty answer|SHA256"):
        geometry3k.split_tasks(path=str(tmp_path), split="train", train_ids=["geometry3k:train:0"])
