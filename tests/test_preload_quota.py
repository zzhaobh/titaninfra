"""Finite plans own admission, packing and the unpadded global row sequence."""

import io
import json
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from titaninfra.config import ResolutionPolicy, StreamConfig
from titaninfra.data.preload_quota import build_quota_plan


class Text:
    def __init__(self):
        self.calls = []

    def encode(self, text, *, add_bos, add_eos):
        assert not add_bos and not add_eos
        self.calls.append(text)
        return list(map(ord, text))


def stream(path, texts, *, strategy="no_pack", **kwargs):
    path.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts))
    return StreamConfig(local=str(path), add_bos_eos=False, pack_strategy=strategy, **kwargs)


def options(seq_len=8, global_batch_size=4, **kwargs):
    return dict(seq_len=seq_len, global_batch_size=global_batch_size, shuffle=False, shuffle_seed=42) | kwargs


def test_plan_reuses_admission_and_distinguishes_occurrences(tmp_path):
    tok = Text()
    texts = ["abc", "", "defg", "ef"]
    cfg = stream(tmp_path / "records.jsonl", texts, repeat=1.5)
    plan = build_quota_plan([cfg], tok, None, **options())
    (meta,) = plan.streams
    assert meta.admitted == (0, 2, 3)
    assert meta.exclusions == {"empty": 1}
    assert (meta.files, meta.source_records, meta.packed_rows, meta.first_exhaustion) == (1, 4, 5, 1)
    assert [(o.epoch, o.ordinal, o.index) for o in meta.selected] == [
        (0, 0, 0),
        (0, 2, 2),
        (0, 3, 3),
        (1, 0, 0),
        (1, 1, 2),
    ]
    assert all(row.completed == 1 for row in plan.rows)
    assert plan.rows[0].item is plan.rows[3].item
    assert plan.rows[0].spans[0].digest != plan.rows[3].spans[0].digest
    assert not plan.has_images and not plan.has_weights
    assert plan.to_dict() == {"digest": plan.digest, "steps": 2, "padding_rows": 3}
    assert deepcopy(plan) is plan
    plan.validate([cfg], **options())
    with pytest.raises(ValueError, match="recipe"):
        plan.validate([cfg], **options(shuffle_seed=1))
    assert tok.calls == texts


def test_split_record_debits_only_on_its_last_row(tmp_path):
    cfg = stream(tmp_path / "train.jsonl", ["abcdefghij", "xyz"], strategy="hard_truncate", choose=1)
    opts = options(4, 1, preserve_mtp_targets=True)
    plan = build_quota_plan([cfg], Text(), None, **opts)
    assert plan.steps == 2 and plan.padding_rows == 0
    assert plan.streams[0].first_exhaustion is None
    assert [(r.completed, r.spans[0].start, r.spans[0].stop) for r in plan.rows] == [(0, 0, 5), (1, 5, 10)]
    for row, targets in zip(plan.rows, ("bcde", "ghij"), strict=True):
        assert row.item[1].tolist() == list(map(ord, targets))
        assert row.input_tokens == row.loss_tokens == row.item[0]["mtp_final_position"] == 4
    cfg = stream(tmp_path / "bad.jsonl", ["abcdef"], strategy="hard_truncate", choose=1)
    with pytest.raises(ValueError, match="short terminal suffix"):
        build_quota_plan([cfg], Text(), None, **opts)


def test_packed_selection_and_identity(tmp_path):
    cfg = stream(tmp_path / "a.jsonl", ["ab", "cde", "xyz"], strategy="full_sample", choose=2)
    other = stream(tmp_path / "b.jsonl", ["ba", "edc"], strategy="full_sample", choose=2)
    opts = options(4, 2)
    plan = build_quota_plan([cfg, other], Text(), None, **opts)
    assert sorted(r.stream for r in plan.rows) == [0, 1]
    assert all(r.completed == len(r.spans) == 2 for r in plan.rows)
    assert plan.digest == build_quota_plan([cfg, other], Text(), None, **opts).digest
    changed = options(4, 2, shuffle=True)
    assert plan.digest != build_quota_plan([cfg, other], Text(), None, **changed).digest
    alias = cfg.model_copy(update={"stream_id": "alias"})
    with pytest.raises(ValueError, match="duplicate physical selection"):
        build_quota_plan([cfg, alias], Text(), None, **opts)


@pytest.mark.parametrize("visual", [False, True])
def test_mini_messages_keep_shifted_targets_and_original_pixels(tmp_path, visual):
    from titaninfra.engine.grain import Processor

    tokenizer = Processor(str(Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"), True)()
    user = [dict(type="text", text="question")]
    if visual:
        buf = io.BytesIO()
        Image.new("RGB", (41, 43), "red").save(buf, "PNG")
        user.append(dict(type="image", source=dict(type="bytes", data=buf.getvalue())))
    messages = [
        dict(role="user", blocks=user),
        dict(role="assistant", blocks=[dict(type="text", text="answer")]),
    ]
    path = tmp_path / "examples.parquet"
    pq.write_table(pa.Table.from_pylist([{"messages": messages}]), path)
    cfg = StreamConfig(
        local=str(path),
        family="inkling2_loop",
        tokenizer_name="inkling2_loop",
        data_type="messages",
        pack_strategy="full_sample",
        choose=1,
        resolution_policy=ResolutionPolicy(min_pixels=1) if visual else None,
    )
    plan = build_quota_plan([cfg], None, tokenizer, **options(2048))
    (row,) = plan.rows
    inputs, labels = row.item
    assert row.completed == 1 and plan.padding_rows == 3
    assert 0 < row.loss_tokens == int(labels.ne(-100).sum()) < row.input_tokens
    assert labels[-1].item() == 200006
    assert plan.has_images is visual
    if visual:
        assert inputs["pixel_values"].shape[0] == 4
        assert inputs["input"].eq(200054).any()
