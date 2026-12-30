"""Exercise the training view of converted sources and whole-example SFT admission."""

import json
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.test_grain_format_load import step
from tests.test_grain_loader import build, config, qwen
from titaninfra.config import StreamConfig
from titaninfra.data.grain_documents import process_window
from titaninfra.data.grain_loader import _evaluation
from titaninfra.data.grain_packing import Stream
from titaninfra.data.grain_plan import Planner
from titaninfra.data.grain_records import bundle_root, convert
from titaninfra.data.grain_sources import IndexedSource
from titaninfra.data.grain_workers import _open_stream


@pytest.mark.parametrize("fmt", ["jsonl", "parquet", "lance"])
def test_payload_is_a_logical_training_source_across_resume(tmp_path, fmt):
    src = tmp_path / "raw.jsonl"
    # Leading '~' needs escaping in JSONL. Heterogeneous metadata needs the
    # lossless key/value representation in Arrow.
    # Each pair accounts for the loader's exact budget of five input tokens.
    rows = [dict(text="~abc" if i % 2 else "~ab", extra=i if i % 2 else "a") for i in range(8)]
    src.write_text("".join(json.dumps(row) + "\n" for row in rows))
    root = tmp_path / f"converted data.{fmt}"
    report = convert(src, root, stream_id="x")
    assert report.encoding == ("escaped" if fmt == "jsonl" else "columns")
    assert bundle_root(src) is None
    assert (
        bundle_root(root) == bundle_root(report.data_path) == bundle_root(report.data_path.as_uri()) == root.resolve()
    )
    stream = StreamConfig(
        local=str(root), stream_id="x", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack"
    )
    payload = stream.model_copy(update={"local": str(report.data_path)})
    view = _open_stream(payload)
    assert view.digest == report.source_id
    assert [row.data for row in view.take([2, 1, 2])] == [rows[2], rows[1], rows[2]]
    with (
        closing(build(config(stream, weighted=True))) as initial,
        closing(build(config(payload, weighted=True))) as resumed,
    ):
        first = step(initial)
        resumed.load_state_dict(first[-1])
        assert step(initial) == step(resumed)


def test_payload_rejects_mismatched_identity_and_corruption(tmp_path):
    src = tmp_path / "raw.jsonl"
    src.write_text('{"text":"~hello"}\n')
    root = tmp_path / "out.jsonl"
    path = convert(src, root, stream_id="train").data_path
    stream = StreamConfig(local=str(path), tokenizer_name="test", stream_id="train")
    for updates in ({"stream_id": "other"}, {"split": "validation"}):
        with pytest.raises(ValueError, match="conflicts with bundle"):
            _open_stream(stream.model_copy(update=updates))
    with pytest.raises(ValueError, match="payload path"):
        bundle_root(path.with_name("stray.jsonl"))
    path.write_text('{"text":"broken"}\n')
    with pytest.raises(ValueError, match="bundle physical snapshot"):
        _open_stream(stream)
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "count": 9}))
    with pytest.raises(ValueError, match="checksum"):
        _open_stream(stream)


@pytest.mark.parametrize("strategy", ["no_pack", "full_sample"])
def test_sft_train_and_validation_exclude_whole_conversations(tmp_path, caplog, strategy):
    def turn(answer):
        return json.dumps(
            [
                dict(role="user", blocks=[dict(type="text", text="question")]),
                dict(role="assistant", weight=0.25, blocks=[dict(type="text", text=answer)]),
            ]
        )

    path = tmp_path / "chat.parquet"
    pq.write_table(pa.table({"messages": [turn("a"), turn("private " * 512), turn("a")]}), path)
    cfg = StreamConfig(
        local=str(path),
        stream_id="chat",
        data_type="messages",
        tokenizer_name="qwen3",
        pack_strategy=strategy,
        sft_mask_mode="manual",
        choose=2,
    )
    stream = Stream(cfg, IndexedSource.from_stream(cfg), qwen(), "qwen")
    (gold,) = process_window(stream.source.take([0]), cfg, stream.tokenizer, seq_len=512, epoch=0, start_ordinal=0)
    assert gold.reason is None
    doc = gold.document
    width = len(doc) * 2 + 3
    docs_per_row = 2 if strategy == "full_sample" else 1
    target = (len(doc) * docs_per_row - 1) * (2 // docs_per_row)
    caplog.clear()
    planner = Planner([stream], seq_len=width, target=target, shuffle=False)
    assert [d.occurrence.index for d in planner.selection["chat"]] == [0, 2]
    assert [d.reason for d in planner.exclusions["chat"]] == ["overlength"]
    update = planner.plan()
    assert update.global_trajectories == 2
    assert [s.occurrence.index for ref in planner.refs for s in ref.spans] == [0, 2]
    assert any(f"Grain {strategy} dropping overlength" in m and "index=1" in m for m in caplog.messages)
    assert "private" not in caplog.text
    caplog.clear()
    validation = list(_evaluation([stream], size=width, repeat=False, window=2))
    assert [r.spans for r in validation] == [r.spans for r in planner.refs]
    assert any(f"Grain {strategy} dropping overlength" in m and "index=1" in m for m in caplog.messages)
    assert "private" not in caplog.text
    for ref in validation:
        packed = doc * docs_per_row
        batch, labels = stream.materialize(ref, width, pad_id=0)
        n = len(packed) - 1
        assert batch["input"][:n].tolist() == [t[0] for t in packed[:-1]]
        assert batch["positions"].tolist() == (list(range(len(doc))) * docs_per_row)[:-1] + [-1] * (width - n)
        assert batch["padding_mask"].tolist() == [False] * n + [True] * (width - n)
        assert labels.tolist() == [t[1] for t in packed[1:]] + [-100] * (width - n)
        assert batch["loss_weights"].tolist() == [t[2] for t in packed[1:]] + [0.0] * (width - n)
        assert ref.row.loss_tokens == labels.ne(-100).sum().item()
    planner.ack(update)
    assert planner.plan() is None


def test_remote_parquet_local_cache_never_defines_a_bundle(tmp_path):
    root = tmp_path / "origin"
    folder = root / "train"
    folder.mkdir(parents=True)
    pq.write_table(pa.table({"text": ["abcd", "efgh"]}), folder / "rows.parquet")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "manifest.json").write_text("unrelated local file")
    stream = StreamConfig(
        local=str(cache),
        remote=root.as_uri(),
        split="train",
        stream_id="x",
        tokenizer_name="test",
        add_bos_eos=False,
        pack_strategy="no_pack",
    )
    source = _open_stream(stream)
    assert [row.data["text"] for row in source.take([1, 0, 1])] == ["efgh", "abcd", "efgh"]
    with pytest.raises(ValueError, match="JSONL requires local"):
        _open_stream(stream.model_copy(update={"remote": (root / "raw.jsonl").as_uri()}))


def test_full_sample_text_limit_precedes_quota_and_validation(tmp_path):
    from dataclasses import replace

    from tests.test_grain_plan import stream as text_stream

    stream = text_stream(tmp_path, ["abcde", "abcdef", "vwxyz"], choose=2, pack_strategy="full_sample")
    opts = dict(seq_len=4, target=4, shuffle=False, shared_metadata_dir=tmp_path / "shared")
    first = Planner([stream], **opts)
    assert [(d.occurrence.index, d.reason) for d in first.exclusions["a"]] == [(1, "overlength")]
    assert [d.occurrence.index for d in first.selection["a"]] == [0, 2]
    assert first.main_steps == 2
    first.ack(first.plan())
    restored = Planner([stream], **opts, snapshot=first.snapshot())
    assert restored.plan() == first.plan()
    assert first.refs == restored.refs
    assert [r.spans[0].occurrence.index for r in _evaluation([stream], size=4, repeat=False, window=1)] == [0, 2]
    with pytest.raises(ValueError, match="admitted=2 quota=3"):
        Planner([replace(stream, config=stream.config.model_copy(update={"choose": 3}))], **opts)
    no_pack = replace(
        stream,
        config=StreamConfig(
            local=stream.config.local,
            stream_id="a",
            tokenizer_name="test",
            add_bos_eos=False,
            pack_strategy="no_pack",
            choose=2,
        ),
    )
    with pytest.raises(ValueError, match="oversized"):
        Planner([no_pack], **opts)


def test_full_sample_text_cursor_keeps_original_admission(tmp_path):
    from tests.test_grain_plan import stream as text_stream
    from titaninfra.data.grain_packing import digest

    stream = text_stream(tmp_path, ["abcde", "abcdef", "vwxyz"], pack_strategy="full_sample")
    options = dict(seq_len=4, target=4, steps=2, shuffle=False, window=1)
    first = Planner([stream], **options)
    first.ack(first.plan())
    checkpoint = first.snapshot()
    assert checkpoint["text_admission"] == "full_sample-v1"
    resumed = Planner([stream], **options, snapshot=checkpoint)
    assert resumed.plan() == first.plan()
    assert resumed.refs[0].spans[0].occurrence.index == 2
    resumed.ack(resumed.plan())
    assert resumed.audit["a"] == {"overlength": 1}

    # The historical first row exactly filled the buffer. The old cursor
    # stopped before even probing the oversized second record.
    legacy = dict(checkpoint)
    del legacy["checksum"], legacy["text_admission"]
    with pytest.raises(ValueError, match="snapshot drift"):
        Planner([stream], **options, snapshot=dict(legacy, checksum=digest(legacy)))
    legacy["key"] = digest(("grain-v2", [(stream.identity, 1.0)], 4, 4, "strict", 0, False, 0, 2, {}))
    legacy["checksum"] = digest(legacy)
    restored = Planner([stream], **options, snapshot=legacy)
    assert restored.snapshot() == legacy
    again = Planner([stream], **options, snapshot=restored.snapshot())
    with pytest.raises(ValueError, match="oversized"):
        again.plan()
