import json
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from titaninfra.config import StreamConfig
from titaninfra.data.grain_packing import Stream
from titaninfra.data.grain_plan import Planner
from titaninfra.data.grain_sources import IndexedSource


class Text:
    def encode(self, text, *, add_bos, add_eos):
        return list(map(ord, text))


@pytest.fixture
def stream(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    pq.write_table(pa.table({"text": ["abc", "", "def"], "id": [0, 1, 2]}), root / "x.parquet")
    c = StreamConfig(
        local=str(root), stream_id="a", tokenizer_name="test", add_bos_eos=False, repeat=1.5, pack_strategy="no_pack"
    )
    return Stream(c, IndexedSource.from_stream(c), Text(), "assets")


def plan(a, directory, **opts):
    return Planner([a], seq_len=3, target=2, calibration=1, metadata_dir=directory, **opts)


def test_finite_replay(tmp_path, stream, monkeypatch):
    root = tmp_path / "meta"
    reference = plan(stream, None)
    calls = []
    take = IndexedSource.take

    def count(self, indices, **kw):
        calls.extend(indices)
        return take(self, indices, **kw)

    monkeypatch.setattr(IndexedSource, "take", count)
    cold = plan(stream, root, window=1)
    assert len(calls) == 4
    calls.clear()
    cold.ack(cold.plan())
    warm = plan(stream, root, window=2, snapshot=cold.snapshot())
    assert warm.key == cold.key == reference.key
    assert warm.selection == cold.selection == reference.selection
    assert warm.exclusions == cold.exclusions == reference.exclusions
    assert warm.final_summary == reference.final_summary
    assert warm.plan() == cold.plan() and warm.snapshot() == cold.snapshot()
    assert not calls
    (path,) = root.iterdir()
    assert b'abc"' not in path.read_bytes() and b"[97,98,99]" not in path.read_bytes()
    plan(replace(stream, assets="changed"), root)
    plan(stream, root, seed=99)
    assert len(calls) == 8 and len(list(root.iterdir())) == 3
    with pytest.raises(ValueError, match="overlap"):
        plan(stream, tmp_path / "source" / "meta")
    assert [p.name for p in (tmp_path / "source").iterdir()] == ["x.parquet"]


def test_messages(tmp_path, monkeypatch):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained("tests/fixtures/tokenizers/qwen3", local_files_only=True)
    msg = [dict(role="user", content="question"), dict(role="assistant", content="private answer")]
    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({"messages": [json.dumps(msg), "invalid"], "id": ["0", "1"]}), path)
    c = StreamConfig(local=str(path), data_type="messages", tokenizer_name="qwen3", choose=1)
    a = Stream(c, IndexedSource.from_stream(c), tok, "qwen")
    from titaninfra.data.grain_documents import process_window

    doc = process_window(a.source.take([0]), c, tok, seq_len=512, epoch=0, start_ordinal=0)[0].document
    opts = dict(seq_len=512, target=len(doc) - 1, metadata_dir=tmp_path / "meta")
    cold = Planner([a], **opts)
    monkeypatch.setattr(IndexedSource, "take", lambda *a, **k: pytest.fail("warm native read"))
    warm = Planner([a], **opts)
    assert warm.selection == cold.selection and warm.exclusions == cold.exclusions
    assert warm.plan() == cold.plan() and warm.refs == cold.refs
    (path,) = opts["metadata_dir"].iterdir()
    assert b"private answer" not in path.read_bytes()


@pytest.mark.parametrize("damage", ["truncate", "reorder", "duplicate", "bool", "key", "checksum"])
def test_corruption(tmp_path, stream, damage):
    root = tmp_path / "meta"
    plan(stream, root)
    (path,) = root.iterdir()
    lines = path.read_bytes().splitlines(keepends=True)
    if damage == "truncate":
        lines.pop()
    elif damage == "reorder":
        lines[1], lines[2] = lines[2], lines[1]
    elif damage == "duplicate":
        lines[2] = lines[1]
    elif damage == "bool":
        record = json.loads(lines[1])
        record[0][2] = False
        lines[1] = json.dumps(record).encode() + b"\n"
    else:
        lines[0 if damage == "key" else -1] = b'"wrong"\n'
    path.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="metadata"):
        plan(stream, root)


def test_publication(tmp_path, stream, monkeypatch):
    import os

    root = tmp_path / "meta"

    def fail(*args, **kwargs):
        raise PermissionError("denied")

    for operation in ("fsync", "replace"):
        with monkeypatch.context() as patch:
            patch.setattr(os, operation, fail)
            with pytest.raises(PermissionError):
                plan(stream, root)
        assert not list(root.iterdir())
    plan(stream, root)
    original = Path.open

    def deny_cache(path, *args, **kwargs):
        if path.parent == root:
            fail()
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_cache)
    with pytest.raises(PermissionError):
        plan(stream, root)


def test_loader(tmp_path, stream):
    from titaninfra.data.grain_loader import GrainLoader

    root = tmp_path / "meta"
    cfg = GrainLoader.Config(
        streams=[stream.config],
        processors=[Text],
        asset_files=[(__file__,)],
        label_vocab_size=256,
        metadata_dir=str(root),
        global_batch_size=1,
    )

    def build(c, m=1):
        return c.build(
            dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=2, num_tokens_per_microbatch=2 * m
        )

    explicit = replace(cfg, streams=[stream.config.model_copy(update={"repeat": None})], steps=1)
    build(explicit).close()
    assert not root.exists()
    cold = build(cfg)
    assert cold.group.probes == 4
    initial = cold.state_dict()
    info = cold.prepare_step()
    next(iter(cold))
    cold.commit(info.step)
    saved = cold.state_dict()
    expected = cold.prepare_step()
    cold.close()
    warm = build(replace(cfg, window=1, num_workers=1), 2)
    try:
        assert warm.state_dict() == initial
        warm.load_state_dict(saved)
        assert warm.state_dict() == saved and warm.group.probes == 0
        actual = warm.prepare_step()
        assert actual.plan_digest == expected.plan_digest and actual.row_hashes == expected.row_hashes
    finally:
        warm.close()


def test_source_drift_and_rebuild(tmp_path, stream):
    root = tmp_path / "meta"
    cold = plan(stream, root)
    (path,) = root.iterdir()
    path.unlink()
    assert plan(stream, root).key == cold.key and path.is_file()
    pq.write_table(pa.table({"text": ["ghi", "", "jkl"], "id": [0, 1, 2]}), Path(stream.config.local) / "x.parquet")
    with pytest.raises(ValueError, match="drift"):
        plan(stream, root)
    changed = replace(stream, source=IndexedSource.from_stream(stream.config))
    assert plan(changed, root).key != cold.key and len(list(root.iterdir())) == 2


def test_sentence_cuts_and_processor_change(tmp_path, stream):
    root = tmp_path / "meta"
    config = stream.config.model_copy(update={"choose": 2, "repeat": None})
    config = StreamConfig.model_validate(
        dict(config.model_dump(), pack_strategy="sentence_boundary", sentence_end_tokens=["b"])
    )
    a = replace(stream, config=config)
    opts = dict(seq_len=3, target=4, shuffle=False, metadata_dir=root)
    cold = Planner([a], **opts)
    warm = Planner([a], **opts)
    assert warm.selection["a"][0].cuts == (2,) and warm.plan() == cold.plan()
    a.tokenizer.extra = 1
    Planner([a], **opts)
    assert len(list(root.iterdir())) == 2


def test_repeat_messages(tmp_path):
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.engine.grain import Processor

    root = Path("tests/fixtures/tokenizers/qwen2_5")
    if not (root / "tokenizer.json").exists():
        pytest.skip("requires Qwen2.5 tokenizer")
    src = tmp_path / "chat.jsonl"
    with src.open("w") as out:
        for i in range(5):
            row = dict(
                id=i, messages=[dict(role="user", content=str(i)), dict(role="assistant", content="private answer")]
            )
            out.write(json.dumps(row) + "\n")
    cfg = GrainLoader.Config(
        streams=[
            StreamConfig(
                local=str(src),
                stream_id="a",
                family="qwen2_5",
                data_type="messages",
                pack_strategy="full_sample",
                repeat=3.5,
            )
        ],
        processors=[Processor(str(root), True, "qwen2_5")],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=152064,
        budget_policy="cumulative",
        metadata_dir=str(tmp_path / "meta"),
        window=2,
        seed=9176,
    )

    def build():
        return cfg.build(
            dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=64, num_tokens_per_microbatch=64
        )

    from contextlib import closing

    with closing(build()) as dl:
        p = dl.planner
        cold = dl.group.probes
        a = dl.local["a"]
        ref = Planner(
            [a],
            seq_len=64,
            target=64,
            seed=9176,
            budget_policy="cumulative",
            window=3,
            reader=lambda s, r, n: s.probe(r, n),
        )
        assert p.selection == ref.selection and p.key == ref.key and p.final_summary == ref.final_summary
        assert len(p.selection["a"]) == 18
        u = dl.prepare_step()
        it = iter(dl)
        for _ in range(u.gas):
            next(it)
        dl.commit(0)
        assert cold == 10
    with closing(build()) as warm:
        assert warm.group.probes == 0 and warm.planner.selection == ref.selection
        warm.load_state_dict(dl.state_dict())
        assert warm.prepare_step().plan_digest == p.plan().digest


def test_shared_verified_prefix_keeps_exclusions_and_full_coverage(tmp_path, stream, monkeypatch):
    from titaninfra.data import grain_metadata

    shared = tmp_path / "shared"
    stream = replace(stream, config=stream.config.model_copy(update={"repeat": None, "choose": 1}))
    opts = dict(seq_len=3, target=2, shuffle=False, shared_metadata_dir=shared)
    cold = Planner([stream], **opts, metadata_dir=tmp_path / "one", window=1)
    (file,) = shared.glob("*.jsonl")
    assert len(file.read_bytes().splitlines()) == 5
    assert [p.occurrence.index for p in cold.exclusions["a"]] == [1]
    decoded = []
    decode = grain_metadata._decode

    def track(line):
        probe = decode(line)
        decoded.append(probe.occurrence.index)
        return probe

    monkeypatch.setattr(grain_metadata, "_decode", track)
    monkeypatch.setattr(IndexedSource, "take", lambda *a, **k: pytest.fail("unexpected source read"))
    warm = Planner([stream], **opts, metadata_dir=tmp_path / "two", window=2)
    assert decoded == [1, 0]  # all exclusions, only the required admission
    assert warm.snapshot() == cold.snapshot() and warm.final_summary == cold.final_summary
    assert (tmp_path / "one").is_dir() and (tmp_path / "two").is_dir()
    two = replace(stream, config=stream.config.model_copy(update={"choose": 2}))
    larger = Planner([two], **opts)
    assert [p.occurrence.index for p in larger.selection["a"]] == [0, 2]
    with pytest.raises(ValueError, match="shortfall"):
        Planner([replace(stream, config=stream.config.model_copy(update={"choose": 3}))], **opts)
    with pytest.raises(ValueError, match="snapshot drift"):
        Planner([two], **opts, snapshot=cold.snapshot())


@pytest.mark.parametrize("damage", ["suffix", "repeat", "header"])
def test_shared_rebuild_only_broken_layer(tmp_path, stream, monkeypatch, damage):
    shared = tmp_path / "shared"
    cold = plan(stream, tmp_path / "one", shared_metadata_dir=shared)
    cold.ack(cold.plan())
    saved = cold.snapshot()
    # First-pass metadata covers all three rows. Only one extra occurrence is needed.
    tail, base = sorted(shared.glob("*.jsonl"), key=lambda p: p.stat().st_size)
    damaged = tail if damage == "repeat" else base
    valid = damaged.read_bytes()
    damaged.write_bytes(b"partial" if damage == "header" else valid[:-3])
    calls = []
    take = IndexedSource.take

    def count(self, indices, **kwargs):
        calls.extend(indices)
        return take(self, indices, **kwargs)

    monkeypatch.setattr(IndexedSource, "take", count)
    repaired = plan(stream, tmp_path / "two", shared_metadata_dir=shared, snapshot=saved, window=1)
    assert repaired.snapshot() == saved and repaired.plan() == cold.plan()
    assert len(calls) == (1 if damage == "repeat" else 3)
    assert valid == damaged.read_bytes()


def test_shared_key_tracks_processing_but_not_packing_horizon(tmp_path, stream, monkeypatch):
    shared = tmp_path / "shared"
    calls = []
    take = IndexedSource.take

    def count(self, indices, **kwargs):
        calls.extend(indices)
        return take(self, indices, **kwargs)

    monkeypatch.setattr(IndexedSource, "take", count)
    opts = dict(seq_len=3, target=2, shared_metadata_dir=shared)
    seed = Planner([stream], **opts, seed=7)
    assert len(calls) == 4
    calls.clear()
    Planner([stream], **opts, seed=7, calibration=1)
    assert not calls
    for changed, kwargs in (
        (stream, dict(seed=8)),
        (stream, dict(seed=7, seq_len=4)),
        (replace(stream, assets="new"), dict(seed=7)),
        (stream, dict(seed=7, shuffle=False)),
    ):
        Planner([changed], **(opts | kwargs))
        assert len(calls) == 4
        calls.clear()
    # A seed change still changes the plan, but does not reorder unshuffled records.
    Planner([stream], **opts, seed=42, shuffle=False)
    assert not calls
    stream.tokenizer.extra = 1
    Planner([stream], **opts, seed=7)
    assert len(calls) == 4
    with pytest.raises(ValueError, match="snapshot drift"):
        Planner([stream], **opts, seed=8, snapshot=seed.snapshot())


def test_shared_aborted_publication_never_replaces_a_complete_entry(tmp_path, stream, monkeypatch):
    import os

    shared = tmp_path / "shared"

    def fail(*args):
        raise PermissionError("failed publishing")

    native = plan(stream, None)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        cold = plan(stream, None, shared_metadata_dir=shared)
        assert cold.selection == native.selection
    assert not list(shared.glob("*.jsonl"))
    plan(stream, None, shared_metadata_dir=shared)
    assert len(list(shared.glob("*.jsonl"))) == 2
    pq.write_table(pa.table({"text": ["abc", "", "xyz"], "id": [0, 1, 2]}), Path(stream.config.local) / "x.parquet")
    with pytest.raises(ValueError, match="drift"):
        plan(stream, None, shared_metadata_dir=shared)


@pytest.mark.parametrize("failure", ["lock", "directory", "processor"])
def test_shared_unavailable_does_not_hide_source_errors(tmp_path, stream, monkeypatch, failure):
    from titaninfra.data import grain_metadata

    shared = tmp_path / "shared"
    native = plan(stream, None)

    def fail(*args):
        raise OSError("unsupported")

    if failure == "directory":
        shared.touch()
    elif failure == "lock":
        monkeypatch.setattr(grain_metadata.fcntl, "flock", fail)
    else:
        monkeypatch.setattr(grain_metadata, "processor_key", fail)
    result = plan(stream, tmp_path / "run", shared_metadata_dir=shared)
    assert result.snapshot() == native.snapshot()
    assert result.selection == native.selection
    monkeypatch.setattr(IndexedSource, "_verify_snapshot", fail)
    with pytest.raises(OSError, match="unsupported"):
        plan(stream, tmp_path / "run", shared_metadata_dir=shared)
