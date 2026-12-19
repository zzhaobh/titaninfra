import json
import multiprocessing
import operator
import pickle
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import grain
import lance
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def source(*args, **kwargs):
    from titaninfra.data.grain_sources import IndexedSource

    return IndexedSource(*args, **kwargs)


def test_ordered_windows(tmp_path, monkeypatch):
    folder = tmp_path / "train"
    folder.mkdir()
    for name, start in [("b", 6), ("a", 0)]:
        pq.write_table(
            pa.table({"id": ["dup"] * 6, "body": list(map(str, range(start, start + 6))), "unused": [0] * 6}),
            folder / f"{name}.parquet",
            row_group_size=2,
        )
    calls = []
    read = pq.ParquetFile.read_row_group

    def observe(self, i, columns=None, **kwargs):
        calls.append((i, tuple(columns)))
        return read(self, i, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", observe)
    src = source(tmp_path, split="train", columns=["id", "body"])
    assert len(src) == 12
    windows = src.windows([[11, 1, 0, 11], [2]])
    assert isinstance(windows, grain.MapDataset) and not calls
    rows = windows[0]
    assert sorted(calls) == [(0, ("id", "body")), (2, ("id", "body"))]
    assert [r.data for r in rows] == [{"id": "dup", "body": str(i)} for i in (11, 1, 0, 11)]
    assert [r.index for r in rows] == [11, 1, 0, 11]
    assert all(r.digest == src.digest for r in rows)
    assert pickle.loads(pickle.dumps(windows))[1] == src.take([2])
    assert isinstance(src.dataset(), grain.MapDataset)
    assert src.dataset()[11] == src[11] == rows[0]
    assert src.take([]) == []


def test_raw_sft(tmp_path):
    path = tmp_path / "a.parquet"
    rows = [
        dict(
            sample_id="x",
            text=None,
            chat=[dict(role="user", content="?")],
            system="s",
            tools=["tool"],
            loss_config={"w": 1},
            thinking_intent=True,
        ),
        dict(sample_id="x", text="raw", chat=None),
    ]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)
    src = source(path.as_uri(), columns=table.column_names)
    assert [r.data for r in src.take([0, 1])] == table.to_pylist()
    assert src[0].index != src[1].index


def test_lance_projection_and_pin(tmp_path, monkeypatch):
    path = tmp_path / "media.lance"
    table = pa.Table.from_pylist(
        [
            dict(
                id=i,
                metadata={"mml_text": json.dumps([i])},
                media=[{"media_bytes": bytes([i])}],
                image_sizes=[[2, 3]],
                text_segments=["abc"],
                images=[b"x"],
                image_positions=[0],
            )
            for i in range(4)
        ]
    )
    ds = lance.write_dataset(table, path)
    calls = []
    read = lance.LanceDataset.take

    def observe(self, indices, columns=None, **kwargs):
        calls.append((list(indices), columns))
        return read(self, indices, columns=columns, **kwargs)

    monkeypatch.setattr(lance.LanceDataset, "take", observe)
    src = source(path, columns=["id", "metadata"])
    assert not calls and src.manifest["version"] == ds.version
    order = [3, 0, 3, 1]
    rows = src.windows([order])[0]
    assert calls == [(order, ["id", "metadata"])]
    assert [r.data for r in rows] == table.select(["id", "metadata"]).take(order).to_pylist()
    saved = json.loads(json.dumps(src.manifest))
    lance.write_dataset(table, path, mode="append")
    restored = source(path, manifest=saved)
    assert len(restored) == 4 and restored.digest == src.digest != source(path).digest
    assert [r.data for r in restored.take(order)] == table.take(order).to_pylist()
    assert pickle.loads(pickle.dumps(src)).take(order) == rows


def test_restore(tmp_path):
    path = tmp_path / "data.parquet"

    def write(text):
        pq.write_table(pa.table({"text": [text]}), path, compression=None)

    write("abc")
    size = path.stat().st_size
    src = source(path)
    saved = json.loads(json.dumps(src.manifest))
    assert source(path, manifest=saved).digest == src.digest
    with pytest.raises(ValueError, match="manifest"):
        source(path, manifest={**saved, "digest": "bad"})
    write("def")
    assert path.stat().st_size == size
    with pytest.raises(ValueError, match="manifest"):
        source(path, manifest=saved)


@pytest.mark.parametrize("bad", [-1, 1, True, 0.0, "0", None])
def test_invalid_indices(tmp_path, bad):
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"text": ["abc"]}), path)
    src = source(path)
    error = IndexError if type(bad) is int else TypeError
    with pytest.raises(error):
        src.take([0, bad])
    with pytest.raises(error):
        src[bad]
    with pytest.raises(ValueError, match="window"):
        src.take([0] * 1025)


def test_invalid_inputs(tmp_path):
    path = tmp_path / "a.parquet"
    with pytest.raises(FileNotFoundError):
        source(path)
    path.write_bytes(b"bad")
    with pytest.raises((ValueError, OSError), match="[Pp]arquet"):
        source(path)
    pq.write_table(pa.table({"text": ["x"]}), path)
    with pytest.raises(ValueError, match="missing"):
        source(path, columns=["missing"])
    unknown = tmp_path / "other.csv"
    unknown.touch()
    for location in [unknown, tmp_path]:
        with pytest.raises(ValueError, match="format"):
            source(location)
    unknown.unlink()
    pq.write_table(pa.table({"text": [1]}), tmp_path / "b.parquet")
    with pytest.raises(ValueError, match="schema"):
        source(tmp_path)


@pytest.mark.parametrize("kind", ["parquet", "lance", "payload", "deletion"])
@pytest.mark.parametrize("mode", ["live", "pickle", "restore"])
def test_drift(tmp_path, kind, mode):
    path = tmp_path / ("a.parquet" if kind == "parquet" else "a.lance")

    def write(value):
        table = pa.table({"body": [value, "xyz", "123"]})
        if kind == "parquet":
            pq.write_table(table, path, compression=None)
        else:
            ds = lance.write_dataset(table, path)
            if kind == "deletion":
                ds.delete("body = 'xyz'")

    write("abc")
    src = source(path)
    saved = pickle.dumps(src)
    assert src[0].data["body"] == "abc"
    if kind in ("payload", "deletion"):
        file = next((path / ("data" if kind == "payload" else "_deletions")).iterdir())
        data = file.read_bytes()
        file.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    else:
        old = path.rename(tmp_path / "old")
        write("def")
        if kind == "parquet":
            assert old.stat().st_size == path.stat().st_size
    with pytest.raises(ValueError, match="manifest|drift"):
        if mode == "restore":
            source(path, manifest=src.manifest)
        elif mode == "pickle":
            pickle.loads(saved)[0]
        else:
            src[0]


@pytest.mark.parametrize("window", [True, False])
@pytest.mark.parametrize("bad", [-1, 2, True, np.bool_(False), 0.5])
def test_grain_bounds(tmp_path, window, bad):
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"text": ["a", "b"]}), path)
    src = source(path)
    ds = src.windows([[1], [0]]) if window else src.dataset()
    with pytest.raises(IndexError if type(bad) is int else TypeError):
        ds[bad]
    assert ds[np.int64(1)] == ds[1]
    assert list(ds.map(len if window else operator.attrgetter("index"))) == ([1, 1] if window else [0, 1])
    assert list(ds[:1]) == [ds[0]]


def test_file_grouping(tmp_path, monkeypatch):
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"body": ["a", "b", "c"]}), path, row_group_size=1)
    src = source(path)
    opens = []
    init = pq.ParquetFile.__init__

    def record(self, *args, **kwargs):
        opens.append(1)
        init(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "__init__", record)
    assert len(src.take([2, 0, 1, 0])) == 4
    assert len(opens) == 1


@pytest.mark.parametrize("fault", ["drift", "short", "name", "type"])
def test_read_checks(tmp_path, monkeypatch, fault):
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"body": ["a", "b"]}), path)
    src = source(path)
    read = pq.ParquetFile.read_row_group

    def inject(*args, **kwargs):
        table = read(*args, **kwargs)
        if fault == "short":
            return table.slice(0, 1)
        if fault == "name":
            return table.rename_columns(["missing"])
        if fault == "type":
            return pa.table({"body": [0, 1]})
        path.rename(tmp_path / "old")
        pq.write_table(table, path)
        return table

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", inject)
    with pytest.raises(ValueError, match="drift|schema|count"):
        src[0]


@pytest.mark.parametrize("suffix", ["parquet", "lance"])
def test_worker_projection(tmp_path, suffix, monkeypatch):
    path = tmp_path / f"a.{suffix}"
    table = pa.table(
        {
            "body": ["a", "b"],
            "chat": [[{"role": "user"}], None],
            "media": [[{"media_bytes": b"x"}], None],
            "bad": [1, 2],
        }
    )
    (pq.write_table if suffix == "parquet" else lance.write_dataset)(table, path)
    kinds = {"body": "text", "chat": "messages", "media": "media"}
    src = source(path, kinds=kinds)
    for kind in kinds.values():
        with pytest.raises(ValueError, match="bad"):
            src.project(["bad"], kinds={"bad": kind})
    from titaninfra.data import grain_sources

    monkeypatch.setattr(grain_sources, "file_digest", lambda *a: pytest.fail("rehash"))
    view = src.project(["body"])
    assert view.digest == src.digest
    expected = view.take([1, 0])
    assert expected[0].data == {"body": "b"}
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(view.take, [[1, 0]] * 8)) == [expected] * 8
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(view.take, [1, 0]).result(timeout=20) == expected
        path.rename(tmp_path / "old")
        (pq.write_table if suffix == "parquet" else lance.write_dataset)(table, path)
        with pytest.raises(ValueError, match="drift"):
            pool.submit(view.take, [0]).result(timeout=20)


@pytest.mark.parametrize("change", ["new", "alias", "other"])
@pytest.mark.parametrize("mounted", [True, False])
def test_directory_identity(tmp_path, change, mounted):
    from titaninfra.config.data import StreamConfig
    from titaninfra.data.grain_sources import IndexedSource

    cache = tmp_path / "cache"
    tmp_path = tmp_path / "origin"
    tmp_path.mkdir()

    def load():
        if mounted:
            return IndexedSource.from_stream(
                StreamConfig(remote=tmp_path.as_uri(), local=str(cache), tokenizer_name="qwen3")
            )
        return source(tmp_path)

    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    table = pa.table({"text": ["q"]})
    pq.write_table(table, a)
    if change == "alias":
        b.hardlink_to(a)
        with pytest.raises(ValueError, match="ambiguous"):
            load()
        return
    if change == "other":
        pq.write_table(table, b)
    src = load()
    pq.write_table(pa.table({"text": ["changed"]}), b)
    with pytest.raises(ValueError, match="drift"):
        src[0]


def test_live_lance_ambiguity(tmp_path):
    root = tmp_path / "a.lance"
    lance.write_dataset(pa.table({"text": ["q"]}), root)
    src = source(root)
    folder = root / "_versions"
    other = folder / ("1.manifest" if not (folder / "1.manifest").exists() else f"{2**64 - 2:020d}.manifest")
    other.touch()
    with pytest.raises(ValueError, match="ambiguous|drift"):
        src[0]


def test_snapshot_windows(tmp_path):
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"text": ["q", "a"]}), path)
    requests = [[1, 0, 1]]
    ds = source(path).windows(requests)
    requests[0].clear()
    assert [row.index for row in next(iter(ds.to_iter_dataset()))] == [1, 0, 1]


@pytest.mark.parametrize("table", [pa.table({"chat": [[{"other": "x"}]]}), pa.table({"chat": [[{"role": 0}]]})])
def test_structured_chat_schema(tmp_path, table):
    path = tmp_path / "a.parquet"
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="schema"):
        source(path, kinds={"chat": "messages"})


@pytest.mark.parametrize("remote", [True, False])
def test_stream_binding(tmp_path, remote):
    from titaninfra.config.data import StreamConfig
    from titaninfra.data.grain_sources import IndexedSource

    root = tmp_path / "origin"
    folder = root / "train"
    folder.mkdir(parents=True)
    pq.write_table(pa.table({"body": ["q"], "id": [0]}), folder / "a.parquet")
    cache = tmp_path / "cache"
    config = StreamConfig(
        local=str(cache if remote else root),
        remote=root.as_uri() if remote else None,
        split="train",
        text_key="body",
        stream_id="news",
        tokenizer_name="qwen3",
    )
    src = IndexedSource.from_stream(config)
    assert src[0].data == {"body": "q", "id": 0} and src.manifest["split"] == "train"
    assert cache.exists() == remote
    with pytest.raises(ValueError, match="schema"):
        IndexedSource.from_stream(config.model_copy(update={"text_key": "missing"}))
    with pytest.raises(ValueError, match="unsupported"):
        IndexedSource.from_stream(config.model_copy(update={"remote": "unknown://example/bucket"}))


@pytest.mark.parametrize("field", ["id", "images", "image_positions", "text_segments", "metadata", "image_sizes"])
def test_lance_stream_schema(tmp_path, field):
    from titaninfra.config.data import ResolutionPolicy, StreamConfig
    from titaninfra.data.grain_sources import IndexedSource

    path = tmp_path / "train.lance"
    config = StreamConfig(local=str(path), tokenizer_name="qwen3_5", resolution_policy=ResolutionPolicy())
    if field in {"metadata", "image_sizes"}:
        row = dict(metadata={"mml_text": "[IMG_0]"}, image_sizes=[[2, 3]], media=[{"media_bytes": b"x"}])
    else:
        row = dict(id=0, images=[b"x"], image_positions=[0], text_segments=["a"])
    lance.write_dataset(pa.Table.from_pylist([row]), path)
    src = IndexedSource.from_stream(config)
    assert src[0].data == row
    lance.write_dataset(pa.Table.from_pylist([{**row, field: False}]), path, mode="overwrite")
    assert IndexedSource.from_stream(config, manifest=src.manifest)[0].data == row
    with pytest.raises(ValueError, match="schema"):
        IndexedSource.from_stream(config)


@pytest.mark.parametrize("field", ["tools", "system", "loss_config", "thinking_intent"])
def test_optional_schema(tmp_path, field):
    from titaninfra.config.data import StreamConfig
    from titaninfra.data.grain_sources import IndexedSource

    p = tmp_path / "a.parquet"
    pq.write_table(pa.table({"messages": ["[]"], field: [42]}), p)
    with pytest.raises(ValueError, match="schema"):
        IndexedSource.from_stream(
            StreamConfig(local=str(p), tokenizer_name="qwen3", family="qwen3", data_type="messages")
        )
