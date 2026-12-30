"""Offline publication is immutable. Discovery and random access must remain bounded."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Barrier

import msgspec
import pytest

from titaninfra.data import grain_prepared_store as storage
from titaninfra.data.grain_cache import cache_directory
from titaninfra.data.grain_prepared_store import WindowTooLarge, discover, publish
from titaninfra.data.grain_sources import MAX_WINDOW

KEY = "a" * 64
FIRST = "b" * 64
SECOND = "c" * 64
RECORDS = [
    {"index": 0, "tokens": [[1, -100, 0.0], [2, 2, 0.25]], "payload": b"\x00\xff"},
    {"index": 1, "tokens": None, "reason": "overlength"},
    {"index": 2, "tokens": [[3, 3, 1.0]], "payload": b"\xc0"},
]


def test_bounded_take_validates_only_requested_shards(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    root = cache_directory("prepared-v1", [])
    assert root is not None and discover(root, KEY, 3) is None
    monkeypatch.setattr(storage, "_SHARD_BYTES", 1)
    report = publish(root, KEY, 3, iter(RECORDS))
    assert report["count"] == report["shards"] == 3
    path = Path(report["manifest"])
    assert report["bytes"] == sum(p.stat().st_size for p in path.parent.iterdir())
    fields = json.loads(path.read_bytes())
    assert fields.pop("sha256") == report["sha256"] == sha256(msgspec.json.encode(fields)).hexdigest()
    reads = []
    read = storage._read

    def observed(file, limit):
        reads.append(file.name)
        return read(file, limit)

    monkeypatch.setattr(storage, "_read", observed)
    store = discover(root, KEY, 3)
    assert reads == ["manifest.json"]
    assert store.take([]) == []
    data = store.take((2, 0, 2))
    assert data == [RECORDS[2], RECORDS[0], RECORDS[2]]
    assert sorted(reads[1:]) == ["part-00000000.msgpack", "part-00000002.msgpack"]
    data[0]["tokens"].clear()
    assert data[2] == RECORDS[2]
    limit = len(msgspec.msgpack.encode(RECORDS[1])) * 2
    assert store.take([1, 1], max_bytes=limit) == [RECORDS[1]] * 2
    with pytest.raises(WindowTooLarge):
        store.take([1, 1], max_bytes=limit - 1)
    with pytest.raises(ValueError, match="window"):
        store.take(0 for _ in range(MAX_WINDOW + 1))
    for index, failure in ((-1, IndexError), (3, IndexError), (False, TypeError), (2.0, TypeError)):
        with pytest.raises(failure):
            store.take([index])


def test_matching_layout_then_token_fallback_without_directory_search(tmp_path, monkeypatch):
    def packed(layout):
        return [dict(r, packed=layout) for r in RECORDS]

    first = publish(tmp_path, KEY, 3, packed(FIRST), layout=FIRST)
    fallback = discover(tmp_path, KEY, 3, layout=SECOND)
    assert fallback.layout == FIRST
    tokens_only = replace(fallback, allow_rows=False)
    assert tokens_only.layout is None and tokens_only.manifest.layout == FIRST
    assert tokens_only.take([0])[0]["tokens"] == RECORDS[0]["tokens"]
    publish(tmp_path, KEY, 3, RECORDS)
    second = publish(tmp_path, KEY, 3, packed(SECOND), layout=SECOND)
    assert second["manifest"] != first["manifest"]
    monkeypatch.setattr(Path, "iterdir", lambda *_: pytest.fail("unexpected directory walk"))
    assert discover(tmp_path, "d" * 64, 3) is None
    assert discover(tmp_path, KEY, 3).take([0, 1, 2]) == RECORDS
    assert discover(tmp_path, KEY, 3, layout="f" * 64).layout is None
    for layout in (FIRST, SECOND):
        exact = discover(tmp_path, KEY, 3, layout=layout)
        assert exact.layout == layout and exact.take([1, 0]) == packed(layout)[1::-1]
    with pytest.raises(ValueError, match="manifest"):
        discover(tmp_path, KEY, 4)


def test_readback_precedes_visibility_and_failure_preserves_existing_data(tmp_path, monkeypatch):
    baseline = publish(tmp_path, KEY, 3, RECORDS)
    read = storage._read

    def corrupt(file, limit):
        if file.suffix == ".msgpack":
            # The writer is reading its private output. There is still
            # only a token fallback for a concurrent training reader.
            assert discover(tmp_path, KEY, 3, layout=FIRST).layout is None
            file.write_bytes(b"x" * file.stat().st_size)
        return read(file, limit)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_read", corrupt)
        with pytest.raises(ValueError, match="prepared shard checksum"):
            publish(tmp_path, KEY, 3, RECORDS, layout=FIRST)
    for count in (2, 4):
        with pytest.raises(ValueError, match="record count"):
            publish(tmp_path, KEY, count, RECORDS, layout=FIRST)
    assert publish(tmp_path, KEY, 3, RECORDS) == baseline
    assert not list(tmp_path.glob(".preparing-*"))
    assert discover(tmp_path, KEY, 3, layout=FIRST).take(range(3)) == RECORDS


def test_concurrent_writers_cannot_replace_a_generation(tmp_path):
    ready = Barrier(2, timeout=15)

    def source():
        yield from RECORDS
        ready.wait()
        assert discover(tmp_path, KEY, 3) is None
        ready.wait()

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(lambda _: publish(tmp_path, KEY, 3, source()), range(2))
    assert a == b
    path = Path(a["manifest"])
    inode = path.stat().st_ino
    assert publish(tmp_path, KEY, 3, RECORDS) == a
    with pytest.raises(FileExistsError):
        publish(tmp_path, KEY, 3, [*RECORDS[:2], dict(RECORDS[2], payload=b"different")])
    assert path.stat().st_ino == inode
    assert discover(tmp_path, KEY, 3).take(range(3)) == RECORDS


@pytest.mark.parametrize("file", ["manifest.json", "part-00000000.msgpack"])
@pytest.mark.parametrize("fault", ["missing", "damaged", "symlink"])
def test_broken_published_layout_never_falls_back_to_raw_or_tokens(tmp_path, file, fault):
    publish(tmp_path, KEY, 3, RECORDS)
    summary = publish(tmp_path, KEY, 3, RECORDS, layout=FIRST)
    path = Path(summary["manifest"]).parent / file
    if fault == "missing":
        path.unlink()
    elif fault == "damaged":
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    else:
        external = path.rename(tmp_path / "external")
        path.symlink_to(external)
    if file.endswith(".json"):
        with pytest.raises(ValueError, match="prepared manifest"):
            discover(tmp_path, KEY, 3, layout=FIRST)
    else:
        store = discover(tmp_path, KEY, 3, layout=FIRST)
        with pytest.raises(ValueError, match="prepared shard"):
            store.take([0])
    assert discover(tmp_path, KEY, 3).take([2]) == [RECORDS[2]]


def test_rejects_escape_paths_and_unfinished_publication(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    (root / KEY).mkdir()
    with pytest.raises(ValueError, match="prepared manifest"):
        discover(root, KEY, 3)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (root / FIRST).symlink_to(outside, target_is_directory=True)
    for key, layout in ((FIRST, None), ("../elsewhere", None), (SECOND, "../elsewhere")):
        with pytest.raises(ValueError, match="prepared"):
            discover(root, key, 3, layout=layout)
        with pytest.raises(ValueError, match="prepared"):
            publish(root, key, 3, RECORDS, layout=layout)
    assert not list(outside.iterdir())
