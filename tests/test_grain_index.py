"""Launch-local index references and persistent, content-checked JSONL offsets."""

import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import lance
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from titaninfra.data import grain_index, grain_jsonl, grain_sources
from titaninfra.data.grain_index import IndexSession
from titaninfra.data.grain_sources import IndexedSource


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "indexes"
    root.mkdir(mode=0o700)
    monkeypatch.setattr(grain_index, "storage_scope", lambda: "a" * 64)
    return root


def observe(monkeypatch, module, name):
    spy = Mock(wraps=getattr(module, name))
    monkeypatch.setattr(module, name, spy)
    return spy


@pytest.mark.parametrize("fmt", ["jsonl", "parquet", "lance"])
def test_readers_share_verification_but_new_launch_rehashes(cache, tmp_path, monkeypatch, fmt):
    rows = [{"text": "first"}, {"text": "second"}]
    path = tmp_path / f"train.{fmt}"
    if fmt == "jsonl":
        path.write_bytes(b'{"text":"first"}\r\n{"text":"second"}')
    elif fmt == "parquet":
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=1)
    else:
        lance.write_dataset(pa.Table.from_pylist(rows), path)
    original = IndexedSource(path)
    hashed = observe(monkeypatch, grain_sources, "file_digest")
    built = observe(monkeypatch, grain_jsonl, "index")
    leader = IndexSession(cache)
    first = IndexedSource(path, index=leader)
    assert first.manifest == original.manifest
    files = len(original._stamps)
    assert hashed.call_count + built.call_count == files
    pins = IndexSession.decode(leader.export())
    assert pins == leader.refs and pins
    for _ in range(3):
        follower = IndexedSource(path, manifest=first.manifest, index=IndexSession(cache, pins))
        assert [row.data for row in follower.take([1, 0])] == rows[::-1]
    assert hashed.call_count + built.call_count == files
    assert IndexedSource(path, index=IndexSession(cache)).manifest == original.manifest
    assert hashed.call_count + built.call_count == 2 * files
    monkeypatch.setattr(grain_index, "storage_scope", lambda: "b" * 64)
    assert IndexedSource(path, index=IndexSession(cache, pins)).manifest == original.manifest
    assert hashed.call_count + built.call_count == 3 * files
    assert built.call_count == int(fmt == "jsonl")


def test_mutated_source_never_inherits_offsets_or_checkpoint_identity(cache, tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_bytes(b'{"text":"a"}\n{"text":"bb"}')
    index = IndexSession(cache)
    first = IndexedSource(path, index=index)
    before = path.stat()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b'{"text":"aa"}\n{"text":"b"}')
    replacement.replace(path)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="drift"):
        IndexedSource(path, index=IndexSession(cache, index.refs))
    with pytest.raises(ValueError, match="manifest"):
        IndexedSource(path, manifest=first.manifest, index=IndexSession(cache))
    current = IndexedSource(path, index=IndexSession(cache))
    assert current.manifest == IndexedSource(path).manifest != first.manifest
    assert current[1].data == {"text": "b"}
    path.write_bytes(b'{"text":false,"text":"a"}')
    with pytest.raises(ValueError, match="duplicate key"):
        IndexedSource(path, index=IndexSession(cache))


def test_jsonl_schema_is_local_to_each_file_and_rebuilt_only_for_misses(cache, tmp_path, monkeypatch):
    root = tmp_path / "stream"
    root.mkdir()
    (root / "a.jsonl").write_text('{"z":"abc","text":"Hello"}')
    (root / "b.jsonl").write_text('{"z":42,"id":"row"}')
    original = IndexedSource(root)
    built = observe(monkeypatch, grain_jsonl, "index")
    first = IndexedSource(root, index=IndexSession(cache))
    assert built.call_count == 2
    one, _ = cache.iterdir()
    one.write_bytes(one.read_bytes()[:-1])
    warm = IndexedSource(root, index=IndexSession(cache))
    assert built.call_count == 3
    assert warm._columns == first._columns == original._columns == ("z", "text", "id")
    assert warm.manifest == first.manifest == original.manifest
    assert warm.take([1, 0]) == original.take([1, 0])
    with pytest.raises(ValueError, match="expected text"):
        warm.project(["z"], kinds={"z": "text"})


def test_unsafe_cache_entries_cannot_redirect_publication(cache, tmp_path, monkeypatch):
    source = tmp_path / "data.jsonl"
    source.write_text('{"text":"a"}')
    reference = IndexedSource(source, index=IndexSession(cache))
    (entry,) = cache.iterdir()
    target = tmp_path / "unrelated"
    target.write_bytes(b"preserved")
    entry.unlink()
    entry.symlink_to(target)
    assert IndexedSource(source, index=IndexSession(cache)).manifest == reference.manifest
    assert target.read_bytes() == b"preserved" and not entry.is_symlink()
    alias = tmp_path / "alias"
    alias.symlink_to(cache, target_is_directory=True)
    assert IndexSession(alias).directory is None
    live = IndexSession(cache)
    cache.chmod(0o755)
    built = observe(monkeypatch, grain_jsonl, "index")
    for session in (live, IndexSession(cache), IndexSession(None)):
        assert IndexedSource(source, index=session).manifest == reference.manifest
    assert built.call_count == 3


def test_atomic_cold_start_and_pinned_logical_index(cache, tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text('{"text":"abc"}')
    reference = IndexedSource(source)

    def read(_):
        session = IndexSession(cache)
        data = IndexedSource(source, index=session)
        assert data.manifest == reference.manifest
        return session.cached_json("logical-v1", data.digest, lambda: {"count": 1})

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(read, range(8))) == [{"count": 1}] * 8
    assert len(list(cache.iterdir())) == 2
    leader = IndexSession(cache)
    build = Mock(return_value={"count": 1})
    assert leader.cached_json("logical-v1", reference.digest, build) == {"count": 1}
    build.assert_not_called()
    (ref,) = leader.refs
    # A different self-consistent entry cannot replace a live reader's pin.
    alternate = b'{"count":99}\n'
    signature = grain_index._checksum(ref.key, alternate, b"")
    (cache / ref.key).write_bytes(signature.encode() + alternate)
    follower = IndexSession(cache, leader.refs)
    assert follower.cached_json("logical-v1", reference.digest, build) == {"count": 1}
    build.assert_called_once_with()


def test_invalid_derived_data_rebuilt_even_if_outer_checksum_matches(cache, tmp_path, monkeypatch):
    import msgspec

    path = tmp_path / "source.jsonl"
    path.write_text('{"text":"aa"}\n{"text":"z"}')
    first = IndexedSource(path, index=IndexSession(cache))
    (entry,) = cache.iterdir()
    header, offsets = entry.read_bytes()[64:].split(b"\n", 1)
    doc = msgspec.json.decode(header)
    # Keep the final size and row count while creating an empty first row.
    offsets = bytes(16) + offsets[16:]
    doc["entry"]["offsets_sha256"] = grain_index.sha256(offsets).hexdigest()
    data = msgspec.json.encode(doc) + b"\n"
    signature = grain_index._checksum(entry.name, data, offsets)
    entry.write_bytes(signature.encode() + data + offsets)
    built = observe(monkeypatch, grain_jsonl, "index")
    rebuilt = IndexedSource(path, index=IndexSession(cache))
    assert rebuilt.manifest == first.manifest and rebuilt.take([0, 1]) == first.take([0, 1])
    assert built.call_count == 1
    index = IndexSession(cache)
    index.cached_json("logical-v1", first.digest, lambda: {"wrong": "value"})
    fresh = IndexSession(cache)
    result = fresh.cached_json("logical-v1", first.digest, lambda: {"rows": 2}, valid=lambda doc: doc.get("rows") == 2)
    assert result == {"rows": 2}


def test_overlap_rejected_and_failed_publication_preserves_native_result(cache, tmp_path, monkeypatch):
    path = cache / "inside.jsonl"
    path.write_text('{"text":"source"}')
    with pytest.raises(ValueError, match="overlap"):
        IndexedSource(path, index=IndexSession(cache))
    source = path.rename(tmp_path / "outside.jsonl")
    original = IndexedSource(source)

    def no_space(*args, **kwargs):
        raise OSError("full")

    monkeypatch.setattr(os, "replace", no_space)
    actual = IndexedSource(source, index=IndexSession(cache))
    assert actual.manifest == original.manifest and actual[0] == original[0]
    assert not list(cache.iterdir())
