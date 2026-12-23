import os
from concurrent.futures import ThreadPoolExecutor

import lance
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from titaninfra.config.data import StreamConfig
from titaninfra.data.grain_sources import IndexedSource


def test_atime_change_is_not_drift(tmp_path):
    root = tmp_path / "origin"
    root.mkdir(parents=True)
    pq.write_table(pa.table({"text": ["q"]}), root / "a.parquet")
    cache = tmp_path / "cache"
    src = IndexedSource.from_stream(
        StreamConfig(local=str(cache), remote=root.as_uri(), text_key="text", tokenizer_name="qwen3")
    )
    assert src[0].data == {"text": "q"}
    cached = next(p for p in cache.rglob("*") if p.is_file())
    orig_bytes = cached.read_bytes()
    before = cached.stat()
    os.utime(cached, ns=(before.st_atime_ns + 10_000_000_000, before.st_mtime_ns))
    assert cached.stat().st_atime_ns != before.st_atime_ns
    assert src[0].data == {"text": "q"}
    cached.write_bytes(bytes([orig_bytes[0] ^ 1]) + orig_bytes[1:])
    assert src[0].data == {"text": "q"}
    assert cached.read_bytes() == orig_bytes


def test_cache(tmp_path):
    root = tmp_path / "origin"
    folder = root / "train"
    folder.mkdir(parents=True)
    for name in ["a", "b"]:
        pq.write_table(pa.table({"text": [name]}), folder / f"{name}.parquet")
    limit = (folder / "a.parquet").stat().st_size
    cache = tmp_path / "cache"
    config = StreamConfig(
        local=str(cache), remote=root.as_uri(), split="train", tokenizer_name="qwen3", cache_limit=str(limit)
    )
    src = IndexedSource.from_stream(config)
    with ThreadPoolExecutor(4) as pool:
        assert [r.data["text"] for r in pool.map(src.__getitem__, [0, 1] * 4)] == ["a", "b"] * 4
    assert src[1].data["text"] == "b"
    files = [p for p in cache.rglob("*") if p.is_file() and p.stat().st_size]
    assert len(files) == 1 and files[0].stat().st_size == limit
    files[0].write_bytes(b"x" * limit)
    assert src[1].data["text"] == "b" and files[0].read_bytes() == (folder / "b.parquet").read_bytes()
    assert (
        IndexedSource.from_stream(
            config.model_copy(update={"local": str(tmp_path / "other")}), manifest=src.manifest
        ).digest
        == src.digest
    )
    for opts in [{"cache_limit": "1"}, {"local": str(root)}, {"split": ".."}]:
        with pytest.raises(ValueError):
            IndexedSource.from_stream(config.model_copy(update=opts))
    pq.write_table(pa.table({"text": ["c"]}), folder / "b.parquet")
    with pytest.raises(ValueError, match="drift"):
        src[1]


def test_external(tmp_path, monkeypatch):
    p = tmp_path / "table.lance"
    media = tmp_path / "images"
    media.mkdir()
    image = media / "blue"
    image.write_bytes(b"abc")
    lance.write_dataset(pa.table({"text_segments": [["q"]], "image_positions": [[0]], "image_refs": [["blue"]]}), p)
    src = IndexedSource(p, media_root=media)
    calls = []
    take = lance.LanceDataset.take

    def read(self, indices, columns):
        calls.append(columns)
        return take(self, indices, columns=columns)

    monkeypatch.setattr(lance.LanceDataset, "take", read)
    assert src.project(["image_refs"])[0].data == {"image_refs": ["blue"]}
    assert calls == [["image_refs"]]
    assert [r.data["images"] for r in src.take([0, 0])] == [[b"abc"]] * 2
    image.write_bytes(b"def")
    with pytest.raises(ValueError, match="drift"):
        src[0]
    with pytest.raises(ValueError, match="manifest"):
        IndexedSource(p, media_root=media, manifest=src.manifest)
    image.unlink()
    with pytest.raises(FileNotFoundError):
        src[0]


@pytest.mark.parametrize("ref", ["../secret", "/etc/hosts", "https://example.org", "link"])
def test_escape(tmp_path, ref):
    p = tmp_path / "a.lance"
    root = tmp_path / "media"
    root.mkdir()
    if ref == "link":
        (root / "link").symlink_to(p)
    lance.write_dataset(pa.table({"image_refs": [[ref]], "text_segments": [["q"]], "image_positions": [[0]]}), p)
    with pytest.raises(ValueError):
        IndexedSource(p, media_root=root)[0]


@pytest.mark.parametrize("suffix", ["parquet", "lance"])
def test_arrow_origin(tmp_path, monkeypatch, suffix):
    from pyarrow import fs

    from titaninfra.data import grain_cache

    origin = tmp_path / f"data.{suffix}"
    (pq.write_table if suffix == "parquet" else lance.write_dataset)(pa.table({"text": ["q", "a"]}), origin)

    class Offline:
        denied = False
        reads = 0

        def get_file_info(self, path):
            return fs.LocalFileSystem().get_file_info(path)

        def open_input_file(self, path):
            if self.denied:
                raise PermissionError("denied")
            self.reads += 1
            return fs.LocalFileSystem().open_input_file(path)

    offline = Offline()
    monkeypatch.setattr(grain_cache, "_filesystem", lambda uri: (offline, str(origin)))
    config = StreamConfig(
        remote=f"s3://bucket/data.{suffix}", local=str(tmp_path / "cache"), tokenizer_name="qwen3", cache_limit="1mb"
    )
    src = IndexedSource.from_stream(config)
    cold = offline.reads
    assert cold > 0
    assert [r.data["text"] for r in src.take([1, 0, 1])] == ["a", "q", "a"]
    if suffix == "parquet":
        import os

        before = origin.stat()
        data = origin.read_bytes()
        origin.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        os.utime(origin, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(ValueError, match="drift"):
            src[0]
        origin.write_bytes(data)
        os.utime(origin, ns=(before.st_atime_ns, before.st_mtime_ns))
    offline.denied = True
    with pytest.raises(PermissionError):
        src[0]


@pytest.mark.parametrize("fault", ["replace", "during", "lance"])
def test_cache_race(tmp_path, monkeypatch, fault):
    origin = tmp_path / ("a.lance" if fault == "lance" else "a.parquet")
    (lance.write_dataset if fault == "lance" else pq.write_table)(pa.table({"text": ["q"]}), origin)
    src = IndexedSource.from_stream(
        StreamConfig(local=str(tmp_path / "cache"), remote=origin.as_uri(), tokenizer_name="qwen3")
    )
    remote = src._remote
    if fault == "replace":
        fill = remote._fill

        def race(path, target, keep):
            out = fill(path, target, keep)
            other = tmp_path / "new"
            pq.write_table(pa.table({"text": ["a"]}), other)
            other.replace(target)
            return out

        monkeypatch.setattr(remote, "_fill", race)
    else:
        cls, key = (lance.LanceDataset, "take") if fault == "lance" else (pq.ParquetFile, "read_row_group")
        read = getattr(cls, key)

        def change(*args, **kwargs):
            out = read(*args, **kwargs)
            path = next(f for f in remote.cache.rglob("*") if f.is_file())
            path.write_bytes(b"x" * path.stat().st_size)
            return out

        monkeypatch.setattr(cls, key, change)
    with pytest.raises(ValueError, match="drift"):
        src[0]


@pytest.mark.parametrize("live", [True, False])
def test_retained(tmp_path, monkeypatch, live):
    from titaninfra.data.grain_cache import Remote

    p = tmp_path / "a.lance"
    lance.write_dataset(pa.table({"text": ["q"]}), p)
    config = StreamConfig(local=str(tmp_path / "cache"), remote=p.as_uri(), tokenizer_name="qwen3", cache_limit="16kb")
    saved = IndexedSource.from_stream(config).manifest
    import os

    lance.write_dataset(pa.table({"text": [os.urandom(50000).hex()]}), p, mode="append")
    paths = set()
    fill = Remote._fill

    def observe(self, path, *args):
        paths.add(str(path.relative_to(p)))
        return fill(self, path, *args)

    monkeypatch.setattr(Remote, "_fill", observe)
    src = IndexedSource.from_stream(config, manifest=saved)
    assert src.project(["text"])[0].data == {"text": "q"} and paths == set(saved["objects"])

    versions = p / "_versions"
    alternate = versions / ("1.manifest" if not (versions / "1.manifest").exists() else f"{2**64 - 2:020d}.manifest")
    alternate.touch()
    with pytest.raises(ValueError, match="ambiguous"):
        if live:
            src[0]
        else:
            IndexedSource.from_stream(config, manifest=saved)
