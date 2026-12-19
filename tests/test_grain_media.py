import json
import subprocess
import sys

import lance
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from titaninfra.data.grain_records import convert, inspect, read, write


@pytest.fixture
def assets(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    for name in ["a", "b", "unused"]:
        (root / name).write_bytes(name.encode() * 1024)
    return root


def row():
    return dict(text_segments=["q", "a"], image_refs=["b", "a", "b"], image_positions=[0, 1, 1])


@pytest.mark.parametrize("fmt", ["jsonl", "parquet", "lance"])
def test_round_trip(tmp_path, assets, fmt):
    src = tmp_path / f"raw.{fmt}"
    data = [row(), dict(row(), image_refs=["a", "a", "b"])]
    if fmt == "jsonl":
        src.write_text("\n".join(map(json.dumps, data)))
    elif fmt == "parquet":
        pq.write_table(pa.Table.from_pylist(data), src)
    else:
        lance.write_dataset(pa.Table.from_pylist(data), str(src))
    view = read(src, media_root=assets)
    expected = view.take([1, 0, 1])
    assert expected[1].payload == dict(row(), images=[x.encode() * 1024 for x in "bab"])
    with pytest.raises(ValueError, match="budget"):
        view.take([0], max_bytes=2048)
    with pytest.raises(ValueError):
        write(view, assets / "bad.jsonl")
    prev = tmp_path / "first.parquet"
    m = write(view, prev)
    assert {p.name for p in (prev / "media").iterdir()} == {"a", "b"}
    assert inspect(prev, baseline=src, baseline_media_root=assets).same_identity
    (assets / "a").write_bytes(b"c" * 1024)
    with pytest.raises(ValueError, match="drift"):
        view[0]
    for fmt in ["lance", "jsonl"]:
        dst = tmp_path / f"next.{fmt}"
        assert convert(prev, dst).digest == m.digest
        prev = dst
    opened = read(prev)
    assert opened.take([1, 0, 1]) == expected
    (prev / "media/b").write_bytes(b"d" * 1024)
    with pytest.raises(ValueError):
        opened[0]
    with pytest.raises(ValueError):
        read(prev)


@pytest.mark.parametrize("ref", ["../a", "/a", "a/b", "a\\b", "file:a", "missing", "link", None])
def test_bad_ref(tmp_path, assets, ref):
    (assets / "link").symlink_to(assets / "a")
    src = tmp_path / "src.jsonl"
    src.write_text(json.dumps(dict(row(), image_refs=[ref, "b", "a"])))
    with pytest.raises((ValueError, FileNotFoundError)):
        convert(src, tmp_path / "out.lance", media_root=assets)
    assert not (tmp_path / "out.lance").exists()


def test_cli(tmp_path, assets):
    src = tmp_path / "x.jsonl"
    src.write_text(json.dumps(row()))
    dst = tmp_path / "out.parquet"

    def run(*args):
        return json.loads(
            subprocess.check_output([sys.executable, "-m", "titaninfra.data.grain_cli", *args], timeout=60)
        )

    assert run("convert", src, dst, "--media-root", assets)["read_back"] == 1
    assert run("inspect", dst, "--baseline", src, "--baseline-media-root", assets)["same_identity"]
    assert run("read", dst)[0]["payload"]["images"][0].startswith("~b")
