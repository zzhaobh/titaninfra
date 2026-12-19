import json
import subprocess
import sys
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from titaninfra.data.grain_records import convert, inspect, read


def invoke(src, dst):
    return subprocess.run(
        [
            sys.executable,
            "scripts/ultradata/convert_math.py",
            "--input",
            str(src),
            "--output",
            str(dst),
            "--stream-id",
            "math-dialogue",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_dialogue(tmp_path):
    from scripts.ultradata.convert_math import parse_math_dialogue

    rows = [
        dict(uid=i, content=x, meta={"score": 0.25})
        for i, x in enumerate(["**Alice**: A\n\nAlice: B\n\nBob: C", "", "Only: secret\n\nOnly: again", "A: D\n\nB: E"])
    ]
    src = tmp_path / "raw.jsonl"
    raw = "".join(json.dumps(r) + "\n" for r in rows)
    src.write_text(raw)
    first = tmp_path / "out.jsonl"
    bundle = tmp_path / "input.lance"
    convert(src, bundle)
    for fmt in ("jsonl", "parquet", "lance"):
        dst = tmp_path / f"out.{fmt}"
        result = invoke(bundle if fmt == "lance" else src, dst)
        assert result.returncode == 0, result.stderr
        assert "secret" not in result.stderr and "ordinal 1" in result.stderr and "ordinal 2" in result.stderr
        info = json.loads(result.stdout)
        assert [info[k] for k in ("count", "accepted", "excluded", "pending", "written", "read_back")] == [
            4,
            2,
            2,
            0,
            2,
            2,
        ]
        assert sum(info["reasons"].values()) == 2
        records = list(read(dst, stream_id="math-dialogue"))
        assert [r.payload for r in records] == [row | parse_math_dialogue(row) for row in (rows[0], rows[3])]
        assert records[0].payload["messages"] == [
            dict(role="user", blocks=[dict(type="text", text="A\n\nB")]),
            dict(role="assistant", blocks=[dict(type="text", text="C")]),
        ]
        assert inspect(dst, baseline=first).same_identity
    assert invoke(src, first).returncode == 2 and src.read_text() == raw and inspect(first, baseline=dst).same_identity


@pytest.mark.parametrize("kind", ["parquet", "lance"])
def test_columnar(tmp_path, kind):
    src = tmp_path / f"raw.{kind}"
    row = dict(uid="xyz", content="Joe: q\n\nJane: a", rank=1)
    table = pa.Table.from_pylist([row])
    if kind == "parquet":
        pq.write_table(table, src)
    else:
        lance.write_dataset(table, str(src))
    dst = tmp_path / "out.jsonl"
    result = invoke(src, dst)
    assert result.returncode == 0, result.stderr
    assert read(dst)[0].payload["uid"] == "xyz"


@pytest.mark.parametrize(
    "bad", [dict(content=42), dict(content="secret", messages=[]), dict(content="A: secret\n\nB: b", meta=b"secret")]
)
def test_invalid(tmp_path, bad):
    src = tmp_path / "raw.parquet"
    pq.write_table(pa.Table.from_pylist([bad]), src)
    dst = tmp_path / "out.lance"
    result = invoke(src, dst)
    assert result.returncode == 2 and "math-dialogue ordinal 0" in result.stderr and "secret" not in result.stderr
    assert not dst.exists()


def test_empty_and_malformed(tmp_path):
    src = tmp_path / "raw.jsonl"
    dst = tmp_path / "new.parquet"
    for raw in ['{"content":""}\n', '{"content":"A: q\\n\\nB: a"}\n{secret']:
        src.write_text(raw)
        result = invoke(src, dst)
        assert result.returncode == 2 and "math-dialogue ordinal" in result.stderr and "secret" not in result.stderr
        assert not dst.exists()
