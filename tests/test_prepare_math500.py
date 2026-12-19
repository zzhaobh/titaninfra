import json
import subprocess
import sys
from pathlib import Path

import pytest


def invoke(src, dst, *args):
    return subprocess.run(
        [sys.executable, "scripts/eval/convert_math500.py", "--input", str(src), "--output", str(dst), *args],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_math500(tmp_path):
    from titaninfra.data.grain_records import inspect, read

    src = tmp_path / "raw.jsonl"
    rows = [dict(unique_id=str(i), problem=" question ", solution="solution\n", level=i, answer="x") for i in range(2)]
    raw = "".join(json.dumps(row) + "\n" for row in rows)
    src.write_text(raw)
    first = None
    for fmt in ("jsonl", "parquet", "lance"):
        dst = tmp_path / f"eval.{fmt}"
        result = invoke(src, dst)
        assert result.returncode == 0, result.stderr
        report = json.loads(result.stdout)
        assert report["count"] == report["accepted"] == report["written"] == report["read_back"] == 2
        assert report["pending"] == report["excluded"] == 0
        records = read(dst, stream_id="math500")
        assert records.source_id != read(src, stream_id="math500").source_id
        for i, (original, record) in enumerate(zip(rows, records, strict=True)):
            assert record.ordinal == i
            assert record.payload == dict(
                original,
                messages=[
                    dict(role="user", blocks=[dict(type="text", text=original["problem"])]),
                    dict(role="assistant", blocks=[dict(type="text", text=original["solution"])]),
                ],
            )
        if first is None:
            first = dst
        else:
            assert inspect(dst, baseline=first).same_identity
    hf = tmp_path / "hf.jsonl"
    assert invoke(src, hf, "--hf", "--stream-id", "validation").returncode == 0
    view = read(hf, stream_id="validation")
    assert view.source_id != records.source_id
    assert view[0].payload == dict(
        rows[0], messages=[dict(role="user", content=" question "), dict(role="assistant", content="solution\n")]
    )
    assert invoke(src, first).returncode == 2 and src.read_text() == raw and inspect(first, baseline=dst).same_identity


@pytest.mark.parametrize(
    "bad",
    [
        "{private",
        '{"problem":"private","solution":"  "}',
        '{"problem":1,"solution":"private"}',
        '{"problem":"private","solution":"x","messages":[]}',
        '{"problem":"private","solution":"x","metric":0.1234567890123456789012345678}',
    ],
)
def test_math500_invalid(tmp_path, bad):
    src = tmp_path / "raw.jsonl"
    dst = tmp_path / "new.lance"
    src.write_text('{"problem":"p","solution":"s"}\n' + bad + "\n")
    result = invoke(src, dst, "--stream-id", "custom")
    assert result.returncode == 2 and "custom ordinal 1:" in result.stderr
    assert "private" not in result.stderr and not dst.exists()
