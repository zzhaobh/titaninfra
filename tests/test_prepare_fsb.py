import json
import subprocess
import sys
from pathlib import Path

import pytest


def invoke(src, dst):
    return subprocess.run(
        [
            sys.executable,
            "scripts/data/prepare_fsb.py",
            "--input",
            str(src),
            "--output",
            str(dst),
            "--stream-id",
            "fsb",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
    )


def sample(answer):
    return dict(
        id=7,
        messages=[
            dict(role="system", content="help"),
            dict(role="user", content="[INST]问题[/INST]"),
            dict(role="assistant", content=answer),
        ],
    )


@pytest.mark.parametrize("fmt", ["jsonl", "parquet", "lance"])
def test_prepare(tmp_path, fmt):
    from titaninfra.data.grain_records import read

    src = tmp_path / "input.jsonl"
    dst = tmp_path / f"out.{fmt}"
    raw = "".join(
        json.dumps(row) + "\n" for row in [sample("<think>想\n想</think>答案<|eot_id|>"), dict(sample("直接"), id=8)]
    )
    src.write_text(raw)
    result = invoke(src, dst)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["accepted"] == report["written"] == report["read_back"] == 2
    assert (report["count"], report["excluded"], report["pending"]) == (2, 0, 0)
    assert report["cleaned_rows"] == 2 and report["thinking_blocks"] == 1
    records = list(read(dst, stream_id="fsb"))
    assert [(r.ordinal, r.payload["id"]) for r in records] == [(0, 7), (1, 8)]
    assert records[0].payload["messages"] == [
        dict(role="system", content="help"),
        dict(role="user", blocks=[dict(type="text", text="问题")]),
        dict(role="assistant", blocks=[dict(type="thinking", text="想\n想"), dict(type="text", text="答案")]),
    ]
    assert records[1].payload["messages"][-1]["blocks"] == [dict(type="text", text="直接")]
    assert invoke(src, dst).returncode == 2
    assert list(read(dst)) == records and src.read_text() == raw


@pytest.mark.parametrize(
    "bad",
    [
        "{private",
        json.dumps(sample("private<think>x</think>y")),
        json.dumps(sample("<think>private")),
        json.dumps(sample("<think>private</think>")),
        json.dumps(dict(messages=[dict(role="user", content="private")])),
        json.dumps(dict(messages=[dict(role="private", content="x")])),
        json.dumps(dict(messages=[dict(role="user", blocks=[])])),
    ],
)
def test_reject(tmp_path, bad):
    src = tmp_path / "input.jsonl"
    dst = tmp_path / "out.parquet"
    src.write_text(json.dumps(sample("ok")) + "\n" + bad + "\n")
    result = invoke(src, dst)
    assert result.returncode == 2 and "fsb ordinal 1:" in result.stderr
    assert "private" not in result.stderr and not result.stdout and not dst.exists()


def test_stable_origin(tmp_path):
    from titaninfra.data.grain_records import inspect, read

    src = tmp_path / "fsb.jsonl"
    src.write_text(json.dumps(dict(sample("answer"), metric=0.125)) + "\n")
    raw = read(src, stream_id="fsb")
    outputs = []
    for fmt in ("jsonl", "parquet", "lance"):
        dst = tmp_path / f"out.{fmt}"
        result = invoke(src, dst)
        assert result.returncode == 0, result.stderr
        outputs.append(dst)
    assert read(outputs[0]).source_id != raw.source_id
    assert read(outputs[0])[0].payload["metric"] == 0.125
    for dst in outputs[1:]:
        report = inspect(dst, baseline=outputs[0])
        assert report.same_content and report.same_identity
    src.write_text(json.dumps(dict(sample(" answer "), metric=0.125)) + "\n")
    changed = tmp_path / "changed.jsonl"
    assert invoke(src, changed).returncode == 0
    report = inspect(changed, baseline=outputs[0])
    assert report.same_content and not report.same_identity


def test_precision_rejection(tmp_path):
    src = tmp_path / "fsb.jsonl"
    row = json.dumps(sample("private"))
    src.write_text(row + "\n" + row[:-1] + ',"metric":0.1234567890123456789012345678}\n')
    dst = tmp_path / "bad.lance"
    result = invoke(src, dst)
    assert result.returncode == 2 and "fsb ordinal 1:" in result.stderr
    assert "private" not in result.stderr and not dst.exists()
