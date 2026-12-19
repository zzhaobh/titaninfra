import json
import subprocess
import sys
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from titaninfra.data.grain_records import convert, inspect, read


def invoke(src, dst, kind):
    return subprocess.run(
        [
            sys.executable,
            "scripts/data/prepare_sft.py",
            "--input",
            str(src),
            "--output",
            str(dst),
            "--format",
            kind,
            "--stream-id",
            "messages",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
    )


def chat(answer):
    return [dict(role="user", content="Q"), dict(role="assistant", content=answer, weight=0.0)]


def test_formats(tmp_path):
    src = tmp_path / "raw.jsonl"
    rows = [
        dict(
            uid=i,
            messages=chat("<think>plan</think> A"),
            loss_config={"type_overrides": {"text": 0.25, "thinking": 0.0}},
            meta={"rank": i},
        )
        for i in range(2)
    ]
    raw = "".join(json.dumps(row) + "\n" for row in rows)
    src.write_text(raw)
    bundle = tmp_path / "input.lance"
    convert(src, bundle)
    first = tmp_path / "out.jsonl"
    for fmt in ("jsonl", "parquet", "lance"):
        dst = tmp_path / f"out.{fmt}"
        res = invoke(bundle if fmt == "lance" else src, dst, "openai-thinking")
        assert res.returncode == 0, res.stderr
        report = json.loads(res.stdout)
        assert report["count"] == report["accepted"] == report["written"] == report["read_back"] == 2
        for i, (r, old) in enumerate(zip(read(dst, stream_id="messages"), rows, strict=True)):
            assert r.ordinal == i and r.payload == dict(
                old,
                source_messages=old["messages"],
                messages=[
                    dict(role="user", blocks=[dict(type="text", text="Q")]),
                    dict(
                        role="assistant",
                        weight=0.0,
                        blocks=[dict(type="thinking", text="plan"), dict(type="text", text="A")],
                    ),
                ],
            )
        assert inspect(dst, baseline=first).same_identity
    assert invoke(src, first, "openai-thinking").returncode == 2
    assert src.read_text() == raw and inspect(first, baseline=dst).same_content


@pytest.mark.parametrize(
    "kind,row,question",
    [
        ("alpaca", dict(instruction="Q", input="C", output="A"), "Q\n\nC"),
        ("qa", dict(prompt="Q", solution="A"), "Q"),
        ("qa-system", dict(context="system", question="Q", answer="A"), "Q"),
        (
            "sharegpt",
            dict(conversations=[{"from": "human", "value": "Q"}, {"from": "gpt", "value": "A", "weight": 0.5}]),
            "Q",
        ),
        ("sharegpt-alt", dict(conversations=chat("A")), "Q"),
        ("freetext", dict(content="Joe: Q\n\nJane: A"), "Q"),
    ],
)
def test_adapter(tmp_path, kind, row, question):
    src = tmp_path / "raw.parquet"
    dst = tmp_path / "out.lance"
    pq.write_table(pa.Table.from_pylist([dict(row, id=42)]), src)
    res = invoke(src, dst, kind)
    assert res.returncode == 0, res.stderr
    record = read(dst)[0].payload
    msgs = record.pop("messages")
    assert record == pq.read_table(src).to_pylist()[0]
    assert msgs[-2]["blocks"][0]["text"] == question and msgs[-1]["blocks"][0]["text"] == "A"
    if kind == "qa-system":
        assert msgs[0] == dict(role="system", content="system")
    if kind.startswith("sharegpt"):
        assert msgs[-1]["weight"] == row["conversations"][-1]["weight"]


def test_business_exclusion(tmp_path):
    src = tmp_path / "raw.lance"
    lance.write_dataset(
        pa.Table.from_pylist([dict(question="secret", answer=""), dict(question="Q", answer="A")]), str(src)
    )
    ids = []
    for kind in ("qa", "qa-system"):
        dst = tmp_path / f"{kind}.parquet"
        res = invoke(src, dst, kind)
        assert res.returncode == 0 and "messages ordinal 0" in res.stderr and "secret" not in res.stderr
        info = json.loads(res.stdout)
        assert [info[k] for k in ("count", "accepted", "excluded", "pending", "written", "read_back")] == [
            2,
            1,
            1,
            0,
            1,
            1,
        ]
        assert sum(info["reasons"].values()) == 1
        ids.append(read(dst).source_id)
    assert ids[0] != ids[1]


@pytest.mark.parametrize(
    "kind,row",
    [
        ("qa", dict(question="secret", answer="A", messages=[])),
        ("qa", dict(question="secret", answer="A", weight=0.3)),
        ("openai-thinking", dict(messages=chat("secret<think>x</think>A"))),
        ("openai-thinking", dict(messages=chat("<think>secret"))),
        ("openai-thinking", dict(messages=chat("secret"), source_messages=[])),
        ("openai-thinking", dict(messages=chat("secret"), loss_config="bad")),
        ("sharegpt-alt", dict(conversations=chat("secret") + [dict(role="other", content="bad")])),
        ("freetext", dict(content="secret\n\nA: a\n\nB: b")),
    ],
)
def test_reject(tmp_path, kind, row):
    src = tmp_path / "raw.jsonl"
    dst = tmp_path / "out.jsonl"
    src.write_text(json.dumps(row) + "\n")
    res = invoke(src, dst, kind)
    assert res.returncode == 2 and "messages ordinal 0" in res.stderr and "secret" not in res.stderr
    assert not dst.exists() and not res.stdout
