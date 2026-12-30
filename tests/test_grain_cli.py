import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def cli(*args, code=0, check_cpu=False):
    command = ["-m", "titaninfra.data.grain_cli"]
    if check_cpu:
        command = ["-c", """
import sys
from titaninfra.data.grain_cli import main
status = main()
assert not {"titaninfra.trainer", "titaninfra.engine", "titaninfra.rl.trainer"} & sys.modules.keys()
import torch
assert not torch.cuda.is_initialized() and not torch.distributed.is_initialized()
raise SystemExit(status)
"""]
    proc = subprocess.run(
        [sys.executable, *command, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == code, proc.stderr
    if code == 2:
        assert proc.stderr and not proc.stdout and "Traceback" not in proc.stderr
        return proc.stderr
    return json.loads(proc.stdout)


def test_preview(tmp_path):
    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({"images": [[b"\xff"]] * 5, "text": ["~b/w=="] * 5}), path)
    assert len(cli("read", path)) == 3
    (row,) = cli("read", path, "--start", 4, "--count", 2)
    assert row["ordinal"] == 4 and row["payload"] == {"images": ["~b/w=="], "text": "~~b/w=="}
    cli("read", path, "--count", 1025, code=2)
    cli("read", path, "--max-bytes", 1, code=2)


def test_chain(tmp_path):
    src = tmp_path / "src"
    (src / "train").mkdir(parents=True)
    (src / "train/x.jsonl").write_text('{"text":"好"}\n{"text":"b"}')
    a, b, c = [tmp_path / f"out.{fmt}" for fmt in ("parquet", "lance", "jsonl")]
    m = cli("write", src, a, "--split", "train", "--stream-id", "demo", "--batch-size", 1)
    assert cli("convert", a, b, "--src-format", "parquet")["digest"] == m["digest"]
    assert cli("convert", b, c, "--dst-format", "jsonl")["read_back"] == 2
    assert cli("inspect", c, "--baseline", src, "--baseline-split", "train", "--baseline-stream-id", "demo")[
        "same_identity"
    ]
    assert cli("inspect", src, "--split", "train", "--stream-id", "demo", "--baseline", b)["same_content"]
    cli("convert", b, c, code=2)
    assert cli("read", c)[0]["payload"] == {"text": "好"}


@pytest.mark.parametrize(
    ("tail", "field", "ordinal"), [("", "count", 1), ('{"x":3}', "payload['x']", 1), ('{"x":2}', "source_id", 0)]
)
def test_mismatch(tmp_path, tail, field, ordinal):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text('{"x":1}\n{"x":2}')
    b.write_text('{"x":1}\n' + tail)
    report = cli("inspect", b, "--baseline", a, code=1)
    assert (report["field"], report["ordinal"]) == (field, ordinal)
    assert report["same_content"] == (field == "source_id")


def test_labels(tmp_path):
    raw, a, b = (tmp_path / p for p in ("raw.jsonl", "a.parquet", "b.lance"))
    raw.write_text('{"name":"own"}')
    m = cli("write", raw, a, "--name", "demo", "--tokenization", "Qwen/Qwen3-8B")
    assert m["tokenization"] == {"name": "Qwen/Qwen3-8B"} and "content_digest" not in m
    assert cli("convert", a, b, "--name", "new")["name"] == "new"
    row = cli("read", b)[0]
    assert row["name"] == "new" and row["payload"] == {"name": "own"}
    report = cli("inspect", b, "--baseline", raw)
    assert report["same_identity"] and report["tokenization"] == m["tokenization"]
    assert "content_digest" not in report
    cli("read", b, "--tokenization", " ", code=2)


def test_errors(tmp_path):
    p = tmp_path / "bad.jsonl"
    cli("read", p, code=2)
    p.write_text("{")
    assert "line 1" in cli("inspect", p, code=2)
    p.write_text("{}")
    cli("read", p, "--format", "parquet", code=2)


def _recipe(src):
    from tests.grain_train_support import recipe

    assets = Path(__file__).parent / "fixtures/tokenizers/qwen3"
    train = recipe(seq_len=128, shuffle=False, tokenizer_path=str(assets))
    stream = dict(local=str(src), data_type="messages", add_bos_eos=False, tokenizer_name="qwen3", repeat=2)
    return dict(train=train.model_dump(mode="json"), streams=[stream])


def test_prepare_raw_and_record_v1_without_a_training_process(tmp_path, monkeypatch):
    from tests.conftest import make_test_model_config

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    src, bundle, path = tmp_path / "train.jsonl", tmp_path / "sft.parquet", tmp_path / "resolved_config.json"
    turns = [dict(role="user", content="hello"), dict(role="assistant", content="hi")]
    raw = "".join(json.dumps(dict(id=i, messages=turns)) + "\n" for i in range(2))
    src.write_text(raw)

    cfg = _recipe(src)
    path.write_text(json.dumps(cfg))
    result = cli("prepare", src, "--recipe", path, check_cpu=True)
    assert result["count"] == 2 and result["bytes"] > 0 and result["layout"] is None
    assert Path(result["manifest"]).is_file() and Path(result["manifest"]).is_relative_to(cache)
    assert src.read_text() == raw

    # A label in RecordV1 is informational. Resolve assets and the stream ID
    # from the ordinary recipe and the bundle's logical identity.
    cli("convert", src, bundle, "--stream-id", "chat", "--tokenization", "label-only")
    before = {p: p.read_bytes() for p in bundle.rglob("*") if p.is_file()}
    cfg = _recipe(bundle)
    del cfg["streams"][0]["tokenizer_name"]
    cfg["hf_ckpt_path"] = cfg["train"].pop("tokenizer_path")
    cfg["model"] = make_test_model_config(name="qwen3/0.6B", attn_mask_type="block_causal").model_dump(mode="json")
    cfg["task_name"] = "sft"
    cfg["sha256"] = sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    path.write_text(json.dumps(cfg))
    args = ("prepare", bundle, "--recipe", path, "--stream-id", "chat", "--prepack")
    result = cli(*args)
    assert result["count"] == 2 and result["layout"] and Path(result["manifest"]).is_file()
    assert json.loads(Path(result["manifest"]).read_text())["sha256"] == result["sha256"]
    assert {p: p.read_bytes() for p in bundle.rglob("*") if p.is_file()} == before
    cfg["train"]["seq_len"] *= 2
    path.write_text(json.dumps(cfg))
    assert "sha256 mismatch" in cli(*args, code=2)


def test_prepare_requires_one_matching_stream_and_real_assets(tmp_path, monkeypatch):
    from titaninfra.data.grain_cli import _parser, _run

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    src, path = tmp_path / "train.jsonl", tmp_path / "recipe.json"
    src.write_text("{}\n")
    cfg = _recipe(src)
    stream = cfg["streams"][0]

    def prepare(*extra):
        path.write_text(json.dumps(cfg))
        _run(_parser().parse_args(["prepare", str(src), "--recipe", str(path), *extra]))

    stream["stream_id"] = "chat"
    stream["local"] = str(tmp_path / "different.jsonl")
    with pytest.raises(ValueError, match="SRC"):
        prepare("--stream-id", "chat")
    stream["local"] = str(src)
    cfg["streams"].append({**stream, "stream_id": "other"})
    with pytest.raises(ValueError, match="exactly one"):
        prepare()
    with pytest.raises(ValueError, match="stream-id"):
        prepare("--stream-id", "missing")
    del stream["tokenizer_name"]
    with pytest.raises(ValueError, match="tokenizer"):
        prepare("--stream-id", "chat")
    cfg["train"]["shuffle"] = True
    with pytest.raises(ValueError, match="shuffle=False"):
        prepare("--stream-id", "other", "--prepack")
    cfg["train"]["tokenizer_path"] = None
    with pytest.raises(ValueError, match="tokenizer_path"):
        prepare("--stream-id", "other")


def test_prepare_never_executes_the_recipe(tmp_path):
    src, path, sentinel = tmp_path / "train.jsonl", tmp_path / "recipe.py", tmp_path / "executed"
    src.write_text("{}\n")
    path.write_text(f"from pathlib import Path\nPath({str(sentinel)!r}).touch()\n")
    cli("prepare", src, "--recipe", path, code=2)
    assert not sentinel.exists()
    path.write_text('{"train":{},"streams":[],"streams":[]}')
    assert "duplicate key" in cli("prepare", src, "--recipe", path, code=2)


def test_prepare_sft(tmp_path):
    from examples.sft import build_config
    from titaninfra.data.grain_records import read
    from titaninfra.data.grain_workers import _open_stream

    _, _, (stream,) = build_config()
    src = tmp_path / "chat.jsonl"
    dst = tmp_path / "chat.parquet"
    messages = [
        dict(role="user", content="天气？"),
        dict(role="assistant", blocks=[dict(type="thinking", text="check"), dict(type="text", text="晴")]),
    ]
    rows = [
        dict(
            id="a",
            system="help",
            messages=messages,
            tools=[dict(name="weather", parameters={})],
            loss_config=dict(type_overrides=dict(thinking=0.5)),
        ),
        dict(id="b", messages=json.dumps(messages)),
    ]
    raw = "".join(json.dumps(row) + "\n" for row in rows)
    src.write_text(raw)
    args = ("convert", src, dst, "--check-messages", "--stream-id", stream.stream_id, "--batch-size", 1)
    result = cli(*args)
    assert result["accepted"] == result["written"] == result["read_back"] == 2
    assert [r.payload for r in read(dst)] == rows
    assert cli("inspect", dst, "--baseline", src, "--baseline-stream-id", stream.stream_id)["same_identity"]
    opened = _open_stream(stream.model_copy(update={"local": str(dst)}))
    assert [r.data for r in opened.take([1, 0])] == rows[::-1]
    cli(*args, code=2)
    assert src.read_text() == raw and [r.payload for r in read(dst)] == rows


def test_prepare_sft_invalid(tmp_path):
    src = tmp_path / "chat.jsonl"
    dst = tmp_path / "chat.lance"
    src.write_text('{"messages":[{"role":"user","content":"hi"}]}\n{"messages":[]}\n')
    error = cli("convert", src, dst, "--check-messages", "--batch-size", 1, code=2)
    assert "ordinal 1" in error and "messages" in error
    assert not dst.exists()


def test_check_messages_preserves_payload(tmp_path):
    from titaninfra.data.grain_records import read

    src = tmp_path / "raw.jsonl"
    parts = [dict(type="thinking", text="why", weight=0.5), dict(type="text", text="yes")]
    image = dict(type="image", source=dict(type="base64", data="YWJj"))
    rows = [
        dict(
            messages=[dict(role="user", blocks=[image]), dict(role="assistant", blocks=parts, weight=0)],
            tools=[dict(name="calc", parameters={})],
            loss_config=dict(type_overrides=dict(thinking=0.5)),
        ),
        dict(messages=[dict(role="assistant", content=parts)]),
    ]
    src.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = ("--check-messages", "--stream-id", "chat", "--batch-size", 1)
    for label in ("qwen3", "other"):
        dst = tmp_path / f"{label}.parquet"
        cli("convert", src, dst, *args, "--tokenization", label)
        view = read(dst)
        assert view.tokenization == {"name": label}
        assert [record.payload for record in view] == rows
    for bad in (dict(content=[image]), dict(content=parts, blocks=parts)):
        src.write_text(json.dumps(rows[0]) + "\n" + json.dumps(dict(messages=[dict(role="assistant", **bad)])) + "\n")
        dst = tmp_path / "bad.lance"
        error = cli("convert", src, dst, *args, "--tokenization", "inkling2_loop", code=2)
        assert "chat ordinal 1: invalid_messages" in error and not dst.exists()


def test_raw_stats(tmp_path):
    from titaninfra.data.grain_records import convert, inspect

    src = tmp_path / "raw.jsonl"
    chat = [
        dict(
            role="user",
            blocks=[dict(type="text", text="secret"), dict(type="image", source=dict(type="base64", data="YQ=="))],
        ),
        dict(role="assistant", content="ok"),
    ]
    rows = [dict(text="secret"), dict(messages=chat), dict(messages=json.dumps(chat)), dict(prompt="secret")]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    expected = dict(
        text_rows=1,
        message_rows=2,
        messages=4,
        roles=dict(user=2, assistant=2),
        user_turns=2,
        image_rows=2,
        images=2,
        other_rows=1,
    )
    assert "stats" not in cli("inspect", src)
    result = cli("inspect", src, "--stats", "--batch-size", 1)
    assert result["count"] == 4 and result["stats"] == expected and "secret" not in json.dumps(result)
    previous = src
    for fmt in ("parquet", "lance", "jsonl"):
        dst = tmp_path / f"bundle.{fmt}"
        convert(previous, dst)
        report = inspect(dst, baseline=src, stats=True, batch_size=1)
        assert report.same_identity and report.same_content and report.stats == expected
        previous = dst


def test_raw_stats_refs(tmp_path):
    from titaninfra.data.grain_records import convert, inspect

    media = tmp_path / "media"
    media.mkdir()
    (media / "a").write_bytes(b"secret")
    src = tmp_path / "raw.jsonl"
    src.write_text(json.dumps(dict(text_segments=["x"], image_refs=["a", "a"], image_positions=[0, 1])))
    dst = tmp_path / "packed.lance"
    convert(src, dst, media_root=media)
    report = inspect(dst, stats=True)
    assert report.stats["images"] == 2 and report.stats["image_rows"] == 1
    assert report.stats == inspect(src, media_root=media, stats=True).stats


@pytest.mark.parametrize(
    "bad",
    [
        dict(messages="secret"),
        dict(messages=[dict(role="user", blocks=["secret"])]),
        dict(images=["secret"], image_positions=[]),
    ],
)
def test_raw_stats_invalid(tmp_path, bad):
    src = tmp_path / "raw.jsonl"
    src.write_text("{}\n" + json.dumps(bad))
    assert cli("inspect", src)["count"] == 2
    error = cli("inspect", src, "--stats", "--stream-id", "chat", code=2)
    assert "chat ordinal 1" in error and "secret" not in error


@pytest.mark.parametrize("encoded", [True, False])
def test_short_preview(tmp_path, encoded):
    from titaninfra.data.grain_records import convert, read

    messages = [
        dict(
            role="user",
            blocks=[
                dict(type="image", source=dict(type="base64", data="MEDIA_SENTINEL")),
                dict(type="text", text="abcdefgh"),
            ],
        ),
        dict(
            role="assistant",
            blocks=[
                dict(type="thinking", text="thinking long"),
                dict(type="tool_use", name="lookup", input={"q": "abcdef"}),
            ],
        ),
        dict(role="tool", content="response"),
        dict(role="assistant", content="ok"),
    ]
    payload = dict(
        text="长文示例不应全部输出",
        messages=json.dumps(messages) if encoded else messages,
        images=["MEDIA_SENTINEL"],
        extra="data:image/png;base64,MEDIA_SENTINEL",
    )
    src = tmp_path / "raw.jsonl"
    raw = json.dumps({"text": "skip"}) + "\n" + json.dumps(payload) + "\n"
    src.write_text(raw)
    original = read(src, stream_id="demo")[1]
    for fmt in ("jsonl", "parquet", "lance"):
        path = tmp_path / f"bundle.{fmt}"
        convert(src, path, stream_id="demo")
        (item,) = cli("read", path, "--start", 1, "--count", 1, "--preview-chars", 4)
        assert item["ordinal"] == 1 and item["stream_id"] == "demo" and item["digest"] == original.digest
        data = item["payload"]
        assert data["text"] == dict(preview="长文示例", length=len(payload["text"]), truncated=True)
        assert [m["role"] for m in data["messages"]] == ["user", "assistant", "tool", "assistant"]
        thinking, call = data["messages"][1]["blocks"]
        assert thinking["type"] == "thinking" and thinking["text"]["preview"] == "thin"
        assert call["type"] == "tool_use" and call["input"]["q"]["length"] == 6
        assert data["messages"][0]["blocks"][0]["source"]["data"]["redacted"]
        assert data["images"][0]["redacted"] and data["extra"]["redacted"]
        assert "MEDI" not in json.dumps(item) and "abcdefgh" not in json.dumps(item)
    assert src.read_text() == raw


def test_preview_safety(tmp_path):
    src = tmp_path / "raw.parquet"
    pq.write_table(pa.table({"blob": [b"SECRET"], "messages": ["invalid SECRET"], "text": ["ok"]}), src)
    (row,) = cli("read", src, "--preview-chars", 64)
    assert row["payload"]["blob"] == dict(redacted=True, bytes=6)
    assert "SECRET" not in json.dumps(row) and row["payload"]["text"] == "ok"
    for opts in [("--preview-chars", 0), ("--preview-chars", 4, "--max-bytes", 1)]:
        assert "SECRET" not in cli("read", src, *opts, code=2)
    invalid = tmp_path / "bad.jsonl"
    invalid.write_text('{"SECRET":1,"SECRET":2}')
    assert "SECRET" not in cli("read", invalid, "--preview-chars", 4, code=2)
