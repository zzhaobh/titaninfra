import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from titaninfra.data.grain_records import convert
from titaninfra.data.sft_utils import load_tokenizer


@pytest.fixture(scope="module")
def assets():
    path = Path(os.environ.get("KIMI_VL_TOKENIZER_DIR", Path(__file__).parent / "fixtures/tokenizers/kimi_vl"))
    if not path.is_dir():
        pytest.skip("requires trusted Kimi-VL tokenizer")
    return path, load_tokenizer(str(path), trust_remote_code=True, local_files_only=True)


def cli(path, root, *args, family="kimi_vl_thinking_2506"):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "titaninfra.data.grain_token_stats",
            str(path),
            "--tokenizer",
            str(root),
            "--family",
            family,
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_qwen2_5_messages(tmp_path, monkeypatch, capsys):
    from titaninfra.data.grain_token_stats import main, token_stats
    from titaninfra.engine.grain import Processor

    root = Path(__file__).parent / "fixtures/tokenizers/qwen2_5"
    if not (root / "tokenizer.json").is_file():
        pytest.skip("requires the local Qwen2.5 tokenizer fixture")
    src = tmp_path / "chat.jsonl"
    row = dict(messages=[dict(role="user", content="hello"), dict(role="assistant", content="world")])
    src.write_text(json.dumps(row) + "\n")
    argv = ["stats", str(src), "--tokenizer", str(root), "--family", "qwen2_5", "--seq-len", "512"]
    monkeypatch.setattr(sys, "argv", argv + ["--data-type", "messages"])
    main()
    report = json.loads(capsys.readouterr().out)
    tok = Processor(str(root), True, "qwen2_5")()
    assert report == token_stats(src, tok, family="qwen2_5", data_type="messages", seq_len=512)
    assert report["accepted"] == 1 and report["pending"] == report["excluded"] == 0
    assert 0 < report["valid_labels"] < report["encoded_tokens"]
    row["messages"][1]["content"] = [dict(type="thinking", thinking="reason"), dict(type="text", text="world")]
    src.write_text(json.dumps(row) + "\n")
    main()
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["accepted"] == 0 and rejected["excluded"] == 1 and rejected["reasons"]
    monkeypatch.setattr(sys, "argv", argv + ["--data-type", "messages", "--no-bos-eos"])
    with pytest.raises(SystemExit):
        main()
    assert "applies only to text" in capsys.readouterr().err


def test_qwen2_5_text(tmp_path, monkeypatch, capsys):
    from contextlib import closing

    from titaninfra.config import StreamConfig
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.data.grain_token_stats import main
    from titaninfra.engine.grain import Processor

    root = Path(__file__).parent / "fixtures/tokenizers/qwen2_5"
    if not (root / "tokenizer.json").is_file():
        pytest.skip("requires the local Qwen2.5 tokenizer fixture")
    src = tmp_path / "text.jsonl"
    text = "hello" + " hello" * 16
    src.write_text(json.dumps(dict(text=text)) + "\n")
    argv = ["stats", str(src), "--tokenizer", str(root), "--family", "qwen2_5", "--seq-len", "8"]
    for flags, length in [([], 18), (["--data-type", "text"], 18), (["--no-bos-eos"], 17)]:
        monkeypatch.setattr(sys, "argv", argv + flags)
        main()
        report = json.loads(capsys.readouterr().out)
        assert report["encoded_tokens"] == report["valid_labels"] == report["max_length"] == length
        assert report["accepted"] == 1 and report["excluded"] == report["pending"] == 0
    hf = Processor(str(root), True, "qwen2_5")()
    assert (hf.bos_token_id, hf.eos_token_id) == (None, 151645)
    raw = hf.encode(text, add_special_tokens=False)
    proc = Processor(str(root), False, "qwen2_5")
    assert proc().encode(text, add_bos=True, add_eos=True) == raw + [151645]
    cfg = GrainLoader.Config(
        streams=[StreamConfig(local=str(src), family="qwen2_5", stream_id="text")],
        processors=[proc],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=152064,
        steps=2,
        shuffle=False,
    )
    with closing(
        cfg.build(dp_world_size=1, dp_rank=0, tokenizer=None, max_context_length=8, num_tokens_per_microbatch=8)
    ) as dl:
        it = iter(dl)
        for step in range(2):
            batch = next(it)
            assert batch.input.tolist() == raw[step * 9 : step * 9 + 8]
            assert batch.labels.tolist() == (raw + [151645])[step * 9 + 1 : step * 9 + 9]
            dl.commit(step)


def test_qwen3_text(tmp_path, monkeypatch, capsys):
    from titaninfra.data.grain_token_stats import main

    root = Path(__file__).parent / "fixtures/tokenizers/qwen3"
    if not (root / "tokenizer.json").is_file():
        pytest.skip("requires the local Qwen3 tokenizer fixture")
    src = tmp_path / "raw.jsonl"
    src.write_text(json.dumps(dict(text="hello" + " hello" * 193)) + "\n")
    argv = ["stats", str(src), "--tokenizer", str(root), "--family", "qwen3", "--seq-len", "8"]
    for flags, expected in [(["--no-bos-eos"], 194), ([], 195)]:
        monkeypatch.setattr(sys, "argv", argv + flags)
        main()
        report = json.loads(capsys.readouterr().out)
        assert report["encoded_tokens"] == report["valid_labels"] == report["max_length"] == expected
        assert report["accepted"] == 1 and report["excluded"] == report["pending"] == 0


@pytest.mark.parametrize("family", ["qwen3", "qwen2_5"])
def test_qwen_marker_contract(tmp_path, monkeypatch, capsys, family):
    from transformers import PreTrainedTokenizerFast

    from titaninfra.data.grain_token_stats import main
    from titaninfra.data.grain_workers import processor_key
    from titaninfra.engine.grain import Processor, Text

    root = Path(__file__).parent / "fixtures/tokenizers" / family
    if not (root / "tokenizer.json").is_file():
        pytest.skip(f"requires the local {family} tokenizer fixture")
    hf = PreTrainedTokenizerFast.from_pretrained(root, local_files_only=True)
    monkeypatch.setattr(PreTrainedTokenizerFast, "from_pretrained", lambda *args, **kwargs: hf)
    factory = Processor(str(root), False, family)
    assert processor_key(Processor(str(root), False, family, add_bos_eos=False)()) == processor_key(Text(hf))
    with pytest.raises(ValueError, match="missing BOS/EOS"):
        Processor(str(root), False, family="other")()
    hf.bos_token = "<|endoftext|>"
    with monkeypatch.context() as patch:
        patch.setattr(type(hf), "bos_token_id", None, raising=False)
        with pytest.raises(ValueError, match="missing BOS/EOS"):
            factory()
    assert processor_key(factory()) == processor_key(Text(hf))
    assert factory().encode("hello", add_bos=True, add_eos=True) == [151643, 14990, 151645]
    assert factory().encode("hello", add_bos=False, add_eos=False) == [14990]
    with monkeypatch.context() as patch:
        patch.setattr(type(hf), "eos_token_id", -1, raising=False)
        with pytest.raises(ValueError, match="invalid tokenizer EOS ID"):
            factory()
    hf.eos_token = None
    with pytest.raises(ValueError, match="missing BOS/EOS"):
        factory()
    monkeypatch.setattr(
        sys, "argv", ["stats", str(tmp_path), "--tokenizer", str(root), "--family", family, "--seq-len", "8"]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "missing BOS/EOS" in capsys.readouterr().err


def test_text(tmp_path, assets):
    root, tok = assets
    src = tmp_path / "raw.jsonl"
    text = "文档 hello " * 32
    raw = json.dumps(dict(text=text)) + "\n" + json.dumps(dict(text=42)) + "\n"
    src.write_text(raw)
    result = cli(src, root, "--seq-len", "8", "--trust-local-code", "--batch-size", "1")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    n = len(tok.encode(text, add_special_tokens=False)) + 2
    assert n > 8 and report["encoded_tokens"] == report["valid_labels"] == report["max_length"] == n
    assert (report["count"], report["accepted"], report["excluded"], report["pending"]) == (2, 1, 1, 0)
    assert report["reasons"] == {"invalid_text": 1}
    assert src.read_text() == raw and list(tmp_path.iterdir()) == [src]
    assert cli(src, root, "--seq-len", "8").returncode == 2


def test_messages(tmp_path, assets):
    from titaninfra.data.grain_token_stats import token_stats

    root, tok = assets
    row = dict(
        messages=[
            dict(role="user", content="题目"),
            dict(role="assistant", blocks=[dict(type="thinking", text="推理"), dict(type="text", text="回答")]),
        ]
    )
    src = tmp_path / "raw.jsonl"
    src.write_text(json.dumps(row) + "\n" + json.dumps(dict(messages=[])) + "\n")
    wire = tok.apply_chat_template(
        [dict(role="user", content="题目"), dict(role="assistant", content="◁think▷推理◁/think▷回答")],
        tokenize=False,
        add_generation_prompt=False,
    )
    n = len(tok.encode(wire, add_special_tokens=False))
    result = cli(
        src,
        root,
        "--seq-len",
        str(n - 1),
        "--trust-local-code",
        "--data-type",
        "messages",
        "--thinking-scale",
        "0",
        "--sft-mask-mode",
        "manual",
    )
    assert result.returncode == 0, result.stderr
    expected = json.loads(result.stdout)
    assert expected["encoded_tokens"] == n and expected["valid_labels"] == len(
        tok.encode("回答<|im_end|>", add_special_tokens=False)
    )
    assert expected["accepted"] == expected["excluded"] == 1 and expected["pending"] == 0
    for fmt in ("parquet", "lance", "jsonl"):
        dst = tmp_path / f"out.{fmt}"
        convert(src, dst)
        report = token_stats(
            dst,
            tok,
            family="kimi_vl_thinking_2506",
            data_type="messages",
            seq_len=n - 1,
            sft_mask_mode="manual",
            thinking_scale=0,
        )
        assert report == expected
        assert not (dst / "stream_stats.json").exists()


def test_sample_mask(tmp_path, assets):
    from titaninfra.data.grain_token_stats import token_stats

    root, tok = assets
    src = tmp_path / "chat.jsonl"
    row = dict(
        messages=[
            dict(role="user", content="题目"),
            dict(role="assistant", blocks=[dict(type="thinking", text="推理"), dict(type="text", text="回答")]),
        ],
        loss_config=dict(type_overrides=dict(thinking=0.5)),
    )
    raw = json.dumps(row) + "\n"
    src.write_text(raw)
    args = ("--trust-local-code", "--seq-len", "512", "--data-type", "messages")
    result = cli(src, root, *args)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (report["accepted"], report["excluded"], report["pending"]) == (1, 0, 0)
    assert report["valid_labels"] == len(tok.encode("◁think▷推理◁/think▷回答<|im_end|>", add_special_tokens=False))
    assert report["message_mask"] == dict(history_scope="all_assistant", type_overrides={})
    opts = dict(family="kimi_vl_thinking_2506", data_type="messages", seq_len=512)
    assert (
        token_stats(src, tok, **opts, sft_mask_mode="manual")
        == token_stats(src, tok, **opts, message_mask={})
        == report
    )
    mask = dict(history_scope="all_assistant", type_overrides=dict(thinking=0.0))
    result = cli(src, root, *args, "--message-mask", json.dumps(mask))
    assert result.returncode == 0, result.stderr
    explicit = json.loads(result.stdout)
    assert explicit["message_mask"] == mask and explicit["valid_labels"] == report["valid_labels"]
    assert src.read_text() == raw and list(tmp_path.iterdir()) == [src]


@pytest.mark.parametrize(
    "args,reason",
    [
        (["--seq-len", "0"], "seq-len"),
        (["--data-type", "messages", "--sft-mask-mode", "auto"], "auto"),
        (["--message-mask", "{}"], "messages"),
        (["--data-type", "messages", "--message-mask", "{}", "--thinking-scale", "0"], "thinking-scale"),
        (["--data-type", "messages", "--message-mask", "{}", "--sft-mask-mode", "auto"], "auto"),
        *[
            (["--data-type", "messages", "--message-mask", value], "message-mask")
            for value in (
                "null",
                "[]",
                "{",
                '{"unknown":1}',
                '{"history_scope":"bad"}',
                '{"type_overrides":{"thinking":-1}}',
            )
        ],
    ],
)
def test_invalid_mask(tmp_path, assets, args, reason):
    root, _ = assets
    result = cli(tmp_path / "absent.jsonl", root, "--seq-len", "512", *args)
    assert result.returncode == 2 and reason in result.stderr and "Traceback" not in result.stderr


def test_thinking_recipe():
    from titaninfra.config import MessageMaskConfig, StreamConfig

    opts = dict(local="x", family="kimi_vl_thinking_2506", data_type="messages")
    for policy in ({}, {"sft_mask_mode": "manual"}, {"message_mask": {}}, {"thinking_scale": 0.0}):
        stream = StreamConfig(**opts, **policy)
        assert stream.sft_mask_mode == "manual"
        assert stream.message_mask == (None if "thinking_scale" in policy else MessageMaskConfig())
        assert StreamConfig.model_validate_json(stream.model_dump_json()) == stream
        assert StreamConfig(**stream.model_dump()).replay_options() == stream.replay_options()
    with pytest.raises(ValueError, match="auto"):
        StreamConfig(**opts, sft_mask_mode="auto")
    with pytest.raises(ValueError, match="thinking_scale"):
        StreamConfig(**opts, message_mask={}, thinking_scale=0)
    for other in (dict(family="kimi_vl"), dict(family="qwen3"), dict(data_type="text")):
        stream = StreamConfig(**(opts | other))
        assert stream.sft_mask_mode == "auto" and stream.message_mask is None


def test_thinking_admission(tmp_path, assets):
    from contextlib import closing
    from functools import partial

    from titaninfra.config import StreamConfig
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.data.grain_sources import RawRow
    from titaninfra.data.grain_token_stats import token_stats

    root, tok = assets
    src = tmp_path / "sample.jsonl"
    row = dict(
        messages=[
            dict(role="user", content="题目"),
            dict(
                role="assistant",
                weight=0.5,
                blocks=[dict(type="thinking", text="推理"), dict(type="text", text="回答")],
            ),
        ],
        loss_config=dict(type_overrides=dict(thinking=0.5)),
    )
    src.write_text(json.dumps(row) + "\n")
    opts = dict(family="kimi_vl_thinking_2506", data_type="messages", sft_mask_mode="manual")
    stream = StreamConfig(local=str(src), stream_id="sample", **opts)
    report = token_stats(src, tok, seq_len=8192, **opts)
    (out,) = process_window([RawRow("s", 0, row)], stream, tok, seq_len=8192, epoch=0, start_ordinal=0)
    assert out.reason is None, (out.reason, report)
    ids, labels, weights = zip(*out.document, strict=True)
    reason = tok.encode("◁think▷推理◁/think▷", add_special_tokens=False)
    answer = tok.encode("回答<|im_end|>", add_special_tokens=False)
    prompt = len(ids) - len(reason) - len(answer)
    assert list(labels) == [-100] * prompt + reason + answer
    assert list(weights) == [0.0] * prompt + [0.25] * len(reason) + [0.5] * len(answer)
    assert (report["accepted"], report["excluded"], report["pending"]) == (1, 0, 0)
    assert report["valid_labels"] == len(reason) + len(answer)
    assert report["encoded_tokens"] == len(ids)
    assert token_stats(src, tok, seq_len=len(ids) - 2, **opts)["reasons"] == {"overlength": 1}
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[partial(load_tokenizer, str(root), trust_remote_code=True, local_files_only=True)],
        asset_files=[
            tuple(str(root / name) for name in ("tiktoken.model", "tokenization_moonshot.py", "tokenizer_config.json"))
        ],
        label_vocab_size=163840,
        pad_id=tok.pad_token_id,
        steps=1,
        shuffle=False,
        weighted=True,
    )
    with closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=len(ids) - 1,
            num_tokens_per_microbatch=len(ids) - 1,
        )
    ) as dl:
        info = dl.prepare_step()
        batch = next(iter(dl))
        assert batch.input.tolist() == list(ids[:-1])
        assert batch.labels.tolist() == list(labels[1:])
        assert batch.model_kwargs["loss_kwargs"]["loss_weights"].tolist() == list(weights[1:])
        assert info.global_loss_tokens == batch.loss_token_counts.item() == report["valid_labels"]
        dl.commit(info.step)


@pytest.fixture(scope="module")
def mini():
    root = Path(__file__).parent / "fixtures/tokenizers/inkling2_loop"
    if not (root / "tokenizer.json").is_file():
        pytest.skip("requires local Inkling Mini assets")
    return root


def test_mini_text(tmp_path, mini, monkeypatch, capsys):
    from titaninfra.data.grain_token_stats import main
    from titaninfra.data.inkling2_tokenizer import MiniText

    src = tmp_path / "text.jsonl"
    text = "hello" + " hello" * 193
    src.write_text(json.dumps(dict(text=text)) + "\n")
    proc = MiniText(str(mini))
    raw = proc.encode(text, add_bos=False, add_eos=False)
    assert proc.encode(text, add_bos=True, add_eos=True) == raw + [200006]
    argv = ["stats", str(src), "--tokenizer", str(mini), "--family", "inkling2_loop", "--seq-len", "8"]
    for flags, expected in [([], len(raw) + 1), (["--no-bos-eos"], len(raw))]:
        monkeypatch.setattr(sys, "argv", argv + flags)
        main()
        report = json.loads(capsys.readouterr().out)
        assert report["encoded_tokens"] == report["valid_labels"] == report["max_length"] == expected > 8
        assert "images" not in report


@pytest.mark.parametrize("vision", [False, True])
def test_mini_messages(tmp_path, mini, vision):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from titaninfra.config import ResolutionPolicy, StreamConfig
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow
    from titaninfra.data.grain_token_stats import token_stats
    from titaninfra.data.packer import MMDoc
    from titaninfra.engine.grain import Processor

    buf = io.BytesIO()
    Image.new("RGB", (80, 40), "red").save(buf, format="PNG")
    image = dict(type="image", source=dict(type="bytes", data=buf.getvalue()))
    rows = [
        dict(
            messages=[
                dict(role="user", blocks=[image] * n + [dict(type="text", text="Question?")]),
                dict(role="assistant", blocks=[dict(type="text", text="Answer", weight=0.5)]),
            ]
        )
        for n in range(3 if vision else 1)
    ]
    if vision:
        src = tmp_path / "chat.parquet"
        source = pa.struct([("type", pa.string()), ("data", pa.binary())])
        block = pa.struct(
            [("type", pa.string()), ("text", pa.string()), ("source", source), ("weight", pa.float64())]
        )
        message = pa.struct([("role", pa.string()), ("content", pa.string()), ("blocks", pa.list_(block))])
        table = pa.table({"messages": pa.array([row["messages"] for row in rows], type=pa.list_(message))})
        pq.write_table(table, src)
    else:
        src = tmp_path / "chat.jsonl"
        src.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tok = Processor(str(mini), True, "inkling2_loop")()
    opts = dict(family="inkling2_loop", data_type="messages", sft_mask_mode="manual", message_mask={})
    if vision:
        opts["resolution_policy"] = ResolutionPolicy(min_pixels=1)
    stream = StreamConfig(local=str(src), stream_id="chat", pack_strategy="full_sample", **opts)
    outcomes = process_window(
        [RawRow("s", i, r) for i, r in enumerate(rows)], stream, tok, seq_len=256, epoch=0, start_ordinal=0
    )
    assert all(o.reason is None for o in outcomes), [o.reason for o in outcomes]
    docs = [o.document.tokens if isinstance(o.document, MMDoc) else o.document for o in outcomes]
    assert all(any(t[2] == 0.5 for t in doc) for doc in docs)
    report = token_stats(src, tok, seq_len=256, **opts)
    assert report["accepted"] == report["count"] == len(rows)
    assert report["valid_labels"] == sum(t[1] != -100 for doc in docs for t in doc)
    assert report["encoded_tokens"] == sum(map(len, docs))
    assert report["max_length"] == max(map(len, docs))
    if vision:
        assert report["images"] == 3
        assert report["image_tokens"] == sum(t[0] == 200054 for doc in docs for t in doc) == 6
    else:
        assert "images" not in report and "image_tokens" not in report
    result = cli(
        src,
        mini,
        "--data-type",
        "messages",
        "--seq-len",
        "256",
        "--sft-mask-mode",
        "manual",
        "--message-mask",
        "{}",
        *(["--vision"] if vision else []),
        family="inkling2_loop",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == report


def test_mini_vision_rejects_jsonl(tmp_path, mini):
    import base64
    import io

    from PIL import Image

    from titaninfra.config import ResolutionPolicy
    from titaninfra.data.grain_token_stats import token_stats
    from titaninfra.engine.grain import Processor

    buf = io.BytesIO()
    Image.new("RGB", (80, 40), "red").save(buf, format="PNG")
    image = dict(
        type="image",
        source=dict(type="base64", media_type="image/png", data=base64.b64encode(buf.getvalue()).decode()),
    )
    row = dict(
        messages=[
            dict(role="user", blocks=[image, dict(type="text", text="Question?")]),
            dict(role="assistant", blocks=[dict(type="text", text="Answer", weight=0.5)]),
        ]
    )
    src = tmp_path / "chat.jsonl"
    src.write_text(json.dumps(row) + "\n")
    tok = Processor(str(mini), True, "inkling2_loop")()
    with pytest.raises(ValueError, match="JSONL.*plain text.*Parquet.*Lance"):
        token_stats(
            src,
            tok,
            family="inkling2_loop",
            data_type="messages",
            sft_mask_mode="manual",
            message_mask={},
            resolution_policy=ResolutionPolicy(min_pixels=1),
            seq_len=256,
        )


def test_kimi_vision_stats_require_audited_local_tokenizer(tmp_path, monkeypatch, capsys):
    from titaninfra.data.grain_token_stats import main

    monkeypatch.setattr(sys, "argv", [
        "stats", "src", "--tokenizer", str(tmp_path), "--family", "kimi_vl",
        "--data-type", "messages", "--seq-len", "256", "--vision",
        "--image-budget", json.dumps(dict(min_side=28, max_side=224, max_tokens_per_image=24, max_tokens_total=48)),
    ])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "Kimi requires --trust-local-code" in capsys.readouterr().err


@pytest.mark.parametrize("family,kind", [("inkling2_loop", "text"), ("qwen3", "messages"), ("kimi_vl", "text")])
def test_vision_requires_supported_image_messages(tmp_path, family, kind, monkeypatch, capsys):
    from titaninfra.data.grain_token_stats import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stats",
            "src",
            "--tokenizer",
            str(tmp_path),
            "--family",
            family,
            "--data-type",
            kind,
            "--seq-len",
            "8",
            "--vision",
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "--vision requires" in capsys.readouterr().err
