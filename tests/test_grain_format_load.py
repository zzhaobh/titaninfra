import json
from dataclasses import replace

import pytest

from tests.test_grain_loader import build, config
from titaninfra.config.data import StreamConfig
from titaninfra.data.grain_records import convert


def step(dl):
    info = dl.prepare_step()
    it = iter(dl)
    batches = []
    for _ in range(info.gas):
        b = next(it)
        batches.append(
            (b.input.tolist(), b.labels.tolist(), b.to_input_dict("cpu")["loss_kwargs"]["loss_weights"].tolist())
        )
    dl.commit(info.step)
    return info.plan_digest, info.realized_digest, batches, dl.state_dict()


def test_chain(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(
        "".join(
            json.dumps(dict(text=t, id=i) if i else dict(text=t)) + "\n"
            for i, t in enumerate(["abcd", "xyz", "abc", "wxyz"] * 2)
        )
    )
    a, b = tmp_path / "a.parquet", tmp_path / "b.lance"
    convert(raw, a, stream_id="x")
    convert(a, b)
    stream = StreamConfig(
        local=str(raw), stream_id="x", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack"
    )
    cfg = config(stream, weighted=True)
    ref = build(cfg)
    try:
        state = step(ref)[-1]
        for path in (a, b):
            other = build(
                replace(cfg, streams=[stream.model_copy(update={"local": str(path)})], num_workers=int(path == b))
            )
            try:
                other.load_state_dict(state)
                actual = step(other)
                assert actual == step(ref)
                state = actual[-1]
            finally:
                other.close()
    finally:
        ref.close()
    with pytest.raises(ValueError):
        build(config(stream.model_copy(update={"local": str(a), "stream_id": "bad"})))


def test_messages_eval(tmp_path):
    from tests.test_grain_loader import qwen

    raw = tmp_path / "eval"
    raw.mkdir()
    msg = [
        dict(role="user", blocks=[dict(type="text", text="q")]),
        dict(role="assistant", weight=0.4, blocks=[dict(type="text", text="answer")]),
    ]
    (raw / "x.jsonl").write_text(json.dumps(dict(messages=msg)) + "\n")
    dst = tmp_path / "v.lance"
    convert(tmp_path, dst, split="eval", stream_id="v")

    def evaluate(path):
        c = StreamConfig(
            local=str(path),
            split="eval",
            stream_id="v",
            data_type="messages",
            tokenizer_name="qwen3",
            sft_mask_mode="manual",
        )
        cfg = config(
            c,
            processors=[qwen],
            asset_files=[("tests/fixtures/tokenizers/qwen3/tokenizer.json",)],
            label_vocab_size=152064,
        ).for_validation(-1)
        dl = cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            max_context_length=512,
            num_tokens_per_microbatch=512,
            vision_processor=None,
        )
        (b,) = list(dl)
        return b.input.tolist(), b.labels.tolist(), b.to_input_dict("cpu")["loss_kwargs"]["loss_weights"].tolist()

    assert evaluate(tmp_path) == evaluate(dst) == evaluate(dst)


def test_origin_and_legacy(tmp_path):
    from titaninfra.data.grain_packing import digest
    from titaninfra.data.grain_records import read, write

    raw = tmp_path / "raw.jsonl"
    other = tmp_path / "other.jsonl"
    raw.write_text('{"text":"abcd"}\n{"text":"xyz"}\n' * 5)
    other.write_text(raw.read_text() + '{"text":"changed"}\n')
    stream = StreamConfig(
        local=str(raw), stream_id="x", tokenizer_name="test", add_bos_eos=False, pack_strategy="no_pack"
    )
    ref = build(config(stream, weighted=True))
    try:
        state = step(ref)[-1]
        old = json.loads(state["data_plan"])
        del old["logical"]
        del old["checksum"]
        old["checksum"] = digest(old)
        legacy = {"data_plan": json.dumps(old, sort_keys=True, separators=(",", ":")).encode()}
        ref.load_state_dict(legacy)
    finally:
        ref.close()
    dst = tmp_path / "forged.parquet"
    write(replace(read(other, stream_id="x"), _origin=read(raw).source_id), dst)
    dl = build(config(stream.model_copy(update={"local": str(dst)}), weighted=True))
    try:
        with pytest.raises(ValueError, match="logical"):
            dl.load_state_dict(state)
        with pytest.raises(ValueError, match="legacy"):
            dl.load_state_dict(legacy)
    finally:
        dl.close()
