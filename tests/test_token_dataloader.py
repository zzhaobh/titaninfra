"""CPU unit tests for the MDS-free general TokenTextDataLoader."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch

from titaninfra.config.data import StreamConfig
from titaninfra.data.token_dataloader import TokenTextDataLoader, compute_repeat_plan, load_stream_rows

TOK_DIR = Path(__file__).resolve().parent / "fixtures" / "tokenizers" / "qwen3"


@pytest.fixture(scope="module")
def base_tokenizer():
    pytest.importorskip("torchtitan")
    if not (TOK_DIR / "tokenizer.json").is_file():
        pytest.skip("qwen3 tokenizer fixture not downloaded")
    from torchtitan.components.tokenizer import HuggingFaceTokenizer

    return HuggingFaceTokenizer.Config().build(tokenizer_path=str(TOK_DIR))


def _write_text_jsonl(path: Path, count: int, prefix: str) -> Path:
    rows = [{"text": f"{prefix} document {i}: " + "hello world " * (20 + i % 7)} for i in range(count)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _cfg(streams, **kwargs):
    kwargs.setdefault("label_vocab_size", 151936)
    kwargs.setdefault("num_workers", 0)
    return TokenTextDataLoader.Config(streams=streams, **kwargs)


def test_text_proportion_and_state_roundtrip(tmp_path, base_tokenizer):
    p0 = _write_text_jsonl(tmp_path / "a.jsonl", 30, "alpha")
    p1 = _write_text_jsonl(tmp_path / "b.jsonl", 30, "beta")
    streams = [
        StreamConfig(local=str(p0), tokenizer_name="qwen3", proportion=0.5),
        StreamConfig(local=str(p1), tokenizer_name="qwen3", proportion=0.5),
    ]
    cfg = _cfg(streams, shuffle=True, shuffle_seed=123)
    r0 = TokenTextDataLoader(
        cfg, dp_world_size=2, dp_rank=0, tokenizer=base_tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    r1 = TokenTextDataLoader(
        cfg, dp_world_size=2, dp_rank=1, tokenizer=base_tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    first0 = [next(r0) for _ in range(5)]
    first1 = [next(r1) for _ in range(5)]
    assert all(b.input.shape == (64,) and b.labels.shape == (64,) for b in first0)
    assert all(not torch.equal(a.input, b.input) for a, b in zip(first0, first1, strict=True))

    state = r0.state_dict()
    expected_next = [next(r0) for _ in range(4)]
    restored = TokenTextDataLoader(
        cfg, dp_world_size=2, dp_rank=0, tokenizer=base_tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    restored.load_state_dict(state)
    got_next = [next(restored) for _ in range(4)]
    for exp_b, got_b in zip(expected_next, got_next, strict=True):
        assert torch.equal(exp_b.input, got_b.input)
        assert torch.equal(exp_b.labels, got_b.labels)
        assert torch.equal(exp_b.positions, got_b.positions)


def test_messages_native_family_and_loss_mask(tmp_path):
    from titaninfra.data.sft_utils import load_hf_tokenizer

    if not (TOK_DIR / "tokenizer.json").is_file():
        pytest.skip("qwen3 tokenizer fixture not downloaded")
    hf_tok = load_hf_tokenizer(str(TOK_DIR))
    rows = [
        {
            "messages": [
                {"role": "user", "blocks": [{"type": "text", "text": f"What is {i}+{i}?"}]},
                {"role": "assistant", "blocks": [{"type": "text", "text": f"It is {2 * i}."}]},
            ]
        }
        for i in range(1, 25)
    ]
    src = tmp_path / "sft.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    s = StreamConfig(
        local=str(src),
        data_type="messages",
        tokenizer_name="qwen3",
        pack_strategy="full_sample",
        truncate_at_last_segment=True,
    )
    cfg = _cfg([s], hf_tokenizer_path=str(TOK_DIR), repeat=True)
    loader = TokenTextDataLoader(
        cfg, dp_world_size=1, dp_rank=0, tokenizer=hf_tok, max_context_length=96, num_tokens_per_microbatch=96
    )
    batches = [next(loader) for _ in range(3)]
    all_labels = torch.cat([b.labels for b in batches])
    assert (all_labels == -100).any(), "prompt labels must be masked"
    assert (all_labels != -100).any(), "assistant labels must be unmasked"
    valid = all_labels[all_labels != -100]
    assert bool(((valid >= 0) & (valid < 151936)).all())


def test_repeat_plan_and_finite_loader_budget(tmp_path, base_tokenizer):
    p = _write_text_jsonl(tmp_path / "repeat.jsonl", 40, "repeat")
    s = StreamConfig(local=str(p), tokenizer_name="qwen3", repeat=2)
    rows = [load_stream_rows(s)]
    derived_steps, weights = compute_repeat_plan(
        rows,
        [s],
        base_tokenizer,
        None,
        seq_len=64,
        local_batch_size=1,
        gas=1,
        dp_world_size=1,
        shuffle=False,
        shuffle_seed=42,
    )
    assert derived_steps >= 1 and sum(weights) == pytest.approx(1.0)

    cfg = _cfg([s], repeat=True, shuffle=False, shuffle_seed=42, training_steps=derived_steps)
    loader = TokenTextDataLoader(
        cfg, dp_world_size=1, dp_rank=0, tokenizer=base_tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    batches = list(loader)
    assert derived_steps <= len(batches) < derived_steps * 4 + 10

    # Validator replaces repeat field on Config via dataclasses.replace.
    val_cfg = dataclasses.replace(cfg, repeat=False)
    vloader = TokenTextDataLoader(
        val_cfg, dp_world_size=1, dp_rank=0, tokenizer=base_tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    vb = list(vloader)
    assert len(vb) > 0 and isinstance(vb[0].input, torch.Tensor)
