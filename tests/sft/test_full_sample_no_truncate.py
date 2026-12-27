"""Unit tests for full sample no truncate."""

from __future__ import annotations

import pytest

from titaninfra.data.sft.dispatch import tokenize_sample


def _long_sft_sample(n_words: int = 4000) -> dict:
    """Long sft sample."""
    user = " ".join(["explain"] * n_words)
    assistant = " ".join(["because"] * n_words)
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "system": None,
        "tools": None,
    }


def test_oversized_full_sample_raises_with_finite_max_length(qwen3_tokenizer):
    """Verify oversized full sample raises with finite max length."""
    sample = _long_sft_sample()
    full = tokenize_sample(sample, qwen3_tokenizer, family="qwen3", max_length=None)
    total = len(full.input_ids)
    assert total > 8, "fixture 太短，无法触发超长路径"
    tiny = total // 2

    with pytest.raises(ValueError, match="falls mid-segment"):
        tokenize_sample(
            sample,
            qwen3_tokenizer,
            family="qwen3",
            max_length=tiny,
            truncate_at_last_segment=False,
        )


def test_oversized_full_sample_passes_through_with_none_max_length(qwen3_tokenizer):
    """Verify oversized full sample passes through with none max length."""
    sample = _long_sft_sample()
    encoded = tokenize_sample(
        sample,
        qwen3_tokenizer,
        family="qwen3",
        max_length=None,
        truncate_at_last_segment=False,
    )
    assert len(encoded.input_ids) == len(encoded.labels)
    assert len(encoded.input_ids) > 0
    assert any(lbl != -100 for lbl in encoded.labels)


@pytest.mark.parametrize("strategy", ["no_pack", "full_sample"])
def test_retired_stream_option_cannot_truncate_a_conversation(qwen3_tokenizer, strategy):
    from titaninfra.config import StreamConfig
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow

    opts = dict(local="chat", family="qwen3", data_type="messages", pack_strategy=strategy)
    with pytest.warns(FutureWarning, match="truncate_at_last_segment"):
        stream = StreamConfig(**opts, truncate_at_last_segment=True)
    assert stream == StreamConfig(**opts, truncate_at_last_segment=False) == StreamConfig(**opts)
    assert "truncate_at_last_segment" not in stream.model_dump()
    assert "truncate_at_last_segment" not in StreamConfig.model_json_schema()["properties"]
    pair = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]
    gold = tokenize_sample({"messages": pair}, qwen3_tokenizer, family="qwen3")
    rows = [RawRow("s", i, {"messages": pair * n}) for i, n in enumerate((2, 1))]
    rejected, kept = process_window(
        rows, stream, qwen3_tokenizer, seq_len=len(gold.input_ids) - 1, epoch=0, start_ordinal=0
    )
    assert rejected.document is None and rejected.reason == "overlength"
    assert [t[:2] for t in kept.document] == list(zip(gold.input_ids, gold.labels, strict=True))


@pytest.mark.parametrize("mode", ["auto", "manual"])
def test_drop_only_entirely_masked_sft_samples(qwen3_tokenizer, mode):
    from titaninfra.config import StreamConfig
    from titaninfra.data.grain_documents import process_window
    from titaninfra.data.grain_sources import RawRow

    stream = StreamConfig(local="chat", family="qwen3", data_type="messages", sft_mask_mode=mode)
    prompt = {"role": "user", "content": "2+2?"}
    reply = {"role": "assistant", "content": "4"}
    history = [prompt, {**reply, "weight": 0}]
    rows = [RawRow("s", i, {"messages": items}) for i, items in enumerate((history, [*history, prompt, reply]))]
    dropped, kept = process_window(rows, stream, qwen3_tokenizer, seq_len=512, epoch=0, start_ordinal=0)
    assert dropped.reason == "no_supervision" and dropped.document is None
    assert kept.reason is None
    single = tokenize_sample({"messages": [prompt, reply]}, qwen3_tokenizer, family="qwen3", sft_mask_mode=mode)
    assert [t[1] for t in kept.document[1:] if t[1] != -100] == [y for y in single.labels[1:] if y != -100]


def test_turn_limit_keeps_tool_chain_and_observations():
    from titaninfra.data.native_documents import _truncate_turns

    system = {"role": "system", "content": "instructions"}
    past = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "old answer"}]
    current = [
        {"role": "user", "content": "new"},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "result"},
        {"role": "user", "content": "observation", "user_query": False},
        {"role": "assistant", "content": "final answer"},
    ]
    all_messages = [system, *past, *current]
    assert _truncate_turns(all_messages, 1) == [system, *current]
    assert _truncate_turns(all_messages, 2) == all_messages
