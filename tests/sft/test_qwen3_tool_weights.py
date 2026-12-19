import json
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerFast

from titaninfra.data.sft.dispatch import tokenize_sample


@pytest.fixture(scope="module")
def tok():
    return PreTrainedTokenizerFast.from_pretrained(
        str(Path(__file__).parents[1] / "fixtures/tokenizers/qwen3"), local_files_only=True
    )


def sample():
    calls = [dict(type="tool_use", id=str(i), name="foo", input={"n": i}) for i in range(3)]
    calls[0]["weight"] = 0.0
    calls[1]["weight"] = 0.5
    return dict(
        messages=[
            dict(role="user", content="question"),
            dict(role="assistant", weight=0.5, blocks=[dict(type="text", text="body"), *calls]),
            dict(role="tool", content="result", tool_call_id="0"),
            dict(role="assistant", content="done"),
        ]
    )


def test_tool_weights(tok):
    out = tokenize_sample(
        sample(), tok, family="qwen3", sft_mask_mode="manual", loss_config={"type_overrides": {"tool_use": 0.25}}
    )
    starts = [i for i, x in enumerate(out.input_ids) if x == tok.convert_tokens_to_ids("<tool_call>")]
    assert len(starts) == 3
    assert [out.labels[i] for i in starts] == [-100, *[out.input_ids[i] for i in starts[1:]]]
    assert [out.loss_weights[i] for i in starts] == [0, 0.25, 0.125]


@pytest.mark.parametrize("value", [-0.1, 1.1, True, float("nan"), float("inf")])
def test_bad_tool_weight(tok, value):
    from titaninfra.data.schema import InvalidSampleError

    row = sample()
    row["messages"][1]["blocks"][1]["weight"] = value
    with pytest.raises(InvalidSampleError):
        tokenize_sample(row, tok, family="qwen3", sft_mask_mode="manual")


@pytest.mark.parametrize("mode,expected", [("manual", [0, 0.25, 1]), ("auto", [0, 0.5, 2])])
def test_tool_scale(tok, mode, expected):
    row = sample()
    out = tokenize_sample(
        row, tok, family="qwen3", sft_mask_mode=mode, loss_config={"type_overrides": {"tool_use": 2.0}}
    )
    for b in row["messages"][1]["blocks"]:
        b.pop("weight", None)
    ref = tokenize_sample(row, tok, family="qwen3", sft_mask_mode=mode)
    assert ref.input_ids == out.input_ids
    ids = list(out.input_ids)
    starts = [i for i, x in enumerate(ids) if x == tok.convert_tokens_to_ids("<tool_call>")]
    for start, weight in zip(starts, expected, strict=True):
        stop = ids.index(tok.convert_tokens_to_ids("</tool_call>"), start) + 1
        assert list(out.loss_weights[start:stop]) == [weight] * (stop - start)
        assert list(out.labels[start:stop]) == (ids[start:stop] if weight else [-100] * (stop - start))
    end = ids.index(tok.convert_tokens_to_ids("<|im_end|>"), starts[-1])
    assert out.loss_weights[end] == (0.5 if mode == "manual" else 1)
    assert out.labels[end] == ids[end]


def test_grain_tool_weight(tok, tmp_path):
    from contextlib import closing

    from titaninfra.config.data import StreamConfig
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.engine.grain import Processor

    path = tmp_path / "data.jsonl"
    row = sample()
    loss = {"type_overrides": {"tool_use": 0.25}}
    path.write_text((json.dumps(dict(row, loss_config=loss)) + "\n") * 2)
    out = tokenize_sample(row, tok, family="qwen3", sft_mask_mode="manual", loss_config=loss)
    size = 2 * len(out.input_ids) - 1
    stream = StreamConfig(
        local=str(path),
        stream_id="tool",
        data_type="messages",
        tokenizer_name="qwen3",
        sft_mask_mode="manual",
        pack_strategy="full_sample",
    )
    root = Path(tok.name_or_path)
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[Processor(str(root), True)],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=151936,
        pad_id=tok.pad_token_id,
        steps=1,
        shuffle=False,
    )
    with closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=size,
            num_tokens_per_microbatch=size,
        )
    ) as dl:
        info = dl.prepare_step()
        batch = next(iter(dl))
        labels = list(out.labels) * 2
        assert batch.input.tolist() == (list(out.input_ids) * 2)[:-1]
        assert batch.labels.tolist() == labels[1:]
        assert info.global_trajectories == 2
        assert info.global_loss_tokens == batch.loss_token_counts.item() == sum(y != -100 for y in labels[1:])
        assert batch.model_kwargs["loss_kwargs"]["loss_weights"].tolist() == (list(out.loss_weights) * 2)[1:]
        dl.commit(info.step)


@pytest.mark.parametrize("value", [-1, True, 10**400, float("nan"), float("inf")])
def test_bad_tool_override(tok, value):
    from titaninfra.data.schema import InvalidSampleError

    with pytest.raises(InvalidSampleError):
        tokenize_sample(
            sample(), tok, family="qwen3", sft_mask_mode="manual", loss_config={"type_overrides": {"tool_use": value}}
        )


def test_history_tool_weight(tok):
    row = sample()
    row["messages"].extend([dict(role="user", content="next"), dict(role="assistant", content="final")])
    out = tokenize_sample(
        row, tok, family="qwen3", sft_mask_mode="manual", loss_config={"type_overrides": {"tool_use": 0.25}}
    )
    ids = list(out.input_ids)
    assert [out.loss_weights[i] for i, x in enumerate(ids) if x == tok.convert_tokens_to_ids("<tool_call>")] == [
        0,
        0.25,
        0.125,
    ]
    for text in ("question", "result", "next"):
        (token,) = tok.encode(text, add_special_tokens=False)
        i = ids.index(token)
        assert out.labels[i] == -100 and out.loss_weights[i] == 0


@pytest.mark.parametrize("multiplier", [2.1, 3.0])
def test_native_scales(tok, multiplier):
    row = sample()
    blocks = row["messages"][1]["blocks"]
    blocks[0]["weight"] = 0.25
    blocks.insert(0, dict(type="thinking", text="reason", weight=0.0))
    out = tokenize_sample(
        row,
        tok,
        family="qwen3",
        sft_mask_mode="manual",
        loss_config={"type_overrides": {"thinking": 0.5, "tool_use": multiplier, "text": 0.75}},
    )
    ids = list(out.input_ids)
    assert out.loss_weights[ids.index(tok.convert_tokens_to_ids("body"))] == 0.125
    i = ids.index(tok.convert_tokens_to_ids("reason"))
    assert out.labels[i] == -100 and out.loss_weights[i] == 0
    assert [out.loss_weights[i] for i, x in enumerate(ids) if x == tok.convert_tokens_to_ids("<tool_call>")] == [
        0,
        0.25,
        multiplier * 0.5,
    ]
    assert out.loss_weights[ids.index(tok.convert_tokens_to_ids("<|im_end|>"), i)] == 0.5


def test_reject_merge(tok):
    row = sample()
    row["messages"][1]["blocks"][:1] = [dict(type="text", text="hel", weight=0), dict(type="text", text="lo", weight=1)]
    with pytest.raises(ValueError, match="distinct"):
        tokenize_sample(row, tok, family="qwen3", sft_mask_mode="manual")


@pytest.mark.parametrize("scope,expected", [("all_assistant", 1.5), ("last_user_turn", 1.5), ("last_assistant", 0.0)])
def test_grain_three(tok, tmp_path, scope, expected):
    from contextlib import closing

    from titaninfra.config.data import StreamConfig
    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.engine.grain import Processor

    path = tmp_path / "calls.jsonl"
    row = sample()
    path.write_text((json.dumps(row) + "\n") * 2)
    ref = tokenize_sample(row, tok, family="qwen3", sft_mask_mode="manual")
    stream = StreamConfig(
        local=str(path),
        stream_id="q",
        data_type="messages",
        tokenizer_name="qwen3",
        message_mask=dict(history_scope=scope, type_overrides=dict(tool_use=3.0, text=0.25)),
    )
    root = Path(tok.name_or_path)
    size = len(ref.input_ids) * 2 - 1
    cfg = GrainLoader.Config(
        streams=[stream],
        processors=[Processor(str(root), True)],
        asset_files=[(str(root / "tokenizer.json"),)],
        label_vocab_size=151936,
        pad_id=tok.pad_token_id,
        steps=1,
        shuffle=False,
    )
    with closing(
        cfg.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            vision_processor=None,
            max_context_length=size,
            num_tokens_per_microbatch=size,
        )
    ) as dl:
        info = dl.prepare_step()
        batch = next(iter(dl))
        ids = list(ref.input_ids) * 2
        assert batch.input.tolist() == ids[:-1]
        weights = batch.model_kwargs["loss_kwargs"]["loss_weights"].tolist()
        calls = [weights[i - 1] for i, x in enumerate(ids) if x == tok.convert_tokens_to_ids("<tool_call>")]
        assert calls == [0, 0.25 if expected else 0, expected] * 2
        assert batch.labels.tolist() == [x if weight else -100 for x, weight in zip(ids[1:], weights, strict=True)]
        assert info.global_loss_tokens == sum(w > 0 for w in weights)
        assert info.global_trajectories == 2
        dl.commit(info.step)


@pytest.mark.parametrize("mask", [None, {}, {"history_scope": "last_assistant"}])
def test_effort_validation(tok, mask):
    from titaninfra.config.data import StreamConfig
    from titaninfra.data.native_documents import _make_messages_doc_iter

    row = sample()
    row["thinking_intent"] = {"mode": "auto", "effort": "bogus"}
    cfg = StreamConfig(local="x", data_type="messages", family="qwen3", sft_mask_mode="manual", message_mask=mask)
    with pytest.raises(ValueError, match="invalid effort"):
        next(_make_messages_doc_iter([row], tok, cfg, 512, strict=True))


def test_mask_dispatch_parity(tok):
    from titaninfra.config.data import StreamConfig
    from titaninfra.data.native_documents import _make_messages_doc_iter

    row = sample()
    row["loss_config"] = {"type_overrides": {"tool_use": 3.0}}
    cfg = StreamConfig(
        local="x",
        data_type="messages",
        family="qwen3",
        message_mask={"type_overrides": {"tool_use": 2.0, "text": 0.25}},
    )
    doc = next(_make_messages_doc_iter([row], tok, cfg, 512, strict=True))
    expected = tokenize_sample(
        row,
        tok,
        family="qwen3",
        sft_mask_mode="manual",
        loss_config={"type_overrides": {"tool_use": 3.0, "text": 0.25}},
    )
    assert doc == list(zip(expected.input_ids, expected.labels, expected.loss_weights, strict=True))
