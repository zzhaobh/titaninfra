import pytest

import titaninfra
from titaninfra.config import MessageMaskConfig, StreamConfig


def test_mask_config():
    assert "MessageMaskConfig" in titaninfra.config.__all__
    assert "MessageMaskConfig" not in titaninfra.__all__

    mask = MessageMaskConfig(type_overrides={"tool_use": 2, "image": 0})
    assert mask.history_scope == "all_assistant"
    for key, value in [
        ("text", True),
        ("text", "2"),
        ("text", -1),
        ("thinking", float("nan")),
        ("tool_use", float("inf")),
        ("bad", 0),
        ("tool_result", 1),
        ("image", 1),
        ("history_summary", 1),
    ]:
        with pytest.raises(ValueError):
            MessageMaskConfig(type_overrides={key: value})
    kwargs = dict(local="x", data_type="messages", family="qwen3")
    assert "message_mask" not in StreamConfig(**kwargs).model_dump()
    stream = StreamConfig(**kwargs, message_mask=mask)
    assert stream.sft_mask_mode == "manual"
    assert StreamConfig.model_validate_json(stream.model_dump_json()).message_mask == mask
    with pytest.raises(ValueError, match="messages"):
        StreamConfig(local="x", message_mask={})
    with pytest.raises(ValueError, match="auto"):
        StreamConfig(**kwargs, message_mask={}, sft_mask_mode="auto")
    with pytest.raises(ValueError, match="thinking_scale"):
        StreamConfig(**kwargs, message_mask={}, thinking_scale=0.1)


@pytest.fixture(scope="module")
def tok():
    from pathlib import Path

    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(
        str(Path(__file__).parent / "fixtures/tokenizers/qwen3"), local_files_only=True
    )


def row():
    return dict(
        messages=[
            dict(role="user", content="hello"),
            dict(role="assistant", content="old"),
            dict(role="user", content="ask"),
            dict(role="assistant", weight=0.5, blocks=[dict(type="tool_use", id="1", name="foo", input={})]),
            dict(role="tool", content="result", tool_call_id="1"),
            dict(
                role="assistant",
                weight=0.5,
                blocks=[dict(type="thinking", text="why", weight=0), dict(type="text", text="done")],
            ),
        ],
        loss_config={"type_overrides": {"text": 0.25}},
    )


@pytest.mark.parametrize(
    "scope,old,tool", [("all_assistant", 0.25, 1), ("last_user_turn", 0, 1), ("last_assistant", 0, 0)]
)
@pytest.mark.parametrize("factor", [2, 3])
def test_native(tok, scope, old, tool, factor):
    from titaninfra.data.native_documents import _make_messages_doc_iter

    cfg = StreamConfig(
        local="x",
        data_type="messages",
        family="qwen3",
        message_mask=dict(history_scope=scope, type_overrides=dict(tool_use=factor, text=0, thinking=0.5)),
    )
    doc = next(_make_messages_doc_iter([row()], tok, cfg, 512))
    ids, labels, weights = zip(*doc, strict=True)
    assert labels == tuple(t if w else -100 for t, w in zip(ids, weights, strict=True))
    for word, w in [("old", old), ("<tool_call>", tool * factor / 2), ("result", 0), ("why", 0), ("done", 0.125)]:
        assert weights[ids.index(tok.convert_tokens_to_ids(word))] == w
    assert weights[-2] == 0.5


def test_grain(tok, tmp_path):
    import json
    from contextlib import closing
    from pathlib import Path

    from titaninfra.data.grain_loader import GrainLoader
    from titaninfra.engine.grain import Processor

    path = tmp_path / "data.jsonl"
    path.write_text((json.dumps(row()) + "\n") * 2)
    stream = StreamConfig(
        local=str(path),
        data_type="messages",
        stream_id="demo",
        tokenizer_name="qwen3",
        message_mask=dict(history_scope="last_assistant"),
    )
    root = Path(tok.name_or_path)
    from titaninfra.data.native_documents import _make_messages_doc_iter

    size = 2 * len(next(_make_messages_doc_iter([row()], tok, stream, 512))) - 1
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
        w = batch.model_kwargs["loss_kwargs"]["loss_weights"]
        assert info.global_loss_tokens == batch.loss_token_counts.item() == (w > 0).sum().item()
        assert (batch.labels.ne(-100) == w.gt(0)).all()
        assert w[batch.input.tolist().index(tok.convert_tokens_to_ids("done")) - 1] == 0.125
        assert tok.convert_tokens_to_ids("<tool_call>") not in batch.labels.tolist()


def test_kimi():
    import os
    from pathlib import Path

    from titaninfra.data.grain_documents import THINKING_2506, _document
    from titaninfra.data.sft_utils import load_tokenizer

    root = os.getenv("KIMI_VL_TOKENIZER_DIR", str(Path(__file__).parent / "fixtures/tokenizers/kimi_vl"))
    tok = load_tokenizer(root, local_files_only=True, trust_remote_code=True)
    cfg = StreamConfig(
        local="x",
        data_type="messages",
        family=THINKING_2506,
        message_mask=dict(type_overrides=dict(text=0, thinking=0.5)),
    )
    sample = row()
    sample["messages"] = [sample["messages"][0], sample["messages"][-1]]
    doc = _document(sample, cfg, tok, 512, 0)
    assert doc[-1][2] == 0.5 and doc[-2][2] == 0.125
    assert all(y == -100 and w == 0 for _, y, w in doc[:-2])
