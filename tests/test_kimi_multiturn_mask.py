import os
from pathlib import Path

import pytest

from titaninfra.config import StreamConfig
from titaninfra.data.grain_documents import _document
from titaninfra.data.native_documents import _make_messages_doc_iter
from titaninfra.data.sft_utils import load_tokenizer


@pytest.fixture(scope="module")
def tok():
    root = os.getenv("KIMI_VL_TOKENIZER_DIR", str(Path(__file__).parent / "fixtures/tokenizers/kimi_vl"))
    return load_tokenizer(root, local_files_only=True, trust_remote_code=True)


def conversation():
    return [
        dict(role="user", content="A?"),
        dict(role="assistant", content="A", weight=0),
        dict(role="user", content="1+1?"),
        dict(role="assistant", content="2", weight=0.25),
        dict(role="user", content="2+2?"),
        dict(role="assistant", content="4", weight=0.5),
    ]


def config(**kwargs):
    return StreamConfig(local="x", family="kimi_vl", data_type="messages", sft_mask_mode="manual", **kwargs)


@pytest.mark.parametrize("scope", ["all_assistant", "last_user_turn", "last_assistant"])
@pytest.mark.parametrize("grain", [False, True])
def test_scope(tok, scope, grain):
    row = dict(messages=conversation())
    baseline = _document(row, config(), tok, 512, 0)
    cfg = config(message_mask=dict(history_scope=scope))
    doc = _document(row, cfg, tok, 512, 0) if grain else next(_make_messages_doc_iter([row], tok, cfg, 512))
    ids, labels, weights = zip(*doc, strict=True)
    assert list(ids) == [t[0] for t in baseline]
    expected = [("2", 0.25), ("4", 0.5)] if scope == "all_assistant" else [("4", 0.5)]
    assert [(y, w) for _, y, w in doc if y != -100] == [
        (token, w) for answer, w in expected for token in tok.encode(answer + "<|im_end|>", add_special_tokens=False)
    ]
    assert sum(y != -100 for y in labels) == 2 * len(expected)
    assert all(y == (t if w else -100) for t, y, w in doc)
    assert weights[-1] == 0.5


@pytest.mark.parametrize("bad", ["text", "tool_use", "thinking", "block", "sample", "calls"])
def test_reject(tok, bad):
    row = dict(messages=conversation())
    overrides = {}
    if bad == "block":
        row["messages"][-1] = dict(role="assistant", blocks=[dict(type="text", text="4", weight=0)])
    elif bad == "sample":
        row["loss_config"] = dict(type_overrides=dict(text=0.25))
    elif bad == "calls":
        row["messages"][-1]["tool_calls"] = [dict(name="foo")]
    else:
        overrides[bad] = 0.5
    with pytest.raises(ValueError, match="kimi_vl"):
        _document(row, config(message_mask=dict(type_overrides=overrides)), tok, 512, 0)
