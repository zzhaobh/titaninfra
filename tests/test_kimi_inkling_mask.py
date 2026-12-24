import os
from pathlib import Path

import pytest

from titaninfra.config import StreamConfig
from titaninfra.data.grain_documents import THINKING_2506, _document

INK = "inkling2_loop"
SCOPES = ["all_assistant", "last_user_turn", "last_assistant"]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    from titaninfra.data.sft_utils import load_tokenizer

    root = Path(__file__).parent / "fixtures/tokenizers"
    return {
        INK: AutoTokenizer.from_pretrained(str(root / INK), local_files_only=True),
        THINKING_2506: load_tokenizer(
            str(os.getenv("KIMI_VL_TOKENIZER_DIR", root / "kimi_vl")), local_files_only=True, trust_remote_code=True
        ),
    }


def encode(tok, family, messages, overrides, scope="all_assistant", sample=None):
    cfg = StreamConfig(
        local="x", family=family, data_type="messages", message_mask=dict(history_scope=scope, type_overrides=overrides)
    )
    return _document(dict(messages=messages, loss_config=dict(type_overrides=sample or {})), cfg, tok, 512, 0)


@pytest.mark.parametrize("family", [INK, THINKING_2506])
def test_overflow(tokenizer, family):
    messages = [dict(role="user", content="ask"), dict(role="assistant", content="yes")]
    with pytest.raises(ValueError, match="text weight"):
        encode(tokenizer[family], family, messages, {"text": 1e40})


@pytest.mark.parametrize("scope", SCOPES)
def test_kimi(tokenizer, scope):
    tok = tokenizer[THINKING_2506]
    messages = [
        dict(role="user", content="ask", weight=1.0),
        dict(
            role="assistant",
            weight=0.5,
            blocks=[dict(type="thinking", text="why", weight=0.0), dict(type="text", text="yes")],
        ),
    ]
    doc = encode(tok, THINKING_2506, messages, dict(thinking=2, text=0), scope, dict(text=3))
    n = len(tok.encode("yes", add_special_tokens=False))
    assert [w for _, _, w in doc] == [0.0] * (len(doc) - n - 1) + [1.5] * n + [0.5]
    assert all(y == (t if w else -100) for t, y, w in doc)
    with pytest.raises(ValueError, match="unsupported"):
        encode(tok, THINKING_2506, messages, dict(tool_use=2))


@pytest.mark.parametrize("scope", SCOPES)
def test_inkling(tokenizer, scope):
    tok = tokenizer[INK]
    messages = [
        dict(role="user", content="ask"),
        dict(role="assistant", content="old", weight=0.25),
        dict(role="user", content="again"),
        dict(
            role="assistant",
            weight=0.5,
            blocks=[
                dict(type="thinking", text="why", weight=0.0),
                dict(type="text", text="body", weight=0.25),
                dict(type="tool_use", id="a", name="foo", input={}),
            ],
        ),
        dict(role="tool", tool_call_id="a", content="result"),
        dict(role="assistant", weight=0.0, content="mute"),
        dict(role="assistant", weight=0.5, content="done"),
    ]
    doc = encode(tok, INK, messages, dict(thinking=2, text=0, tool_use=3), scope, dict(text=0.5))
    ids, labels, weights = zip(*doc, strict=True)
    assert all(y == (t if w else -100) for t, y, w in doc)
    active = scope != "last_assistant"
    for word, expected in [
        ("old", 0.125 if scope == "all_assistant" else 0),
        ("why", 0),
        ("body", 0.125 if active else 0),
        ("<|content_invoke_tool_json|>", 1.5 if active else 0),
        ("result", 0),
        ("mute", 0),
        ("done", 0.25),
    ]:
        assert weights[ids.index(tok.encode(word, add_special_tokens=False)[0])] == expected
    assert [w for t, _, w in doc if t == 200006] == [
        0.25 if scope == "all_assistant" else 0,
        0.5 if active else 0,
        0,
        0.5,
    ]
