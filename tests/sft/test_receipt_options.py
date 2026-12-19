import json
import os
from pathlib import Path

import pytest

from titaninfra.data.sft.renderer import render_prompt
from titaninfra.data.sft.rl_prompt import build_rl_prompt_ids
from titaninfra.rl.environments.renderer import FamilyMessageRenderer


def tokenizer(name):
    from transformers import AutoTokenizer

    root = os.getenv("RECEIPT_TOKENIZERS")
    if not root:
        pytest.skip("requires local tokenizer fixtures")
    return AutoTokenizer.from_pretrained(Path(root) / name, local_files_only=True, trust_remote_code=False)


def test_options():
    tok = tokenizer("qwen3")
    user = dict(role="user", content="2+2?")
    sample = dict(messages=[user])
    a = render_prompt(sample, tok, "qwen3")
    assert a.token_ids == (151644, 872, 198, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198)
    assert a.receipt.options["generation_start"] == 12
    sample.update(thinking_intent={"mode": "off"}, history_policy={"keep_last_n": 1})
    sample["messages"] = [user, dict(role="assistant", content="4"), user]
    b = render_prompt(sample, tok, "qwen3", max_length=512)
    opts = json.loads(json.dumps(b.receipt.options))
    sample["thinking_intent"]["mode"] = "on"
    sample["history_policy"]["keep_last_n"] = 2
    assert b.receipt.options == opts
    assert opts["requested_thinking_intent"] == {"mode": "off"} and opts["history_policy"]["keep_last_n"] == 1
    restored = dict(
        messages=sample["messages"],
        thinking_intent=opts["requested_thinking_intent"],
        history_policy=opts["history_policy"],
    )
    assert render_prompt(restored, tok, "qwen3", max_length=opts["max_length"]).token_ids == b.token_ids
    call = dict(type="tool_use", name="sum", id="ref", input={"x": 2})
    result = dict(type="tool_result", tool_use_id="ref", text="private result")
    ms = [user, dict(role="assistant", blocks=[call]), dict(role="tool", tool_call_id="ref", blocks=[result])]
    c = FamilyMessageRenderer(tok, "qwen3").render(ms)
    assert c.receipt.options["prompt_end_role"] == "tool"
    assert c.receipt.options["generation_start"] == len(c.token_ids)
    assert list(c.token_ids) == build_rl_prompt_ids(dict(messages=ms), tok, "qwen3")
    assert "private" not in json.dumps(c.receipt.options)


def test_effort():
    tok = tokenizer("inkling2_loop")
    ms = [dict(role="user", content="secret user")]

    def render(x):
        return FamilyMessageRenderer(
            tok, "inkling2_loop", reasoning_effort=x, system_instruction="secret system"
        ).render(ms)

    a = render("low")
    b = render("high")
    assert a.token_ids != b.token_ids
    opts = json.loads(json.dumps(a.receipt.options))
    assert opts["has_system"] and "secret" not in json.dumps(opts)
    assert render(opts["requested_thinking_intent"]["effort"]).token_ids == a.token_ids


def test_fixed_history_window():
    from titaninfra.data.schema import HistoryPolicy
    from titaninfra.data.sft.history import HistoryWindow

    tok = tokenizer("qwen3")
    msgs = [dict(role="user", content="old"), dict(role="assistant", content="reply"), dict(role="user", content="new")]
    r = FamilyMessageRenderer(tok, "qwen3")
    view = r.render(msgs, history=HistoryWindow(0, 2, HistoryPolicy(keep_last_n=1)))
    opts = json.loads(json.dumps(view.receipt.options))
    assert opts["history_window"] == {"start": 0, "end": 2}
    restored = HistoryWindow(**opts["history_window"], policy=HistoryPolicy(**opts["history_policy"]))
    assert view.token_ids == r.render(msgs, history=restored).token_ids
    assert view.token_ids != r.render(msgs).token_ids
