import os
from copy import deepcopy
from pathlib import Path

import pytest

from titaninfra.data.sft.renderer import render_prompt


@pytest.fixture(scope="module", params=["qwen3", "inkling2_loop"])
def family_tok(request):
    from transformers import AutoTokenizer

    root = Path(os.getenv("PREFERENCE_TOKENIZERS", Path(__file__).resolve().parents[1] / "fixtures/tokenizers"))
    return request.param, AutoTokenizer.from_pretrained(
        root / request.param, local_files_only=True, trust_remote_code=False
    )


def msg(role, text, **kw):
    return dict(role=role, blocks=[dict(type="text", text=text)], **kw)


def test_pair(family_tok):
    from titaninfra.data.sft.preference import tokenize_preference

    family, tok = family_tok
    sample = dict(system="brief", messages=[msg("user", "old"), msg("assistant", "history"), msg("user", "2+2?")])
    a = [msg("assistant", "4", weight=0.25)]
    b = [msg("assistant", "3", weight=0.5)]
    before = deepcopy((sample, a, b))
    start, x, y = tokenize_preference(sample, a, b, tok, family)
    ids = render_prompt(sample, tok, family).token_ids
    assert start == len(ids) and before == (sample, a, b)
    for branch, w in [(x, 0.25), (y, 0.5)]:
        assert tuple(branch.input_ids[:start]) == ids and set(branch.labels[:start]) == {-100}
        assert not any(branch.loss_weights[:start])
        assert set(v for v in branch.loss_weights if v) == {w}
        stop = render_prompt(sample, tok, family).stop_token_ids[0]
        assert any(i == label == stop for i, label in zip(branch.input_ids[start:], branch.labels[start:], strict=True))
    with pytest.raises(ValueError, match="length"):
        tokenize_preference(sample, a, b, tok, family, max_length=start)
    for invalid in [a, [], [msg("user", "no")], [msg("assistant", "zero", weight=0.0)]]:
        with pytest.raises(ValueError):
            tokenize_preference(sample, a, invalid, tok, family)


def test_tool(family_tok):
    from titaninfra.data.sft.preference import tokenize_preference

    family, tok = family_tok
    sample = dict(messages=[msg("user", "compute")])
    call = dict(role="assistant", blocks=[dict(type="tool_use", name="sum", id="c", input={"x": 2})])
    result = dict(role="tool", tool_call_id="c", blocks=[dict(type="tool_result", tool_use_id="c", text="receipt")])
    a = [call, result, msg("assistant", "4")]
    start, x, y = tokenize_preference(sample, a, [msg("assistant", "3")], tok, family)
    assert x.input_ids[:start] == y.input_ids[:start]
    assert "receipt" in tok.decode(
        [i for i, label in zip(x.input_ids[start:], x.labels[start:], strict=True) if label == -100]
    )
    with pytest.raises(ValueError):
        tokenize_preference(sample, [call, dict(result, tool_call_id="wrong"), a[-1]], a, tok, family)


def test_structured(family_tok):
    from titaninfra.data.schema import Message, SFTSample, TextBlock
    from titaninfra.data.sft.preference import tokenize_preference

    family, tok = family_tok
    prompt = SFTSample(messages=[Message("user", [TextBlock("Q")])])
    a = [Message("assistant", [TextBlock("A")], weight=0.5)]
    b = [Message("assistant", [TextBlock("B")])]
    start, x, y = tokenize_preference(prompt, a, b, tok, family)
    assert x.input_ids[:start] == y.input_ids[:start]
    assert any(v == 0.5 for v in x.loss_weights)
    with pytest.raises(ValueError):
        tokenize_preference(prompt, a, [msg("assistant", "")], tok, family)
    with pytest.raises(ValueError):
        tokenize_preference(prompt, a, [dict(msg("assistant", "B"), labels=[1])], tok, family)
    if family == "qwen3":
        with pytest.raises(ValueError, match="prefix"):
            tokenize_preference(prompt, [msg("assistant", "\nA"), msg("assistant", "C")], b, tok, family)


def test_supervised_actions(family_tok):
    from titaninfra.data.sft.preference import tokenize_preference

    family, tok = family_tok
    prompt = dict(messages=[msg("user", "compute")])

    def branch(x=2, receipt="4", final="ok"):
        call = dict(type="tool_use", id="call_1", name="double", input={"x": x})
        result = dict(type="tool_result", tool_use_id="call_1", text=receipt)
        return [
            dict(role="assistant", blocks=[call]),
            dict(role="tool", tool_call_id="call_1", blocks=[result]),
            msg("assistant", final),
        ]

    for other in (branch(final="done"), branch(x=3)):
        tokenize_preference(prompt, branch(), other, tok, family)
    with pytest.raises(ValueError, match="equivalent"):
        tokenize_preference(prompt, branch(), branch(receipt="5"), tok, family)
    with pytest.raises(ValueError, match="equivalent"):
        tokenize_preference(
            prompt,
            [msg("assistant", "A", weight=0), msg("assistant", "ok")],
            [msg("assistant", "B", weight=0), msg("assistant", "ok")],
            tok,
            family,
        )


@pytest.mark.parametrize("one_active", [False, True])
def test_masked_body(family_tok, one_active):
    from titaninfra.data.sft.preference import tokenize_preference

    family, tok = family_tok
    prompt = dict(messages=[msg("user", "Q")], loss_config={"type_overrides": {"text": 0.0}})
    a, b = msg("assistant", "4"), msg("assistant", "5")
    if one_active:
        b["blocks"][0]["weight"] = 0.5
    with pytest.raises(ValueError, match="no effective target"):
        tokenize_preference(prompt, [a], [b], tok, family)
    for m in (a, b):
        m["blocks"][0]["weight"] = 0.5
    _, x, y = tokenize_preference(prompt, [a], [b], tok, family)
    assert 0.5 in x.loss_weights and 0.5 in y.loss_weights
