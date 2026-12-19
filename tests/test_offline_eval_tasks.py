from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest


def test_tasks(tmp_path):
    from titaninfra.eval.tasks import load_examples

    p = tmp_path / "data.jsonl"
    p.write_text(json.dumps(dict(question="q", problem="p", answer="why #### -1,000")) + "\nbad")
    (x,) = load_examples(p, "gsm8k", limit=1)
    assert x.gold == "-1,000" and x.sample_id == "row-000000"
    assert "####" in str(x.sample_json)
    assert "boxed" in str(load_examples(p, "math500", limit=1)[0].sample_json)
    with pytest.raises(ValueError, match="data.jsonl:2"):
        load_examples(p, "gsm8k")


@pytest.mark.parametrize(
    "row",
    [
        {},
        dict(question="q"),
        dict(question="q", messages=[]),
        dict(messages=[dict(role="assistant", content="x")]),
        *[dict(messages=[dict(role="user", blocks=[dict(type=t, text="x")])]) for t in ("thinking", "image", "tool")],
    ],
)
def test_invalid(tmp_path, row):
    from titaninfra.eval.tasks import load_examples

    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps(row if row == dict(question="q") else dict(row, gold="x")))
    with pytest.raises(ValueError):
        load_examples(p, "jsonl")


def test_system_message(tmp_path):
    from titaninfra.eval.tasks import load_examples

    p = tmp_path / "sys.jsonl"
    p.write_text(
        json.dumps(
            dict(
                id="s1",
                messages=[
                    dict(role="system", content="Reply with a digit."),
                    dict(role="user", content="What is 1+1?"),
                ],
                gold="2",
            )
        )
        + "\n"
    )
    (x,) = load_examples(p, "jsonl")
    assert [m["role"] for m in x.sample_json["messages"]] == ["system", "user"]


def test_dataset(tmp_path, monkeypatch):
    from titaninfra.eval.tasks import load_examples

    rows = []
    ds = {"test": rows}
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(DatasetDict=dict, load_from_disk=lambda _: ds))
    with pytest.raises(ValueError):
        load_examples(tmp_path, "jsonl")
    rows.extend([dict(id="a", messages=[dict(role="user", blocks=[dict(type="text", text="q")])], gold="y")] * 2)
    assert load_examples(tmp_path, "jsonl", limit=1)[0].gold == "y"
    with pytest.raises(ValueError, match="duplicate"):
        load_examples(tmp_path, "jsonl")


@pytest.mark.parametrize(
    "value,score",
    [
        ("x #### +1,000.00", 1),
        ("1000", 1),
        (r"Thus \(\boxed{1000}\) dollars.", 1),
        (r"\boxed{\frac{1000}{1}}", 0),
        (r"\boxed{999} then #### 1000", 1),
        (r"#### 999 then \boxed{1000}", 1),
        ("10,00", 0),
        ("1000 or 2", 0),
        ("NaN", 0),
        ("Inf", 0),
        ("-1000", 0),
    ],
)
def test_numeric(value, score):
    from titaninfra.eval.scoring import score_answer

    assert score_answer(value, "1000", "numeric").score == score


@pytest.mark.parametrize(
    "content,gold,expected",
    [
        (r"\boxed{2}", "2", 1.0),
        (r"\boxed{0.5}", r"\frac{1}{2}", 1.0),
        (r"\boxed{\sqrt{51}}", r"\sqrt{51}", 1.0),
        (r"\boxed{p - q}", "p - q", 1.0),
        (r"\boxed{\text{Evelyn}}", r"\text{Evelyn}", 1.0),
        (r"\left( 3, \frac{\pi}{2} \right)", r"\left( 3, \frac{\pi}{2} \right)", 1.0),
        (r"We get \boxed{4}. Note $5$ is intermediate.", "5", 0.0),
        ("The answer is 42", "42", 1.0),
        ("unknown", "2", 0.0),
    ],
)
def test_math(content, gold, expected):
    from titaninfra.eval.scoring import score_answer

    pytest.importorskip("math_verify")
    assert score_answer(" a\r\nb ", "a\nb", "exact").score == 1
    result = score_answer(content, gold, "math_verify")
    assert result.score == expected
    if expected == 0.0:
        assert result.diagnostics
    with pytest.raises(ValueError):
        score_answer("x", "", "math_verify")
