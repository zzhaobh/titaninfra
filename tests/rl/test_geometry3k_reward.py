"""Geometry3K correctness uses the final box of a completed response."""

import asyncio

import pytest

from titaninfra.rl.types import Completion, Sample

pytest.importorskip("math_verify")


def _score(gold, content, reason="stop"):
    from titaninfra.rl.rubrics.geometry3k import geometry3k_reward

    sample = Sample("geometry3k:train:1", ({"role": "user", "content": "Find x."},), {"answer": gold})
    completion = Completion((1,), (-0.5,), reason, 0, {"role": "assistant", "content": content}, "q")
    return asyncio.run(geometry3k_reward(sample, completion))


@pytest.mark.parametrize(
    ("gold", "prediction", "correct"),
    [
        ("12", "12", True),
        ("12", "13", False),
        ("12", r"12^\circ", True),
        (r"\frac { 3 } { 4 }", "0.75", True),
        (r"2 \sqrt { 3 }", r"\sqrt{12}", True),
        (r"2 \sqrt { 3 }", "3", False),
        (r"12 \pi", r"6\cdot 2\pi", True),
        (r"12 \pi", "12", False),
        ("5:9", "10:18", True),
        ("5:9", "9:5", False),
        ("x < 60", "x > 60", False),
        (r"\angle 8 \cong \angle 2", r"\angle8\cong\angle2", True),
        (r"\angle 8 \cong \angle 2", "2", False),
        ("not enough information", r"\text{Not enough information}", True),
        ("not enough information", "enough information", False),
    ],
)
def test_scores_geometry_answers(gold, prediction, correct):
    output = _score(gold, r"Earlier \boxed{99}, finally \boxed{" + prediction + "}")
    assert output.reward == float(correct)
    assert output.breakdown["extracted"] == prediction


@pytest.mark.parametrize("content", ["The answer is 12.", r"\boxed{12", r"\boxed{}", r"\boxed{12} then \boxed{13}"])
def test_never_uses_a_bare_number_or_earlier_wrong_answer(content):
    assert _score("12", content).reward == 0.0


def test_length_is_not_a_completed_answer_even_if_a_box_is_present():
    output = _score("12", r"\boxed{12}", "length")
    assert output.reward == 0.0
    assert output.breakdown["finish_reason"] == "length"
    assert output.breakdown["extracted"] is None


@pytest.mark.parametrize("bad_gold", [None, "", "   ", "unsupported text", r"\frac{1}{0}"])
def test_invalid_gold_is_a_dataset_error(bad_gold):
    with pytest.raises(ValueError, match="gold"):
        _score(bad_gold, "No answer.")


@pytest.mark.parametrize("status", ["timed_out", "invalid_output", "worker_died"])
def test_scorer_errors_propagate(monkeypatch, status):
    from torchtitan.rl.examples.dapo_math.math_verify_pool import MathVerifyPool, MathVerifyResult

    async def failed_worker(self, response, ground_truth):
        return MathVerifyResult(score=0.0, status=status)

    monkeypatch.setattr(MathVerifyPool, "score", failed_worker)
    with pytest.raises(RuntimeError, match=status):
        _score(r"2\sqrt{3}", r"\boxed{\sqrt{12}}")


@pytest.mark.parametrize("ending", ["", "◁/think▷ no answer", r"◁/think▷ \boxed{13}"])
def test_reasoning_box_alone_does_not_earn_credit(ending):
    assert _score("12", r"◁think▷ a guess \boxed{12}" + ending).reward == 0.0


def test_final_box_is_scored_after_reasoning():
    assert _score("12", r"◁think▷ \boxed{13}◁/think▷ \boxed{12}").reward == 1.0


@pytest.mark.parametrize("box", ["1e100000000", "x=" * 1100 + "12", "a" * 128 + "!"])
def test_generated_expressions_never_reach_unbounded_numeric_parser(monkeypatch, box):
    from titaninfra.rl.rubrics import geometry3k as scorer

    canonical = scorer._canonical_boxed_value

    def checked(text):
        assert text != box, "only bounded, simple numbers may use the in-process fast path"
        return canonical(text)

    async def reject(*args):
        raise RuntimeError("worker boundary")

    monkeypatch.setattr(scorer, "_canonical_boxed_value", checked)
    monkeypatch.setattr(type(scorer._pool()), "score", reject)
    with pytest.raises(RuntimeError, match="worker boundary"):
        _score("12", r"\boxed{" + box + "}")
