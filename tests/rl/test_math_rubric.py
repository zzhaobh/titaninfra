"""Deterministic math reward tests."""

import pytest

from titaninfra.rl.datasets.arithmetic import gsm8k_sample
from titaninfra.rl.rubrics.math import extract_boxed_or_last_number, math_reward
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, RubricOutput, Sample, Turn


def _completion(content: str) -> Completion:
    return Completion(
        token_ids=(11,),
        behavior_logprobs=(-0.1,),
        finish_reason="stop",
        policy_version=0,
        message={"role": "assistant", "content": content},
        request_id="r1",
    )


def _rollout(content: str) -> Rollout:
    return Rollout(
        sample_id="s1",
        policy_version=0,
        status=RolloutStatus.COMPLETED,
        turns=(Turn(_completion(content)),),
    )


def _sample(expected: str) -> Sample:
    return Sample(
        sample_id="s1",
        messages=({"role": "user", "content": "what is the result?"}),
        metadata={"expected": expected, "answer": expected},
    )


def test_math_extracts_boxed_answer():
    assert extract_boxed_or_last_number("work\nAnswer: \\boxed{42}") == "42"
    assert extract_boxed_or_last_number("#### 1,200") == "1200"


def test_extract_prefers_last_boxed_and_strips_commas():
    assert extract_boxed_or_last_number("\\boxed{1} then \\boxed{2,500}") == "2500"


def test_extract_falls_back_to_last_number_in_text():
    for text in ("the answer is 42", "6 * 7 = 42.", 'The total is "42".', "It is (42) clips."):
        assert extract_boxed_or_last_number(text) == "42"
    assert extract_boxed_or_last_number("no answer here") is None


def test_math_reward_accepts_equivalent_canonical_forms():
    sample = _sample("1200")
    out = math_reward(sample, "work\nAnswer: \\boxed{1,200}")
    assert isinstance(out, RubricOutput)
    assert out.reward == 1.0
    assert out.breakdown["correct"] == 1.0
    assert out.breakdown["extracted"] == "1200"


def test_math_reward_accepts_gsm8k_final_value():
    assert math_reward(_sample("72"), "some reasoning\n#### 72").reward == 1.0


def test_math_reward_treats_decimal_forms_as_equal():
    assert math_reward(_sample("42"), "Answer: \\boxed{42.0}").reward == 1.0


def test_math_reward_rejects_wrong_answer():
    out = math_reward(_sample("5"), "Answer: \\boxed{6}")
    assert out.reward == 0.0
    assert out.breakdown["correct"] == 0.0
    assert out.breakdown["extracted"] == "6"


def test_math_reward_handles_plain_text_rollout():
    assert math_reward(_sample("42"), "42").reward == 1.0


def test_math_reward_handles_rollout_objects():
    class FakeRollout:
        final_text = "Answer: \\boxed{7}"

    assert math_reward(_sample("7"), FakeRollout()).reward == 1.0


@pytest.mark.parametrize(
    "text", ["I cannot say", "Work: 9\n#### I do not know", r"\boxed{\frac{1}{9}}", r"Work: 9. Final: \boxed{9"]
)
def test_math_reward_without_extractable_answer_scores_zero(text):
    out = math_reward(_sample("9"), text)
    assert out.reward == 0.0
    assert out.breakdown["extracted"] is None


@pytest.mark.parametrize("expected", ["nan", "1,2,3", "1$2"])
def test_math_reward_rejects_invalid_expected(expected):
    with pytest.raises(ValueError, match="finite"):
        math_reward(_sample(expected), "Answer: \\boxed{1}")


def test_math_reward_ignores_trailing_prose_after_final_value():
    assert math_reward(_sample("72"), "reasoning\n#### 72 clips").reward == 1.0


def test_math_reward_reads_canonical_rollout_last_turn():
    out = math_reward(_sample("42"), _rollout("work\nAnswer: \\boxed{42}"))
    assert out.reward == 1.0
    assert out.breakdown["extracted"] == "42"


def test_math_reward_reads_mapping_message_content():
    rollout = {"message": {"role": "assistant", "content": "Answer: \\boxed{9}"}}
    assert math_reward(_sample("9"), rollout).reward == 1.0
    assert math_reward(_sample("9"), {"content": "\\boxed{9}"}).reward == 1.0


@pytest.mark.parametrize("bad_rollout", [object(), 123, 4.5, ["x"], {"unrelated": True}])
def test_math_reward_rejects_unknown_rollout_types(bad_rollout):
    with pytest.raises(TypeError):
        math_reward(_sample("1"), bad_rollout)


def test_math_reward_rejects_rollout_without_turns():
    empty = Rollout(sample_id="s1", policy_version=0, status=RolloutStatus.COMPLETED, turns=())
    with pytest.raises(TypeError):
        math_reward(_sample("1"), empty)


@pytest.mark.parametrize(
    ("literal", "stored", "value", "fragments"),
    [
        ("1e3", "1e3", "1000", ("1", "3")),
        (".5", ".5", "0.50", ("5",)),
        ("-1.25E-2", "-1.25E-2", "-0.0125", ("-1.25", "-2")),
        ("−.5E+2", "-.5E+2", "-50", ("2",)),
        ("−42", "-42", "-42", ("42",)),
        ("-$5", "-5", "-5", ("5",)),
        ("-$1,200.50", "-1200.50", "-1200.5", ("1200.5",)),
        ("$1,200.50$", "1200.50", "1200.5", ("50",)),
        ("$-1,200.50", "-1200.50", "-1200.5", ("1200.5",)),
    ],
)
@pytest.mark.parametrize("suffix", ["", " total"])
def test_gsm8k_scores_whole_decimals(literal, stored, value, fragments, suffix):
    solution = f"First try\n#### 7\nCorrection\n#### {literal}{suffix}"
    sample = gsm8k_sample({"question": "q", "answer": solution})
    assert sample.metadata["expected"] == sample.metadata["answer"] == stored
    assert math_reward(sample, value).reward == 1.0
    assert math_reward(sample, "#### 7").reward == 0.0
    for prediction in (solution, f"The answer is {literal}.", rf"\boxed{{{literal}}}"):
        assert math_reward(sample, prediction).reward == 1.0
        for fragment in fragments:
            assert math_reward(_sample(fragment), prediction).reward == 0.0


@pytest.mark.parametrize(
    ("invalid", "fragment"),
    [
        ("1/2", "1"), ("1/2", "2"), ("1 / (2)", "2"), ("1,2,3", "123"), ("1, 2, 3", "3"),
        ("1.2.3", "1.2"), ("12+3", "12"), ("12 + 3", "3"), ("1 234", "234"), ("1$2", "12"),
        ("1e+", "1"), ("1e 3", "3"), ("1 e3", "1"), ("1e999999999999999999999", "1"), ("no answer", "7"),
    ],
)
def test_gsm8k_rejects_partial_answers(invalid, fragment):
    solution = f"#### 7\n#### {invalid}"
    with pytest.raises(ValueError, match="####"):
        gsm8k_sample({"question": "q", "answer": solution})
    for prediction in (solution, invalid, rf"\boxed{{{invalid}}}"):
        out = math_reward(_sample(fragment), prediction)
        assert out.reward == 0.0
        assert out.breakdown["extracted"] is None
