"""Deterministic math reward tests."""

import pytest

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
    assert extract_boxed_or_last_number("the answer is 42") == "42"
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


def test_math_reward_without_extractable_answer_scores_zero():
    out = math_reward(_sample("9"), "I cannot say")
    assert out.reward == 0.0
    assert out.breakdown["extracted"] is None


def test_math_reward_rejects_nonfinite_expected():
    with pytest.raises(ValueError, match="finite"):
        math_reward(_sample("nan"), "Answer: \\boxed{1}")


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
