"""Deterministic QA reward tests."""

import pytest

from titaninfra.rl.rubrics.qa import normalize_qa_answer, qa_reward
from titaninfra.rl.types import Completion, Rollout, RubricOutput, Sample, Turn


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
        status="completed",
        turns=(Turn(_completion(content)),),
    )


def _sample(references: list[str]) -> Sample:
    return Sample(
        sample_id="s1",
        messages=({"role": "user", "content": "who?"}),
        metadata={"references": references},
    )


def test_qa_normalization():
    assert normalize_qa_answer(" The, quick! ") == "quick"
    assert normalize_qa_answer("An  apple   a day") == "apple day"
    assert normalize_qa_answer("") == ""


def test_qa_reward_exact_match_any_reference():
    out = qa_reward(_sample(["Paris", "City of Paris"]), "Paris!")
    assert isinstance(out, RubricOutput)
    assert out.reward == 1.0
    assert out.breakdown["em"] == 1.0


def test_qa_reward_partial_f1():
    out = qa_reward(_sample(["the quick brown fox"]), "quick fox")
    assert out.breakdown["em"] == 0.0
    assert out.breakdown["f1"] == pytest.approx(0.8)
    assert out.reward == pytest.approx(0.8)


def test_qa_reward_uses_max_f1_over_references():
    out = qa_reward(_sample(["the lazy dog", "brown fox"]), "the fox")
    assert out.breakdown["em"] == 0.0
    assert out.breakdown["f1"] == pytest.approx(2 / 3)
    assert out.reward == pytest.approx(2 / 3)


def test_qa_reward_accepts_metadata_answer_string():
    sample = Sample(
        sample_id="s2",
        messages=({"role": "user", "content": "q"}),
        metadata={"answer": "New York City"},
    )
    assert qa_reward(sample, "new york city!").reward == 1.0


def test_qa_reward_empty_prediction_scores_zero():
    out = qa_reward(_sample(["Paris"]), "")
    assert out.reward == 0.0
    assert out.breakdown["em"] == 0.0
    assert out.breakdown["f1"] == 0.0


def test_qa_reward_breakdown_contains_normalized_prediction():
    out = qa_reward(_sample(["Paris"]), "It is Paris.")
    assert out.breakdown["prediction"] == "it is paris"


def test_qa_reward_reads_canonical_rollout_last_turn():
    out = qa_reward(_sample(["Paris"]), _rollout("Paris."))
    assert out.reward == 1.0
    assert out.breakdown["em"] == 1.0


def test_qa_reward_reads_mapping_message_content():
    rollout = {"message": {"role": "assistant", "content": "Paris."}}
    assert qa_reward(_sample(["Paris"]), rollout).reward == 1.0


@pytest.mark.parametrize("bad_rollout", [object(), 123, 4.5, ["x"], {"unrelated": True}])
def test_qa_reward_rejects_unknown_rollout_types(bad_rollout):
    with pytest.raises(TypeError):
        qa_reward(_sample(["Paris"]), bad_rollout)


def test_qa_reward_requires_references():
    sample = Sample(
        sample_id="s3",
        messages=({"role": "user", "content": "q"}),
        metadata={},
    )
    with pytest.raises(ValueError, match="reference"):
        qa_reward(sample, "Paris")


def test_qa_reward_rejects_empty_reference_list():
    with pytest.raises(ValueError, match="reference"):
        qa_reward(_sample([]), "Paris")


def test_qa_reward_empty_prediction_never_scores_one():
    sample = Sample(
        sample_id="s4",
        messages=({"role": "user", "content": "q"}),
        metadata={"references": ["The!"]},  # normalizes to an empty answer
    )
    out = qa_reward(sample, "")
    assert out.reward == 0.0
    assert out.breakdown["em"] == 0.0
    assert out.breakdown["f1"] == 0.0
