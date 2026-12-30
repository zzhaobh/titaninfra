"""Replay the same candidate across the deterministic verifiers and the judge."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from titaninfra.config import LLMJudgeConfig
from titaninfra.rl.gym.scoring import decimal_exact_reward
from titaninfra.rl.rubrics import llm_judge
from titaninfra.rl.rubrics._text import rollout_text
from titaninfra.rl.rubrics.composed import is_group_candidate
from titaninfra.rl.rubrics.geometry3k import geometry3k_reward
from titaninfra.rl.rubrics.math import boxed_math_reward, kimi_boxed_math_reward, math_reward
from titaninfra.rl.rubrics.qa import qa_reward
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Sample, Turn

_SAMPLE = Sample("s", ({"role": "user", "content": "6 * 7?"},), {"answer": "42"})


def _reply(text, finish="stop", **fields):
    message = {"role": "assistant", "content": text, **fields}
    return Completion((1,), (-0.1,), finish, 0, message, "request")


def _rollout(*replies):
    return Rollout("s", 0, RolloutStatus.COMPLETED, tuple(Turn(reply) for reply in replies))


def test_only_the_final_assistant_text_reaches_answer_extractors():
    tool = _reply("17", "tool_calls", tool_calls=[{"name": "calculator"}])
    final = _reply(" 42\n", reasoning_content="17")
    for candidate in (
        " 42\n",
        final,
        _rollout(tool, final),
        SimpleNamespace(final_text=" 42\n"),
        final.message,
        {"message": final.message, "content": "17"},
        {"message": None, "content": " 42\n"},
    ):
        assert rollout_text(candidate) == " 42\n"
        for score in (math_reward, qa_reward, decimal_exact_reward):
            assert score(_SAMPLE, candidate).reward == 1.0
    assert rollout_text(_rollout(tool, _reply(""))) == ""


@pytest.mark.parametrize("bad", [{"content": []}, {"message": {}, "content": "42"}, _rollout()])
def test_missing_or_malformed_content_cannot_fall_back_to_an_answer(bad):
    for score in (math_reward, qa_reward, decimal_exact_reward):
        with pytest.raises(TypeError, match="cannot extract text"):
            score(_SAMPLE, bad)


def test_truncation_is_checked_by_each_reward_and_the_group_filter():
    stop = _reply(r"\boxed{42}")
    scored = asyncio.run(geometry3k_reward(_SAMPLE, stop))
    assert scored.reward == 1.0 and scored.breakdown["extracted"] == "42"
    assert boxed_math_reward(_SAMPLE, stop).reward == 1.0
    assert is_group_candidate(_rollout(stop))
    cut = _reply(r"\boxed{42}", "length")
    assert rollout_text(cut) == cut.message["content"]
    assert boxed_math_reward(_SAMPLE, cut).reward == 0.0
    geometry = asyncio.run(geometry3k_reward(_SAMPLE, cut))
    assert geometry.reward == 0.0 and geometry.breakdown["extracted"] is None
    late = _rollout(cut, stop)
    assert kimi_boxed_math_reward(_SAMPLE, late) is None and not is_group_candidate(late)


def test_judge_receives_the_verbatim_candidate_and_rejects_bad_input_before_post(monkeypatch):
    sent = []

    def post(config, request):
        prompt = json.loads(request.data)["messages"][-1]["content"]
        sent.append(json.loads(prompt)["candidate"])
        verdict = json.dumps({"score": 1, "reason": "correct"})
        return json.dumps({"choices": [{"message": {"content": verdict}}]}).encode(), 1

    monkeypatch.setattr(llm_judge, "_post", post)
    judge = llm_judge.LLMJudgeReward(LLMJudgeConfig("http://localhost", "test"))
    raw = " 42\n"
    assert judge(_SAMPLE, _reply(raw)).reward == 1
    bad = _reply(raw)
    monkeypatch.delitem(bad.message, "content")
    with pytest.raises(llm_judge.LLMJudgeError, match="invalid judge input"):
        judge(_SAMPLE, bad)
    assert sent == [raw]
