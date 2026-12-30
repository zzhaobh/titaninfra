"""Online Kimi math scores use answer text while preserving sampled actions."""

import asyncio

import pytest

from titaninfra.config import FunctionRubricConfig
from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups
from titaninfra.rl.environments.function import run_function_rollout
from titaninfra.rl.rubrics.math import boxed_math_reward, kimi_boxed_math_reward, score_kimi_boxed_math
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, Sample, Turn

_SAMPLE = Sample("s1", ({"role": "user", "content": "solve"},), metadata={"expected": "42"})


def _completion(text: str, finish: str = "stop") -> Completion:
    return Completion(
        token_ids=(11, 12, 163586),
        behavior_logprobs=(-0.1, -0.2, -0.3),
        finish_reason=finish,
        policy_version=0,
        message={"role": "assistant", "content": text},
        request_id="r1",
    )


def _run(completion: Completion, reward_fn=kimi_boxed_math_reward) -> Rollout:
    async def generate(messages):
        assert messages == _SAMPLE.messages
        return completion

    return asyncio.run(run_function_rollout(_SAMPLE, generate, reward_fn=reward_fn))


def test_explicit_function_binding_preserves_existing_baseline_and_sampled_actions():
    from titaninfra.rl.runtime.monarch import _resolve_trusted_path

    cfg = FunctionRubricConfig(fn=kimi_boxed_math_reward)
    assert cfg.fn == "titaninfra.rl.rubrics.math:kimi_boxed_math_reward"
    reward = _resolve_trusted_path(cfg.fn, what="rubric.fn")
    completion = _completion(r"◁think▷\boxed{42}◁/think▷No final answer.")
    assert _run(completion, boxed_math_reward).reward.reward == 1.0
    rollout = _run(completion, reward)
    assert rollout.turns[0].completion is completion
    assert rollout.reward.reward == 0.0
    assert rollout.reward.breakdown["extracted"] is None


@pytest.mark.parametrize(
    ("text", "extracted", "reward"),
    [
        (r"◁think▷\boxed{42}◁/think▷\boxed{7}", "7", 0.0),
        (r"◁think▷\boxed{42}◁/think▷\boxed{", None, 0.0),
        (r"◁think▷\boxed{42}", None, 0.0),
        (r"◁/think▷\boxed{42}", None, 0.0),
        (r"◁think▷a◁/think▷◁think▷b◁/think▷\boxed{42}", None, 0.0),
        (r"prefix ◁think▷a◁/think▷\boxed{42}", None, 0.0),
        (r"<think>\boxed{42}</think>", None, 0.0),
        (r"◁think▷a◁/think▷42", None, 0.0),
        (r"◁think▷a◁/think▷\boxed{1} then \boxed{\frac{84}{2}}", r"\frac{84}{2}", 1.0),
        (r"◁think▷\boxed{1}◁/think▷\boxed{\$42}", r"\$42", 1.0),
        (r"\boxed{$42.00}", "$42.00", 1.0),
        (r"\boxed{\$73}", r"\$73", 0.0),
        (r"\boxed{\$4,2}", r"\$4,2", 0.0),
        (r"\boxed{\$42 + 1}", r"\$42 + 1", 0.0),
        (r"\boxed{\$42} then \boxed{6}", "6", 0.0),
        (r"\boxed{42}", "42", 1.0),
    ],
)
def test_raw_and_native_scores_agree_on_the_final_answer(text, extracted, reward):
    result = score_kimi_boxed_math(text, "42", finish_reason="stop")
    assert result == kimi_boxed_math_reward(_SAMPLE, _completion(text))
    assert result.reward == reward
    assert result.breakdown == {"correct": reward, "extracted": extracted, "expected": "42"}


def test_kimi_currency_format_is_limited_to_complete_predicted_amounts():
    reply = r"\boxed{\$1,042.00}"
    assert score_kimi_boxed_math(reply, "1042", finish_reason="stop").reward == 1.0
    assert _run(_completion(r"\boxed{\$42}"), boxed_math_reward).reward.reward == 0.0
    with pytest.raises(ValueError, match="expected answer"):
        score_kimi_boxed_math(reply, "$1042", finish_reason="stop")


def test_any_length_finish_excludes_all_turns_but_keeps_cost_and_completed_zero():
    text = r"◁think▷a◁/think▷\boxed{42}"
    assert score_kimi_boxed_math(text, "42", finish_reason="length") is None
    cut = _run(_completion(text, "length"))
    assert cut.status is RolloutStatus.TRUNCATED_MAX_LENGTH
    assert cut.reward is None
    late = Rollout("s1", 0, RolloutStatus.COMPLETED, (*cut.turns, Turn(_completion(text))))
    assert kimi_boxed_math_reward(_SAMPLE, late) is None
    wrong = _run(_completion(r"\boxed{0}"))
    right = _run(_completion(text))
    group = RolloutGroup("g1", "s1", (wrong, cut, late, right))
    assert group.candidate_indices == (0, 3)
    summary = summarize_rollout_groups((group,))
    assert summary["truncated"] == {"count": 2, "ratio": 0.5}
    assert summary["generated_tokens"] == 15
    assert summary["success"]["known"] == 2
    assert summary["rewards"]["mean"] == 0.5


def test_completed_missing_reward_and_invalid_inputs_still_fail():
    with pytest.raises(TypeError):
        _run(_completion("no answer"), lambda *_: None)
    with pytest.raises(ValueError, match="expected answer"):
        score_kimi_boxed_math(r"\boxed{42}", "?", finish_reason="stop")
    with pytest.raises(ValueError, match="finish_reason"):
        score_kimi_boxed_math(r"\boxed{42}", "42", finish_reason="abort")
