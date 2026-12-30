"""Keep final-answer abstention separate from raw and eligible scores."""

import asyncio
from dataclasses import replace

import pytest

from tests.rl.test_message_env import (
    _FINAL_ANSWER,
    _OBSERVATION,
    _TOOL_CALL,
    TrackingEnv,
    _make_renderer,
    _run,
    _sample,
    _ScriptedGenerateIds,
)
from titaninfra.config import MessageRolloutConfig
from titaninfra.rl.diagnostics.rollouts import summarize_rollout_groups
from titaninfra.rl.environments import EnvStep
from titaninfra.rl.rubrics.math import kimi_boxed_math_reward
from titaninfra.rl.scheduling.controller import _record_rewards
from titaninfra.rl.types import RolloutGroup, RolloutStatus


def _episode(reward, *, finish="stop", done=True):
    renderer, tokenizer = _make_renderer()
    steps = iter((EnvStep((_OBSERVATION,)), EnvStep(done=done)))
    return asyncio.run(
        _run(
            _sample(),
            environment=TrackingEnv(on_step=lambda _: next(steps)),
            renderer=renderer,
            generate_ids_fn=_ScriptedGenerateIds(
                tokenizer, [(_TOOL_CALL, "stop"), (_FINAL_ANSWER, finish, finish == "stop")]
            ),
            reward_fn=reward,
            config=MessageRolloutConfig(max_turns=2),
        )
    )


def test_kimi_final_rubric_can_abstain_on_length_without_inventing_a_zero():
    cut = _episode(kimi_boxed_math_reward, finish="length")
    assert cut.status is RolloutStatus.TRUNCATED_MAX_LENGTH and cut.reward is None
    group = RolloutGroup("g", cut.sample_id, (cut,))
    assert _record_rewards([group]) == {"g": ()}
    summary = summarize_rollout_groups([group])
    assert summary["generated_tokens"] == sum(len(t.completion.token_ids) for t in cut.turns)
    assert summary["truncated"]["count"] == 1 and summary["eligible_rollouts"] == 0
    assert summary["rewards"]["mean"] is None and summary["rewards"]["per_group"] == []


def test_async_abstention_requires_a_truncation_even_with_a_final_stop():
    async def abstain(sample, completion):
        assert completion.finish_reason == "stop"
        return None

    cut = _episode(abstain, done=False)
    assert cut.status is RolloutStatus.TRUNCATED_MAX_TURNS and cut.reward is None
    with pytest.raises(TypeError, match="got None"):
        _episode(abstain)


def test_prior_length_excludes_whole_trajectory_but_keeps_raw_audit_and_valid_zero():
    # Recreate a recorded trajectory whose final turn alone looks complete.
    win = _episode(kimi_boxed_math_reward)
    assert win.reward.reward == 1.0
    first, last = win.turns
    partial = replace(first, completion=replace(first.completion, finish_reason="length"))
    cut = replace(win, turns=(partial, last))
    assert kimi_boxed_math_reward(_sample(), cut) is None
    zero = _episode(lambda *_: 0.0)
    group = RolloutGroup("g", win.sample_id, (cut, zero, win))
    assert group.candidate_indices == (1, 2)
    assert _record_rewards([group]) == {"g": (1.0, 0.0, 1.0)}
    summary = summarize_rollout_groups([group])
    assert summary["eligible_rollouts"] == 2
    assert summary["rewards"]["mean"] == 0.5
    assert summary["rewards"]["per_group"][0]["rewards"] == [0.0, 1.0]
