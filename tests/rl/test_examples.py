"""RED tests for the math/QA example environments (plan Task 6).

These tests pin the production interface that ``examples/rl/math_env.py`` and
``examples/rl/qa_env.py`` must implement, wired through the existing slime-style
function adapter ``titaninfra.rl.environments.function.run_function_rollout``:

- ``rollout(sample, ctx)`` is an async single-turn function that obtains its
  completion exclusively through ``ctx.generate`` (a ``GenerateContext``); the
  sample's message tuple reaches the backend unchanged (no copy, no re-render).
- ``reward(sample, completion)`` scores the original completion through the
  canonical math/QA rubrics and returns a ``RubricOutput``.
- ``build_dataset(...)`` constructs the fixed-seed dataset config used by the
  recipe (arithmetic for math, pinned-revision SQuAD train for QA).
- The original sampled completion object — token ids and behavior logprobs —
  is stored in the rollout turn untouched; nothing rebuilds raw tokens.
- Untrusted sample/dataset fields are inert data: they are never imported or
  executed. Illegal message roles are rejected by the canonical ``Completion``
  record, and a completion produced by a different policy version aborts the
  rollout with ``ValueError`` instead of being scored.

All generation is faked offline; no test touches the network or a GPU.
"""

from __future__ import annotations

import asyncio
import copy
import inspect

import pytest

from examples.rl import math_env, qa_env
from titaninfra.rl.datasets.arithmetic import ArithmeticDataset
from titaninfra.rl.datasets.squad import SQUAD_REVISION, SQuADDataset
from titaninfra.rl.environments.function import GenerateContext, run_function_rollout
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, RubricOutput, Sample


def _math_sample(expected: str = "4", **metadata: object) -> Sample:
    return Sample(
        sample_id="math-1",
        messages=({"role": "user", "content": "Compute (2 + 2) ="},),
        metadata={"expected": expected, "answer": expected, **metadata},
    )


def _qa_sample(references: tuple[str, ...] = ("Paris", "City of Paris")) -> Sample:
    return Sample(
        sample_id="qa-1",
        messages=({"role": "user", "content": "What is the capital of France?"},),
        metadata={"references": list(references)},
    )


def _completion(content: str, token_ids: tuple[int, ...] = (91, 17), policy_version: int = 0) -> Completion:
    return Completion(
        token_ids=token_ids,
        behavior_logprobs=tuple(-0.05 * (index + 1) for index in range(len(token_ids))),
        finish_reason="stop",
        policy_version=policy_version,
        message={"role": "assistant", "content": content},
        request_id="req-1",
    )


def _run_rollout(sample: Sample, rollout_fn, reward_fn, backend) -> Rollout:
    return asyncio.run(
        run_function_rollout(
            sample,
            backend,
            rollout_fn=rollout_fn,
            reward_fn=reward_fn,
            policy_version=0,
        )
    )


# ---------------------------------------------------------------------------
# Function-environment closed loop (single-turn rollout + reward)
# ---------------------------------------------------------------------------


def test_math_env_closed_loop_scores_correct_answer():
    sample = _math_sample("4")
    messages_before = copy.deepcopy(sample.messages)
    seen: list[tuple[object, ...]] = []
    captured: dict[str, object] = {}
    backend_completion = _completion("work\nAnswer: \\boxed{4}", token_ids=(7, 8, 9))

    async def backend(messages):
        seen.append(messages)
        return backend_completion

    async def probing_rollout(sample, ctx):
        captured["ctx"] = ctx
        return await math_env.rollout(sample, ctx)

    result = _run_rollout(sample, probing_rollout, math_env.reward, backend)

    assert result.status is RolloutStatus.COMPLETED
    assert isinstance(captured["ctx"], GenerateContext)
    assert captured["ctx"].policy_version == 0
    assert isinstance(result.reward, RubricOutput)
    assert result.reward.reward == 1.0
    assert result.reward.breakdown["correct"] == 1.0
    # The rollout went through GenerateContext exactly once, unchanged.
    assert seen == [sample.messages]
    assert seen[0] is sample.messages
    # Original sampled completion is stored untouched — raw tokens are never rebuilt.
    assert result.turns[0].completion is backend_completion
    assert result.turns[0].completion.token_ids == (7, 8, 9)
    assert result.turns[0].completion.behavior_logprobs == backend_completion.behavior_logprobs
    # Input sample is unchanged by the rollout.
    assert sample.messages == messages_before


def test_math_env_reward_rejects_wrong_answer():
    async def backend(messages):
        return _completion("Answer: \\boxed{5}")

    result = _run_rollout(_math_sample("4"), math_env.rollout, math_env.reward, backend)
    assert result.status is RolloutStatus.COMPLETED
    assert result.reward.reward == 0.0


def test_qa_env_closed_loop_matches_any_reference():
    sample = _qa_sample()
    seen: list[tuple[object, ...]] = []

    async def backend(messages):
        seen.append(messages)
        return _completion("City of Paris")

    result = _run_rollout(sample, qa_env.rollout, qa_env.reward, backend)
    assert result.status is RolloutStatus.COMPLETED
    assert result.reward.reward == 1.0
    assert result.reward.breakdown["em"] == 1.0
    assert seen == [sample.messages]


def test_qa_env_reward_reports_partial_f1():
    sample = _qa_sample(("the quick brown fox",))

    async def backend(messages):
        return _completion("quick fox")

    result = _run_rollout(sample, qa_env.rollout, qa_env.reward, backend)
    assert result.reward.reward == pytest.approx(0.8)
    assert result.reward.breakdown["f1"] == pytest.approx(0.8)


def test_example_rollout_fns_are_single_turn_functions_of_sample_and_ctx():
    for env in (math_env, qa_env):
        assert inspect.iscoroutinefunction(env.rollout)
        assert list(inspect.signature(env.rollout).parameters) == ["sample", "ctx"]
        assert list(inspect.signature(env.reward).parameters) == ["sample", "completion"]


def test_example_rollout_rejects_foreign_policy_version():
    async def backend(messages):
        return _completion("Answer: \\boxed{4}", policy_version=1)

    with pytest.raises(ValueError, match="policy_version"):
        _run_rollout(_math_sample("4"), math_env.rollout, math_env.reward, backend)


@pytest.mark.parametrize("role", ["system", "user", "tool"])
def test_completion_rejects_illegal_assistant_role(role):
    with pytest.raises(ValueError, match="role"):
        Completion(
            token_ids=(1,),
            behavior_logprobs=(-0.1,),
            finish_reason="stop",
            policy_version=0,
            message={"role": role, "content": "x"},
            request_id="req-1",
        )


def test_untrusted_sample_metadata_is_never_executed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "pwned"
    evil = f"__import__('pathlib').Path({str(marker)!r}).write_text('x')"
    sample = _math_sample("4", payload=evil)
    messages_before = copy.deepcopy(sample.messages)

    async def backend(messages):
        return _completion("Answer: \\boxed{4}")

    result = _run_rollout(sample, math_env.rollout, math_env.reward, backend)
    assert not marker.exists()
    assert result.status is RolloutStatus.COMPLETED
    assert result.reward.reward == 1.0
    assert sample.messages == messages_before


# ---------------------------------------------------------------------------
# Fixed-seed dataset construction
# ---------------------------------------------------------------------------


def test_math_env_build_dataset_is_fixed_seed():
    cfg_a = math_env.build_dataset()
    cfg_b = math_env.build_dataset()
    assert isinstance(cfg_a, ArithmeticDataset.Config)
    assert cfg_a == cfg_b
    assert cfg_a.seed == 0
    samples_a = list(cfg_a.build())
    assert samples_a == list(cfg_b.build())
    assert math_env.build_dataset(seed=1).build().__next__() != samples_a[0]


def test_qa_env_build_dataset_pins_revision_split_and_seed():
    cfg_a = qa_env.build_dataset()
    cfg_b = qa_env.build_dataset()
    assert isinstance(cfg_a, SQuADDataset.Config)
    assert cfg_a == cfg_b
    assert cfg_a.seed == 0
    assert cfg_a.split == "train"
    assert cfg_a.revision == SQUAD_REVISION
    other = qa_env.build_dataset(seed=7)
    assert other.seed == 7
    assert other != cfg_a
