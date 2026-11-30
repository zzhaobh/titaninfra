"""Prompt-id preservation contract for the domain records and function env.

P2 Task 2 integration constraint: the prompt ids that reach vLLM come from
the renderer's actual input (``prompt_token_ids`` API, zero jinja on the RL
path), and the training sample must reuse exactly those ids — never
re-tokenized from message text. These tests lock the carrier contract:

* ``Turn`` gains ``prompt_token_ids: tuple[int, ...]`` defaulting to the
  empty tuple, so every existing domain test keeps working unchanged on the
  default path. Provided ids are preserved verbatim (list input is
  normalized to a tuple, matching ``Completion``), and non-integer entries
  (including bools) raise ``ValueError``.
* ``run_function_rollout`` accepts an optional ``prompt_token_ids`` keyword
  (the RolloutService passes the renderer's ids through it) and stores the
  same ids on the produced turn. Invalid ids fail before the backend is
  called. Without the keyword the rollout still completes with an empty
  prompt on the turn.
* End to end, ids flowing through the function environment are the ids the
  training-sample bridge packs in front of the original completion.

The chosen ids below ((10, 11)) correspond to no message text on purpose:
any pass-through break (e.g. text re-tokenization) would change them.
"""

import asyncio

import pytest

from titaninfra.rl.environments.function import FunctionEnvResult, run_function_rollout
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Completion, RolloutStatus, Sample, Turn

_PROMPT_TOKEN_IDS = (10, 11)


def _completion(**overrides) -> Completion:
    kwargs = dict(
        token_ids=(91, 17),
        behavior_logprobs=(-0.1, -0.1),
        finish_reason="stop",
        policy_version=3,
        request_id="request-1",
        message={"role": "assistant", "content": "2"},
    )
    kwargs.update(overrides)
    return Completion(**kwargs)


def _sample():
    return Sample(sample_id="s1", messages=({"role": "user", "content": "1+1?"},), metadata={"answer": "2"})


def test_turn_defaults_to_empty_prompt_token_ids():
    turn = Turn(completion=_completion())
    assert turn.prompt_token_ids == ()


def test_turn_preserves_prompt_token_ids_verbatim():
    turn = Turn(completion=_completion(), prompt_token_ids=_PROMPT_TOKEN_IDS)
    assert turn.prompt_token_ids == (10, 11)


def test_turn_normalizes_list_prompt_token_ids_to_tuple():
    turn = Turn(completion=_completion(), prompt_token_ids=[10, 11])
    assert turn.prompt_token_ids == (10, 11)
    assert isinstance(turn.prompt_token_ids, tuple)


@pytest.mark.parametrize("prompt_token_ids", ((10, True), (10, 1.5), (10, "11")))
def test_turn_rejects_non_integer_prompt_token_ids(prompt_token_ids):
    with pytest.raises(ValueError, match="prompt_token_ids"):
        Turn(completion=_completion(), prompt_token_ids=prompt_token_ids)


def test_function_env_default_path_keeps_prompt_empty():
    async def exercise():
        async def rollout(sample, ctx):
            return await ctx.generate(sample.messages)

        async def generate(messages):
            return _completion()

        return await run_function_rollout(_sample(), generate, rollout, lambda sample, completion: 1.0, 3)

    result = asyncio.run(exercise())
    assert result.status is RolloutStatus.COMPLETED
    assert result.turns[0].prompt_token_ids == ()


def test_function_env_preserves_renderer_prompt_ids():
    async def exercise():
        async def rollout(sample, ctx):
            return await ctx.generate(sample.messages)

        async def generate(messages):
            return _completion()

        return await run_function_rollout(
            _sample(), generate, rollout, lambda sample, completion: 1.0, 3,
            prompt_token_ids=_PROMPT_TOKEN_IDS,
        )

    result = asyncio.run(exercise())
    assert result.status is RolloutStatus.COMPLETED
    assert result.turns[0].prompt_token_ids == (10, 11)


def test_function_env_preserves_prompt_ids_via_function_env_result():
    async def exercise():
        async def rollout(sample, ctx):
            completion = await ctx.generate(sample.messages)
            return FunctionEnvResult(completion=completion, done=True)

        async def generate(messages):
            return _completion()

        return await run_function_rollout(
            _sample(), generate, rollout, lambda sample, completion: 1.0, 3,
            prompt_token_ids=_PROMPT_TOKEN_IDS,
        )

    result = asyncio.run(exercise())
    assert result.turns[0].prompt_token_ids == (10, 11)


@pytest.mark.parametrize("prompt_token_ids", ((10, True), (10, 1.5), (10, "11")))
def test_function_env_rejects_invalid_prompt_ids_before_calling_backend(prompt_token_ids):
    async def exercise():
        async def generate(messages):  # must not be reached
            raise AssertionError("backend called despite invalid prompt_token_ids")

        return await run_function_rollout(
            _sample(), generate, None, None, 3, prompt_token_ids=prompt_token_ids
        )

    with pytest.raises(ValueError, match="prompt_token_ids"):
        asyncio.run(exercise())


def test_prompt_ids_from_the_env_are_the_ids_the_training_sample_packs():
    async def exercise():
        async def rollout(sample, ctx):
            return await ctx.generate(sample.messages)

        async def generate(messages):
            return _completion()

        return await run_function_rollout(
            _sample(), generate, rollout, lambda sample, completion: 1.0, 3,
            prompt_token_ids=_PROMPT_TOKEN_IDS,
        )

    rollout = asyncio.run(exercise())
    sample = rollout_to_training_sample(rollout, 1.0)
    assert sample.token_ids[:2].tolist() == [10, 11]
    assert sample.loss_mask[:2].tolist() == [False, False]
