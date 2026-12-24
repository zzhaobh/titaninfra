import asyncio
import dataclasses

import pytest

from titaninfra.config import FunctionEnvConfig
from titaninfra.rl.environments.function import FunctionEnvResult, GenerateContext, run_function_rollout
from titaninfra.rl.types import Completion, RolloutStatus, Sample


def _sample():
    return Sample(sample_id="s1", messages=({"role": "user", "content": "1+1?"},), metadata={"answer": "2"})


def _completion(token_ids=(91, 17), finish_reason="stop", policy_version=3):
    return Completion(
        token_ids=token_ids,
        behavior_logprobs=tuple(-0.1 for _ in token_ids),
        message={"role": "assistant", "content": "2"},
        finish_reason=finish_reason,
        policy_version=policy_version,
        request_id="request-1",
    )


def test_function_env_preserves_original_token_ids():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            completion = await ctx.generate(sample.messages)
            return completion

        async def generate(messages):
            return _completion()

        return await run_function_rollout(sample, generate, rollout, lambda sample, rollout: 1.0, 3)

    result = asyncio.run(exercise())
    assert result.status is RolloutStatus.COMPLETED
    assert result.turns[0].completion.token_ids == (91, 17)
    assert result.turns[0].completion.behavior_logprobs == (-0.1, -0.1)
    assert result.reward.reward == 1.0


def test_rollout_fn_may_return_function_env_result():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            completion = await ctx.generate(sample.messages)
            return FunctionEnvResult(completion=completion, done=True)

        async def generate(messages):
            return _completion()

        return await run_function_rollout(sample, generate, rollout, lambda sample, rollout: 0.5, 3)

    result = asyncio.run(exercise())
    assert result.status is RolloutStatus.COMPLETED
    assert result.turns[0].completion.token_ids == (91, 17)
    assert result.reward.reward == 0.5


def test_policy_version_mismatch_raises_value_error():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            return await ctx.generate(sample.messages)

        async def generate(messages):
            return _completion(policy_version=4)

        return await run_function_rollout(sample, generate, rollout, lambda sample, rollout: 1.0, 3)

    with pytest.raises(ValueError, match="policy_version"):
        asyncio.run(exercise())


def test_stop_only_completion_is_policy_result_not_infra():
    async def exercise():
        async def generate(messages):
            return dataclasses.replace(
                _completion(token_ids=(163586,)),
                message={"role": "assistant", "content": ""},
                stop_reason=163586,
            )

        return await run_function_rollout(
            _sample(), generate, None, lambda sample, completion: 0.0, 3
        )

    result = asyncio.run(exercise())
    assert result.status is RolloutStatus.COMPLETED
    assert result.turns[0].completion.token_ids == (163586,)
    assert result.turns[0].completion.message["content"] == ""
    assert result.reward.reward == 0.0


def test_generator_exception_becomes_error_infra_and_skips_reward():
    reward_called = False

    def reward_fn(sample, rollout):
        nonlocal reward_called
        reward_called = True
        return 1.0

    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            return await ctx.generate(sample.messages)

        async def generate(messages):
            raise RuntimeError("backend unavailable")

        return await run_function_rollout(sample, generate, rollout, reward_fn, 3)

    result = asyncio.run(exercise())
    assert result.status is RolloutStatus.ERROR_INFRA
    assert result.turns == ()
    assert not reward_called


def test_rollout_exception_becomes_error_infra():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            raise RuntimeError("rollout exploded")

        async def generate(messages):
            return _completion()

        return await run_function_rollout(sample, generate, rollout, lambda sample, rollout: 1.0, 3)

    result = asyncio.run(exercise())
    assert result.status is RolloutStatus.ERROR_INFRA
    assert result.turns == ()
    assert result.reward is None


def test_cancellation_propagates_instead_of_being_marked_infra():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            raise asyncio.CancelledError()

        async def generate(messages):
            return _completion()

        return await run_function_rollout(sample, generate, rollout, lambda sample, rollout: 1.0, 3)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(exercise())


def test_rollout_returned_completion_with_mismatched_policy_version_raises():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            return _completion(policy_version=4)  # bypasses ctx.generate validation

        async def generate(messages):
            return _completion()

        return await run_function_rollout(sample, generate, rollout, lambda sample, rollout: 1.0, 3)

    with pytest.raises(ValueError, match="policy_version"):
        asyncio.run(exercise())


def test_rollout_returned_function_env_result_with_mismatched_policy_version_raises():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            return FunctionEnvResult(completion=_completion(policy_version=2), done=True)

        async def generate(messages):
            return _completion()

        return await run_function_rollout(sample, generate, rollout, lambda sample, rollout: 1.0, 3)

    with pytest.raises(ValueError, match="policy_version"):
        asyncio.run(exercise())


def test_rubric_exception_propagates_instead_of_becoming_infra_status():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            return await ctx.generate(sample.messages)

        async def generate(messages):
            return _completion()

        def broken_reward(sample, completion):
            raise RuntimeError("rubric bug")

        return await run_function_rollout(sample, generate, rollout, broken_reward, 3)

    with pytest.raises(RuntimeError, match="rubric bug"):
        asyncio.run(exercise())


def test_parse_failure_returned_by_backend_remains_policy_status():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            return await ctx.generate(sample.messages)

        async def generate(messages):
            return _completion(finish_reason="parse_error")

        return await run_function_rollout(sample, generate, rollout, lambda sample, rollout: 0.0, 3)

    result = asyncio.run(exercise())
    assert result.status is RolloutStatus.ERROR_PARSE
    assert RolloutStatus.ERROR_PARSE.is_trainable
    assert result.turns[0].completion.finish_reason == "parse_error"


def test_length_finish_is_a_truncation_status():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            return await ctx.generate(sample.messages)

        async def generate(messages):
            return _completion(finish_reason="length")

        return await run_function_rollout(sample, generate, rollout, lambda sample, rollout: 0.0, 3)

    result = asyncio.run(exercise())
    assert result.status is RolloutStatus.TRUNCATED_MAX_LENGTH
    assert RolloutStatus.TRUNCATED_MAX_LENGTH.is_trainable


def test_timeout_becomes_error_infra():
    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            await asyncio.sleep(10)
            return await ctx.generate(sample.messages)

        async def generate(messages):
            return _completion()

        config = FunctionEnvConfig(timeout_seconds=0.01)
        return await run_function_rollout(
            sample, generate, rollout, lambda sample, rollout: 1.0, 3, config=config
        )

    result = asyncio.run(exercise())
    assert result.status is RolloutStatus.ERROR_INFRA


def test_reward_fn_receives_sample_and_completion_with_original_tokens():
    seen = {}

    def reward_fn(sample, completion):
        seen["sample_id"] = sample.sample_id
        seen["token_ids"] = completion.token_ids
        return 1.0

    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            return await ctx.generate(sample.messages)

        async def generate(messages):
            return _completion(token_ids=(5, 6, 7))

        return await run_function_rollout(sample, generate, rollout, reward_fn, 3)

    result = asyncio.run(exercise())
    assert seen == {"sample_id": "s1", "token_ids": (5, 6, 7)}
    assert result.reward.reward == 1.0


def test_reward_rubric_output_passes_through_unchanged():
    from titaninfra.rl.types import RubricOutput

    rubric = RubricOutput(reward=0.25, breakdown={"correct": 0.25})

    async def exercise():
        sample = _sample()

        async def rollout(sample, ctx):
            return await ctx.generate(sample.messages)

        async def generate(messages):
            return _completion()

        return await run_function_rollout(sample, generate, rollout, lambda sample, completion: rubric, 3)

    result = asyncio.run(exercise())
    assert result.reward is rubric


def test_generate_context_exposes_policy_version():
    async def exercise():
        ctx = GenerateContext(generate_fn=lambda messages: None, policy_version=3)
        assert ctx.policy_version == 3

    asyncio.run(exercise())


def test_run_function_rollout_rejects_max_turns_other_than_one():
    async def exercise():
        config = FunctionEnvConfig(max_turns=2)

        async def generate(messages):
            return _completion()

        with pytest.raises(ValueError, match="max_turns"):
            await run_function_rollout(_sample(), generate, config=config)

    asyncio.run(exercise())


# ---------------------------------------------------------------------------
# FunctionEnvConfig.dataset_kwargs (frozen, serializable construction args)
# ---------------------------------------------------------------------------


def test_function_env_config_dataset_kwargs_defaults_to_empty():
    config = FunctionEnvConfig()

    assert config.dataset_kwargs == {}


def test_function_env_config_dataset_kwargs_are_frozen():
    import pydantic

    config = FunctionEnvConfig(dataset_kwargs={"seed": 7, "max_samples": 4})
    assert config.dataset_kwargs == {"seed": 7, "max_samples": 4}
    with pytest.raises(pydantic.ValidationError):
        config.dataset_kwargs = {"seed": 8}


def test_function_env_config_dataset_kwargs_are_serializable():
    import json

    config = FunctionEnvConfig(dataset_kwargs={"split": "train", "seed": 0, "max_samples": 4})
    dumped = json.loads(json.dumps(config.model_dump()))

    assert dumped["dataset_kwargs"] == {"split": "train", "seed": 0, "max_samples": 4}


def test_function_env_config_dataset_kwargs_reject_non_string_keys():
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        FunctionEnvConfig(dataset_kwargs={7: "seven"})


def test_function_env_config_dataset_kwargs_reject_non_serializable_values():
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        FunctionEnvConfig(dataset_kwargs={"loader": lambda rows: rows})
