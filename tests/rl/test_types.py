import math

import pytest

from titaninfra.rl.algorithms.grpo import GRPOConfig
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn


def _completion(**overrides):
    kwargs = dict(
        token_ids=(11, 12),
        behavior_logprobs=(-0.1, -0.2),
        finish_reason="stop",
        policy_version=0,
        request_id="r1",
        message={"role": "assistant", "content": "4"},
    )
    kwargs.update(overrides)
    return Completion(**kwargs)


def test_completion_rejects_logprob_length_mismatch():
    with pytest.raises(ValueError, match="behavior_logprobs"):
        Completion(
            token_ids=(11, 12), behavior_logprobs=(-0.1,), message={"role": "assistant", "content": "4"},
            finish_reason="stop", policy_version=0, request_id="r1",
        )


def test_completion_rejects_nonfinite_behavior_logprob():
    with pytest.raises(ValueError, match="finite"):
        Completion(
            token_ids=(11,), behavior_logprobs=(math.nan,), message={"role": "assistant", "content": "4"},
            finish_reason="stop", policy_version=0, request_id="r1",
        )


def test_grpo_config_is_strict():
    with pytest.raises(ValueError):
        GRPOConfig(
            group_size=2, num_prompts_per_step=1, clip_epsilon=0.2, kl_coef=0.0,
            normalize_advantage=True, advantage_epsilon=1e-6,
            loss_reduction="sequence_mean", unknown=True,
        )


def test_infra_status_is_not_trainable():
    assert not RolloutStatus.ERROR_INFRA.is_trainable


def test_completion_is_frozen():
    completion = _completion()
    with pytest.raises(AttributeError):
        completion.token_ids = (1,)
    with pytest.raises(AttributeError):
        completion.finish_reason = "length"


def test_completion_retains_required_fields():
    completion = _completion()
    assert completion.token_ids == (11, 12)
    assert completion.behavior_logprobs == (-0.1, -0.2)
    assert completion.finish_reason == "stop"
    assert completion.policy_version == 0
    assert completion.message == {"role": "assistant", "content": "4"}
    assert completion.request_id == "r1"


def test_completion_accepts_optional_fields():
    completion = _completion(
        rollout_id="ro1",
        provenance="behavior",
        tokenizer_version="tok-v1",
        wall_time_ms=12.5,
        behavior_request_ids=("r1", "r2"),
        num_turns=1,
        num_behavior_calls=1,
    )
    assert completion.rollout_id == "ro1"
    assert completion.provenance == "behavior"
    assert completion.behavior_request_ids == ("r1", "r2")


def test_completion_rejects_empty_token_ids():
    with pytest.raises(ValueError, match="token_ids"):
        _completion(token_ids=(), behavior_logprobs=())


def test_completion_rejects_nonfinite_token_id():
    with pytest.raises(ValueError, match="token_ids"):
        _completion(token_ids=(11, math.inf))


def test_completion_rejects_non_assistant_message_role():
    with pytest.raises(ValueError, match="assistant"):
        _completion(message={"role": "user", "content": "hi"})


def test_completion_accepts_empty_content_for_stop_only_turn():
    completion = _completion(
        message={"role": "assistant", "content": ""}, stop_reason=163586
    )
    assert completion.message["content"] == ""
    assert completion.stop_reason == 163586


def test_completion_rejects_missing_or_nonstring_content():
    with pytest.raises(ValueError, match="content"):
        _completion(message={"role": "assistant"})
    with pytest.raises(ValueError, match="content"):
        _completion(message={"role": "assistant", "content": None})


def test_completion_rejects_non_dict_message():
    with pytest.raises(ValueError, match="message"):
        _completion(message="hello")


def test_completion_rejects_empty_request_id():
    with pytest.raises(ValueError, match="request_id"):
        _completion(request_id="")


def test_completion_rejects_negative_policy_version():
    with pytest.raises(ValueError, match="policy_version"):
        _completion(policy_version=-1)


def test_completion_rejects_bool_policy_version():
    with pytest.raises(ValueError, match="policy_version"):
        _completion(policy_version=True)


def test_completion_rejects_bool_behavior_logprob():
    with pytest.raises(ValueError, match="behavior_logprobs"):
        _completion(behavior_logprobs=(True,))


def test_completion_rejects_empty_optional_ids():
    with pytest.raises(ValueError, match="rollout_id"):
        _completion(rollout_id="")
    with pytest.raises(ValueError, match="tokenizer_version"):
        _completion(tokenizer_version="")


def test_completion_defaults_stop_reason_to_none():
    completion = _completion()
    assert completion.stop_reason is None


def test_completion_accepts_stop_reason_int_and_string():
    assert _completion(stop_reason=163586).stop_reason == 163586
    assert _completion(stop_reason="</s>").stop_reason == "</s>"


@pytest.mark.parametrize(
    "bad_stop_reason",
    [True, False, -1, 1.5, [163586], {"id": 1}, b"163586"],
)
def test_completion_rejects_malformed_stop_reason(bad_stop_reason):
    with pytest.raises(ValueError, match="stop_reason"):
        _completion(stop_reason=bad_stop_reason)


def test_completion_rejects_empty_string_stop_reason():
    with pytest.raises(ValueError, match="stop_reason"):
        _completion(stop_reason="")


def _rollout(**overrides):
    kwargs = dict(
        sample_id="s1",
        policy_version=0,
        status=RolloutStatus.COMPLETED,
        turns=(Turn(completion=_completion()),),
    )
    kwargs.update(overrides)
    return Rollout(**kwargs)


def test_rollout_rejects_negative_policy_version():
    with pytest.raises(ValueError, match="policy_version"):
        _rollout(policy_version=-1)


def test_rollout_rejects_bool_policy_version():
    with pytest.raises(ValueError, match="policy_version"):
        _rollout(policy_version=True)


def test_completion_rejects_invalid_provenance():
    with pytest.raises(ValueError, match="provenance"):
        _completion(provenance="synthetic")


def test_trainable_statuses():
    for status in (
        RolloutStatus.COMPLETED,
        RolloutStatus.ERROR_PARSE,
        RolloutStatus.ERROR_POLICY,
        RolloutStatus.ERROR_TIMEOUT,
        RolloutStatus.TRUNCATED_MAX_LENGTH,
        RolloutStatus.TRUNCATED_MAX_TURNS,
    ):
        assert status.is_trainable, status


def test_non_trainable_statuses():
    for status in (
        RolloutStatus.ERROR_INFRA,
        RolloutStatus.ERROR_UNKNOWN,
        RolloutStatus.FIRST_PROMPT_TOO_LONG,
        RolloutStatus.TRUNCATED_PROMPT_TOO_LONG,
    ):
        assert not status.is_trainable, status
