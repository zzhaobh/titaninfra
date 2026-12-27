"""A detector stop is a policy outcome only with explicit, matching evidence."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from titaninfra.config import GRPOConfig, MessageEnvironmentConfig, RolloutConfig, VLLMConfig
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.backends.vllm.errors import VLLMResponseError
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.environments.message import EnvInit, EnvStep
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.scheduling.controller import SyncController
from titaninfra.rl.services.rollout import RolloutService
from titaninfra.rl.types import Completion, RolloutStatus, RubricOutput, Sample

_PARAMS = dict(min_pattern_size=1, max_pattern_size=4, min_count=3)
_POLICY = dict(**_PARAMS, reward=-1.0)
_REPEAT = ("repetition", "repetition_detected")
_SAMPLE = Sample("sample", ({"role": "user", "content": "question"},))


def _rollout(**kwargs):
    return RolloutConfig(
        max_prompt_tokens=32, max_response_tokens=32, logprobs_mode="processed_logprobs", seed=1, **kwargs
    )


def _backend():
    return VLLMConfig(base_url="http://localhost:8000")


def _client():
    return VLLMGenerateClient(_rollout(repetition_detection=_POLICY).apply_to_generator(_backend()))


def _body(finish, stop, logprob=-0.25):
    return {
        "request_id": "r",
        "choices": [
            {
                "token_ids": [7] * 3,
                "logprobs": {"content": [{"token_id": 7, "logprob": logprob}] * 3},
                "finish_reason": finish,
                "stop_reason": stop,
            }
        ],
    }


def test_default_has_no_detector_or_reward_and_rejects_unsolicited_repeat():
    rollout = _rollout()
    backend = rollout.apply_to_generator(_backend())
    client = VLLMGenerateClient(backend)
    for data in (
        rollout.model_dump(),
        rollout.sampling_params(),
        backend.model_dump(),
        client._build_payload("r", [1], None)["sampling_params"],
    ):
        assert "repetition_detection" not in data
    with pytest.raises(VLLMResponseError, match="repetition"):
        client._parse_choice("r", _body(*_REPEAT), 1)


@pytest.mark.parametrize(
    "override",
    [
        {"min_pattern_size": -1},
        {"min_pattern_size": 5},
        {"max_pattern_size": 0},
        {"min_count": 1},
        {"min_count": 2.0},
        {"min_pattern_size": True},
        {"reward": False},
        {"reward": 0},
        {"reward": 1},
        {"reward": -float("inf")},
        {"reward": float("nan")},
        {"unknown": 1},
    ],
)
def test_detector_requires_explicit_valid_settings(override):
    with pytest.raises(ValidationError, match="repetition_detection"):
        _rollout(repetition_detection={**_POLICY, **override})


def test_detector_requires_a_reward_and_rejects_conflicting_backend():
    with pytest.raises(ValidationError, match="reward"):
        _rollout(repetition_detection=_PARAMS)
    with pytest.raises(ValueError, match="repetition_detection"):
        _rollout().apply_to_generator(VLLMConfig(base_url="http://localhost:8000", repetition_detection=_POLICY))


def test_only_sampling_settings_cross_the_wire():
    client = _client()
    sampling = client._build_payload("r", [1], None)["sampling_params"]
    assert sampling["repetition_detection"] == _PARAMS
    parsed = client._parse_choice("r", _body(*_REPEAT), 1)
    assert (parsed["finish_reason"], parsed["stop_reason"]) == _REPEAT
    assert parsed["token_ids"] == [7] * 3
    assert parsed["behavior_logprobs"] == [-0.25] * 3


@pytest.mark.parametrize(
    ("finish", "stop"),
    [
        ("stop", "repetition_detected"),
        ("length", "repetition_detected"),
        ("repetition", None),
        ("repetition", "repeated"),
        ("repetition", 7),
        ("abort", None),
        ("error", None),
        ("timeout", None),
        ("unknown", None),
    ],
)
def test_protocol_rejects_inconsistent_or_server_error_finish(finish, stop):
    with pytest.raises(VLLMResponseError, match="finish_reason|repetition"):
        _client()._parse_choice("r", _body(finish, stop), 1)


def test_invalid_behavior_evidence_precedes_penalty():
    with pytest.raises(VLLMResponseError, match="finite"):
        _client()._parse_choice("r", _body(*_REPEAT, logprob=float("nan")), 1)


def test_malformed_token_evidence_cannot_be_scored_as_repetition():
    body = _body(*_REPEAT)
    body["choices"][0]["logprobs"]["content"][0]["token_id"] = 7.0
    with pytest.raises(VLLMResponseError, match="token_id"):
        _client()._parse_choice("r", body, 1)


def test_renderer_keeps_repeat_tokens_without_fabricating_a_stop_or_length():
    renderer = KimiVLRenderer(SimpleNamespace(decode=lambda ids: str(ids)))
    parsed = renderer.parse_completion((7, 7, 7), "repetition")
    assert parsed.finish_reason == "repetition"
    assert parsed.content == "[7, 7, 7]"
    assert parsed.stop_token_id is None
    assert parsed.token_spans[0].end == 3
    assert "length" not in str(parsed.diagnostics)


class _Generator:
    def __init__(self, *finishes):
        self.finishes = iter(finishes)

    async def generate(self, request_id, token_ids):
        finish, stop = next(self.finishes)
        return Completion(
            token_ids=(7,) * 3,
            behavior_logprobs=(-0.25,) * 3,
            finish_reason=finish,
            stop_reason=stop,
            policy_version=0,
            message={"role": "assistant", "content": "aaa"},
            request_id=request_id,
        )


_RENDERER = SimpleNamespace(render=lambda messages: SimpleNamespace(token_ids=(1,)))


def test_rank_only_normal_siblings_and_keep_fixed_penalty_in_original_slot():
    def rank(sample, candidates):
        assert [r.turns[0].completion.finish_reason for r in candidates] == ["stop", "stop"]
        return [RubricOutput(1), RubricOutput(0)]

    service = RolloutService(
        _RENDERER,
        _Generator(("stop", None), ("stop", None), _REPEAT, ("length", None)),
        repetition_detection=_rollout(repetition_detection=_POLICY).repetition_detection,
        group_reward_fn=rank,
    )
    group = asyncio.run(service.run_group(_SAMPLE, "g", 4, 0))
    slots = group.rollouts
    assert [r.reward.reward if r.reward else None for r in slots] == [1, 0, -1, None]
    assert slots[2].status.is_trainable and not slots[2].has_length_finish
    assert slots[2].turns[0].completion.stop_reason == "repetition_detected"
    assert slots[2].turns[0].completion.token_ids == (7, 7, 7)
    assert slots[3].has_length_finish
    algorithm = GRPOConfig(
        group_size=4,
        num_prompts_per_step=1,
        clip_epsilon=0.2,
        kl_coef=0,
        normalize_advantage=True,
        advantage_epsilon=1e-8,
    )
    selection = SyncController(service, None, None, algorithm)._classify([group])
    # Preserve the detector reward for reporting. Only the ranked siblings
    # contribute to the group baseline, advantages and packed loss.
    assert (selection.accepted, selection.excluded) == (2, 2)
    (admitted,) = selection.admitted
    assert admitted.candidate_indices == (0, 1)
    assert admitted.rollouts[2].reward == slots[2].reward
    assert admitted.advantages[:2] == pytest.approx([1.0, -1.0])
    assert admitted.advantages[2:] == (None, None)


class _Environment:
    async def init(self, sample):
        return EnvInit(messages=sample.messages)

    async def score_session(self, *args):
        pytest.fail("detector stop has no task outcome")

    async def close(self):
        pass


@pytest.mark.parametrize("message", [False, True])
@pytest.mark.parametrize(
    ("pair", "enabled", "expected"),
    [
        (_REPEAT, True, -2.5),
        (_REPEAT, False, None),
        (("repetition", None), True, None),
        (("stop", "repetition_detected"), True, None),
        (("error", None), True, None),
        (("timeout", None), True, None),
        (("unexpected", None), True, None),
    ],
)
def test_only_confirmed_repetition_bypasses_rubrics_for_fixed_reward(message, pair, enabled, expected):
    kwargs = {}
    if message:
        kwargs.update(
            environment_factory=_Environment,
            config=MessageEnvironmentConfig(
                factory="tests.rl.test_repetition_detection:_Environment", max_context_tokens=64
            ),
        )
    if enabled:
        kwargs["repetition_detection"] = _rollout(repetition_detection={**_POLICY, "reward": -2.5}).repetition_detection
    service = RolloutService(
        _RENDERER,
        _Generator(pair),
        reward_fn=lambda *_: pytest.fail("unexpected task score"),
        group_reward_fn=lambda *_: pytest.fail("unexpected group score"),
        **kwargs,
    )
    (slot,) = asyncio.run(service.run_group(_SAMPLE, "g", 1, 0)).rollouts
    assert slot.turns[0].completion.finish_reason == pair[0]
    if expected is None:
        assert slot.status is RolloutStatus.ERROR_INFRA and slot.reward is None
    else:
        assert slot.status.is_trainable and slot.reward.reward == expected


def test_environment_cannot_forge_a_detector_stop():
    with pytest.raises(ValueError, match="repetition"):
        EnvStep(done=True, status="repetition")


def test_ledger_replay_requires_same_repetition_policy(tmp_path):
    config = MessageEnvironmentConfig(
        factory="tests.rl.test_repetition_detection:_Environment",
        max_context_tokens=64,
        turn_ledger=str(tmp_path / "turns.db"),
    )

    def run(policy):
        service = RolloutService(
            _RENDERER,
            _Generator(_REPEAT),
            config=config,
            environment_factory=_Environment,
            repetition_detection=_rollout(repetition_detection=policy).repetition_detection,
        )
        return asyncio.run(service.run_group(_SAMPLE, "g", 1, 0)).rollouts[0]

    assert run(_POLICY).reward == run(_POLICY).reward
    for changed in (None, {**_POLICY, "reward": -3.0}, {**_POLICY, "min_count": 4}):
        with pytest.raises(ValueError, match="repetition"):
            run(changed)


@pytest.mark.parametrize("outcome", ["repetition", "timeout", "error", "malformed"])
def test_wire_to_rollout_with_server_or_transport_failure(outcome):
    async def request(method, path, *, json_body):
        assert json_body["sampling_params"]["repetition_detection"] == _PARAMS
        if outcome == "timeout":
            raise TimeoutError("request expired")
        body = _body(*_REPEAT)
        body["request_id"] = json_body["request_id"]
        if outcome == "error":
            body["choices"][0]["finish_reason"] = "error"
        if outcome == "malformed":
            body["choices"][0]["logprobs"]["content"] = []
        return HttpResponse(200, {}, json.dumps(body).encode())

    rollout = _rollout(repetition_detection=_POLICY)
    parser = KimiVLRenderer(SimpleNamespace(decode=str)).parse_completion
    client = VLLMGenerateClient(
        rollout.apply_to_generator(_backend()), transport=SimpleNamespace(request=request), parse_completion=parser
    )
    service = RolloutService(
        _RENDERER,
        client,
        repetition_detection=rollout.repetition_detection,
        reward_fn=lambda *_: pytest.fail("unexpected task reward"),
    )
    (slot,) = asyncio.run(service.run_group(_SAMPLE, "g", 1, 0)).rollouts
    if outcome == "repetition":
        assert slot.reward.reward == -1.0
        assert slot.turns[0].completion.message["content"] == "[7, 7, 7]"
    else:
        assert slot.status is RolloutStatus.ERROR_INFRA
        assert slot.reward is None
