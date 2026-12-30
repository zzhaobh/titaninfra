"""Sampled Kimi-VL tool choice through image rendering, private scoring and GRPO admission."""

import asyncio
import base64
from dataclasses import replace

import numpy as np
import pytest

from tests.rl.multimodal_harness_fixture import (
    LEFT,
    VERSION,
    classify,
    completion,
    environment_config,
    make_harness_case,
)
from tests.rl.test_vlm_rl import Tokenizer
from titaninfra.config import MessageRolloutConfig, RLConfig
from titaninfra.data.schema import ToolResultBlock
from titaninfra.rl.environments.message import run_message_rollout
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.gym.image_harness import ImageToolEnv, _GridTool, image_tool_dataset
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import BridgeAction, RolloutStatus
from titaninfra.rl.vision import image_payload, placeholder_ranges


class TracedEnv(ImageToolEnv):
    def __init__(self):
        super().__init__()
        self.close_calls = self.score_calls = 0

    async def score_session(self, session_id, policy_version):
        assert self.close_calls == 0
        self.score_calls += 1
        return await super().score_session(session_id, policy_version)

    async def close(self):
        self.close_calls += 1
        await super().close()


async def run_session(env, *, action=LEFT, answer="9", length_turn=None, sample=None, timeout=None):
    renderer = KimiVLRenderer(Tokenizer())
    env.bind_session("checked")

    async def generate(key, ids, *, images):
        index = int(key.rsplit("-", 1)[1])
        assert key == f"checked-turn-{index}"
        assert len(images) == index + 1
        return completion(renderer, key, (action, answer)[index], length=length_turn == index)

    def no_fallback(*_):
        pytest.fail("a session-owned score must never fall through to a rubric")

    return await run_message_rollout(
        sample or next(image_tool_dataset(1)),
        environment=env,
        renderer=renderer,
        generate_ids_fn=generate,
        reward_fn=no_fallback,
        request_id_prefix="checked",
        policy_version=VERSION,
        config=MessageRolloutConfig(max_turns=2, require_session_score=True, timeout_seconds=timeout),
    )


def test_kimi_image_tool_recipe():
    from examples.rl.kimi_vlm_grpo import build_config

    data = build_config().model_dump()
    data["environment"].update(environment_config().model_dump(exclude={"max_context_tokens"}))
    config = RLConfig(**data)
    assert config.model.cp == 1 and config.generator.image_inputs
    assert config.algorithm.name == "grpo" and not config.algorithm.expert_replay.enabled
    assert config.environment.compaction is None and config.environment.require_session_score
    assert config.environment.max_turns == 2


@pytest.mark.asyncio
async def test_selected_tool_drives_observation_private_score_and_real_grpo_admission(tmp_path, monkeypatch):
    calls = {}
    invoke = _GridTool.invoke

    async def record(tool, call):
        result, png = await invoke(tool, call)
        assert call.id not in calls
        calls[call.id] = (call, result, png)
        return result, png

    monkeypatch.setattr(_GridTool, "invoke", record)
    case = await make_harness_case(tmp_path)
    left, right = case.group.rollouts
    assert len(calls) == 2
    assert left.turns[0].prompt_token_ids == right.turns[0].prompt_token_ids
    assert left.turns[0].images == right.turns[0].images
    assert left.turns[1].images[-1] != right.turns[1].images[-1]
    assert left.turns[1].completion.token_ids == right.turns[1].completion.token_ids
    assert left.environment_score.session_id != right.environment_score.session_id
    assert left.environment_score.state_digest != right.environment_score.state_digest
    assert [left.reward.reward, right.reward.reward] == [1.0, 0.5]
    assert case.group.candidate_indices == (0, 1) and case.group.advantages == (1.0, -1.0)

    for index, (rollout, sample) in enumerate(zip(case.group.rollouts, case.samples, strict=True)):
        first, last = rollout.turns
        name = ("left", "right")[index]
        call, result, png = calls[first.completion.request_id]
        assert call.name == name and call.input == {} and result.tool_use_id == call.id
        assert rollout.status is RolloutStatus.COMPLETED and rollout.tool_events == ("success",)
        receipt = rollout.environment_score
        assert receipt.sample_id == case.group.sample_id and receipt.policy_version == VERSION
        assert receipt.turn_count == 2 and receipt.score == rollout.reward.reward
        assert [t.completion.request_id for t in rollout.turns] == [f"{receipt.session_id}-turn-{i}" for i in (0, 1)]
        prefix = first.prompt_token_ids + first.completion.token_ids
        assert last.bridge_action is BridgeAction.EXTEND and last.prompt_prefix_len == len(prefix)
        assert last.prompt_token_ids[: len(prefix)] == prefix
        assert last.query_start == first.query_start == 0
        delta = Tokenizer().decode(last.prompt_token_ids[len(prefix) :])
        assert result.text in delta and f"Tool {name}" in delta
        assert receipt.state_digest not in Tokenizer().decode(last.prompt_token_ids)
        assert last.images[:1] == first.images and len(last.images) == 2
        assert base64.b64decode(png) == (case.source_dir / f"{name}.png").read_bytes()
        payload = image_payload(last.prompt_token_ids, last.images)
        assert payload["token_ids"].count(163605) == len(payload["content_parts"]) == 2
        assert [image.data for image in sample.images] == [
            (case.source_dir / f"{src}.png").read_bytes() for src in ("prompt", name)
        ]
        assert [(p.offset, p.length) for p in sample.image_placeholders] == placeholder_ranges(
            last.prompt_token_ids, last.images
        )
        positions = [
            len(t.prompt_token_ids) + offset for t in rollout.turns for offset in range(len(t.completion.token_ids))
        ]
        assert sample.token_ids.tolist() == list(last.prompt_token_ids + last.completion.token_ids)
        assert sample.loss_mask.nonzero()[0].tolist() == positions
        assert sample.min_policy_version == sample.max_policy_version == VERSION
        assert not sample.logprobs[~sample.loss_mask].any() and not sample.advantage[~sample.loss_mask].any()
        assert np.all(sample.advantage[sample.loss_mask] == case.group.advantages[index])
        assert sample.logprobs[sample.loss_mask].tolist() == [
            p for t in rollout.turns for p in t.completion.behavior_logprobs
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["missing", "reordered", "digest", "prefix"])
async def test_image_or_prompt_drift_fails_before_packing(tmp_path, fault):
    case = await make_harness_case(tmp_path)
    rollout = case.group.rollouts[0]
    first, last = rollout.turns
    if fault == "missing":
        last = replace(last, images=last.images[:1])
    elif fault == "reordered":
        last = replace(last, images=last.images[::-1])
    elif fault == "digest":
        last = replace(last, images=(last.images[0], replace(last.images[1], digest="0" * 64)))
    else:
        last = replace(last, prompt_token_ids=(1 + last.prompt_token_ids[0], *last.prompt_token_ids[1:]))
    with pytest.raises(ValueError, match="image|prompt prefix"):
        rollout_to_training_sample(replace(rollout, turns=(first, last)), 1.0)


@pytest.mark.asyncio
async def test_repeated_image_retains_both_occurrences_and_one_close():
    source = next(image_tool_dataset(1))
    source.metadata["tools"]["left"] = {"grid": source.messages[0]["blocks"][0], "answer": 4}
    env = TracedEnv()
    result = await run_session(env, sample=source, action="◁think▷choose left◁/think▷" + LEFT, answer="8")
    assert env.close_calls == env.score_calls == 1
    assert result.status is RolloutStatus.COMPLETED and result.reward.reward == 1.0
    packed = rollout_to_training_sample(result, 1.0)
    assert len(packed.images) == len(packed.image_placeholders) == 2
    assert packed.images[0].hash_value == packed.images[1].hash_value
    assert packed.image_placeholders[0].offset < packed.image_placeholders[1].offset
    with pytest.raises(RuntimeError, match="reused"):
        await env.init(source)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "event"),
    [
        ("not JSON", "parse"),
        ('{"name":"left","name":"right","arguments":{}}', "parse"),
        ('{"name":"other","arguments":{}}', "schema"),
        ('{"name":"left","arguments":{"key":1}}', "schema"),
        ('{"name":"left","arguments":{},"extra":true}', "schema"),
    ],
)
async def test_invalid_action_is_a_genuine_zero_and_never_executes(monkeypatch, action, event):
    async def forbidden(*_):
        pytest.fail("invalid calls must not reach a tool")

    monkeypatch.setattr(_GridTool, "invoke", forbidden)
    env = TracedEnv()
    result = await run_session(env, action=action)
    assert result.status is RolloutStatus.ERROR_PARSE and result.tool_events == (event,)
    assert result.reward.reward == result.environment_score.score == 0
    assert len(result.turns) == 1 and env.close_calls == env.score_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["exception", "wrong_id", "missing_image", "wrong_image"])
async def test_tool_failure_is_unscored_and_keeps_the_attempt(monkeypatch, fault):
    async def broken(tool, call):
        if fault == "exception":
            raise RuntimeError("private diagnostic")
        if fault == "wrong_id":
            return ToolResultBlock("another-session", "other"), tool.png
        return ToolResultBlock(call.id, "grid"), "" if fault == "missing_image" else "other"

    monkeypatch.setattr(_GridTool, "invoke", broken)
    env = TracedEnv()
    result = await run_session(env)
    assert result.status is RolloutStatus.ERROR_INFRA and result.tool_events == ("failure",)
    assert result.environment_score is result.reward is None
    assert len(result.turns) == 1 and "private diagnostic" not in result.infra_error
    assert env.close_calls == 1 and env.score_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        None,
        {"session_id": "another"},
        {"sample_id": "wrong"},
        {"policy_version": VERSION + 1},
        {"turn_count": 1},
        {"score": float("nan")},
        {"state_digest": ""},
    ],
)
async def test_private_receipt_is_required_and_bound(fault):
    class BadReceipt(TracedEnv):
        async def score_session(self, session_id, policy_version):
            valid = await super().score_session(session_id, policy_version)
            return None if fault is None else replace(valid, **fault)

    env = BadReceipt()
    result = await run_session(env)
    assert result.status is RolloutStatus.ERROR_INFRA
    assert result.reward is result.environment_score is None and env.close_calls == env.score_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("length_turn", [0, 1])
async def test_length_finish_keeps_raw_turns_and_excludes_entire_trajectory(tmp_path, length_turn):
    env = TracedEnv()
    result = await run_session(env, length_turn=length_turn)
    assert result.status is RolloutStatus.TRUNCATED_MAX_LENGTH and result.has_length_finish
    assert len(result.turns) == length_turn + 1 and result.reward is result.environment_score is None
    assert env.close_calls == 1 and env.score_calls == 0
    case = await make_harness_case(tmp_path)
    left, right = case.group.rollouts
    mixed = replace(case.group, rollouts=(left, result, right), advantages=None)
    selection = classify(mixed)
    assert selection.accepted == 2 and selection.excluded_by_reason["length"] == 1
    (admitted,) = selection.admitted
    assert admitted.candidate_indices == (0, 2) and admitted.advantages == (1.0, None, -1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_session_close_on_timeout_or_cancellation(monkeypatch, cancel):
    entered = asyncio.Event()

    async def wait_for_tool(tool, call):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(_GridTool, "invoke", wait_for_tool)
    env = TracedEnv()
    if cancel:
        task = asyncio.create_task(run_session(env))
        try:
            await asyncio.wait_for(entered.wait(), 5)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    else:
        result = await run_session(env, timeout=0.1)
        assert result.status is RolloutStatus.ERROR_INFRA and result.reward is None
        assert "TimeoutError" in result.infra_error
    assert entered.is_set() and env.close_calls == 1 and env.score_calls == 0
