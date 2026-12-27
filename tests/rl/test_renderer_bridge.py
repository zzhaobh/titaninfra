"""Token-prefix contracts for multi-turn Kimi RL prompt bridging."""

from __future__ import annotations

import re

import pytest

from titaninfra.data.schema import HistoryAction, HistoryPolicy
from titaninfra.rl.environments.renderer import BridgeResult, KimiVLRenderer
from titaninfra.rl.types import BridgeAction, Completion, Turn

_IM_END = 163586
_SPECIAL_IDS = {
    "<|im_system|>": 163580,
    "<|im_user|>": 163581,
    "<|im_assistant|>": 163582,
    "<|im_middle|>": 163583,
    "<|im_end|>": _IM_END,
}
_SPECIAL_PATTERN = re.compile("(" + "|".join(re.escape(token) for token in _SPECIAL_IDS) + ")")


class _KimiTokenizer:
    eos_token_id = 163585

    def convert_tokens_to_ids(self, token):
        return _SPECIAL_IDS.get(token)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        ids = []
        for part in _SPECIAL_PATTERN.split(text):
            if not part:
                continue
            if part in _SPECIAL_IDS:
                ids.append(_SPECIAL_IDS[part])
            else:
                ids.extend(ord(character) for character in part)
        return ids

    def decode(self, token_ids):
        reverse = {value: key for key, value in _SPECIAL_IDS.items()}
        return "".join(reverse.get(token_id, chr(token_id)) for token_id in token_ids)


def _renderer() -> KimiVLRenderer:
    return KimiVLRenderer(_KimiTokenizer())


def _completion_ids(renderer: KimiVLRenderer, content: str, *, stop: bool = True):
    ids = renderer._tokenizer.encode(content)
    return tuple([*ids, _IM_END] if stop else ids)


def _messages(content: str = "2+2"):
    return (
        {"role": "user", "content": "Calculate 2+2."},
        {"role": "assistant", "content": content},
        {"role": "user", "content": "Observation: 4"},
    )


def test_bridge_extends_only_the_original_prompt_and_completion_prefix():
    renderer = _renderer()
    previous_prompt = renderer.render_prompt(_messages()[:1])
    completion = _completion_ids(renderer, "2+2")
    messages = _messages()

    result = renderer.bridge(previous_prompt, completion, messages)

    prefix = (*previous_prompt, *completion)
    assert isinstance(result, BridgeResult)
    assert result.action is BridgeAction.EXTEND
    assert result.prefix_len == len(prefix)
    assert result.prompt is not None
    assert result.prompt.token_ids[: len(prefix)] == prefix
    assert result.prompt.token_ids == renderer.render(messages).token_ids
    assert result.prompt.token_ids[len(prefix) :]


def test_bridge_rejects_the_first_divergence_without_repairing_tokens():
    renderer = _renderer()
    previous_prompt = renderer.render_prompt(_messages()[:1])
    completion = _completion_ids(renderer, "wrong")

    result = renderer.bridge(previous_prompt, completion, _messages())

    assert result.action is BridgeAction.REJECT
    assert result.prompt is None
    assert result.prefix_len == len(previous_prompt)
    assert result.reason and "prefix" in result.reason


def test_bridge_full_render_is_explicit_and_starts_a_new_prefix():
    renderer = _renderer()
    previous_prompt = renderer.render_prompt(_messages()[:1])
    completion = _completion_ids(renderer, "wrong")

    result = renderer.bridge(
        previous_prompt,
        completion,
        _messages(),
        allow_full_render=True,
    )

    assert result.action is BridgeAction.FULL_RENDER
    assert result.prefix_len == 0
    assert result.prompt is not None
    assert result.prompt.token_ids == renderer.render(_messages()).token_ids


def test_history_policy_render_can_issue_a_verified_rewrite_receipt():
    renderer = _renderer()
    initial = ({"role": "user", "content": "first question"},)
    previous_prompt = renderer.render_prompt(initial)
    completion = _completion_ids(renderer, "first answer")
    messages = (
        *initial,
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer"},
        {"role": "user", "content": "third question"},
    )
    policy = HistoryPolicy(per_type={"text": HistoryAction(action="drop")})

    result = renderer.bridge(
        previous_prompt,
        completion,
        messages,
        allow_full_render=True,
        history_policy=policy,
    )

    assert result.action is BridgeAction.FULL_RENDER
    assert result.prompt is not None
    assert result.prompt.token_ids == renderer.render(messages, history_policy=policy).token_ids
    visible = renderer.detokenize(result.prompt.token_ids)
    assert "first question" not in visible and "second answer" not in visible
    assert "third question" in visible
    assert result.history_rewrite is not None
    assert result.history_rewrite.reason == "history_policy"
    assert result.history_rewrite.before_tokens == (*previous_prompt, *completion)
    assert result.history_rewrite.after_tokens == result.prompt.token_ids
    assert result.history_rewrite.policy == policy


def test_bridge_never_fabricates_a_missing_stop_to_force_extend():
    renderer = _renderer()
    previous_prompt = renderer.render_prompt(_messages()[:1])
    completion = _completion_ids(renderer, "2+2", stop=False)

    result = renderer.bridge(previous_prompt, completion, _messages())

    assert result.action is BridgeAction.REJECT
    assert result.prompt is None
    assert result.reason and "stop" in result.reason


def test_bridge_rejects_unterminated_history_even_when_full_render_is_allowed():
    renderer = _renderer()
    previous_prompt = renderer.render_prompt(_messages()[:1])
    completion = _completion_ids(renderer, "2+2", stop=False)

    result = renderer.bridge(
        previous_prompt,
        completion,
        _messages(),
        allow_full_render=True,
    )

    assert result.action is BridgeAction.REJECT
    assert result.prompt is None


def test_bridge_result_rejects_an_invalid_action_with_a_clear_error():
    with pytest.raises(ValueError, match="action must be one of"):
        BridgeResult(action="unknown", prompt=None, prefix_len=0)


def test_bridge_contract_errors_are_not_converted_to_reject():
    renderer = _renderer()
    prompt = renderer.render_prompt(_messages()[:1])
    completion = _completion_ids(renderer, "2+2")

    with pytest.raises(ValueError, match="previous_prompt_ids"):
        renderer.bridge((), completion, _messages())
    with pytest.raises(ValueError, match="previous_completion_ids"):
        renderer.bridge(prompt, (), _messages())
    with pytest.raises(ValueError, match="last message role"):
        renderer.bridge(prompt, completion, _messages()[:2])


def _completion() -> Completion:
    return Completion(
        token_ids=(1,),
        behavior_logprobs=(-0.1,),
        finish_reason="stop",
        policy_version=0,
        message={"role": "assistant", "content": "done"},
        request_id="request-1",
    )


def test_turn_records_a_bounded_bridge_prefix_without_breaking_legacy_defaults():
    legacy = Turn(completion=_completion(), prompt_token_ids=(1, 2, 3))
    bridged = Turn(
        completion=_completion(),
        prompt_token_ids=(1, 2, 3),
        prompt_prefix_len=2,
        bridge_action="extend",
    )

    assert legacy.prompt_prefix_len is None
    assert legacy.bridge_action is None
    assert bridged.bridge_action is BridgeAction.EXTEND
    with pytest.raises(ValueError, match="prompt_prefix_len"):
        Turn(
            completion=_completion(),
            prompt_token_ids=(1, 2, 3),
            prompt_prefix_len=4,
            bridge_action="extend",
        )
    with pytest.raises(ValueError, match="bridge_action"):
        Turn(
            completion=_completion(),
            prompt_token_ids=(1, 2, 3),
            prompt_prefix_len=2,
            bridge_action="unknown",
        )
    with pytest.raises(ValueError, match="bridge_action"):
        Turn(
            completion=_completion(),
            prompt_token_ids=(1, 2, 3),
            prompt_prefix_len=2,
            bridge_action=1,
        )
