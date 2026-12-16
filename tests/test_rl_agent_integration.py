from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from titaninfra.rl.rubrics import llm_judge
from titaninfra.rl.types import Completion, Sample


@pytest.mark.parametrize("status, attempts", [(400, 1), (401, 1), (403, 1), (408, 1), (422, 1), (429, 3)])
def test_judge_client_error_never_returns_reward(monkeypatch, status, attempts):
    opener = Mock()
    opener.open.side_effect = [HTTPError("https://judge.invalid", status, "failure", {}, None) for _ in range(3)]
    monkeypatch.setattr(llm_judge, "build_opener", lambda *_: opener)
    reward = llm_judge.LLMJudgeReward(
        llm_judge.LLMJudgeConfig(base_url="https://judge.invalid", model="judge", max_retries=2)
    )
    sample = Sample(sample_id="problem", messages=({"role": "user", "content": "1+1?"},), metadata={})
    answer = Completion((1,), (-0.5,), "stop", 0, {"role": "assistant", "content": "2"}, "request")
    with pytest.raises(llm_judge.LLMJudgeError, match=f"judge HTTP {status}"):
        reward(sample, answer)
    assert opener.open.call_count == attempts


def test_wire_salt_and_spans():
    from titaninfra.rl.backends.vllm.client import VLLMGenerateClient

    config = SimpleNamespace(
        cache_salt="base",
        temperature=1,
        top_p=1,
        top_k=0,
        max_tokens=4,
        stop_token_ids=[],
        seed=None,
        structured_outputs=None,
        expected_weight_version="default",
        policy_version=0,
    )
    client = VLLMGenerateClient(config, transport=Mock())
    original = client._build_payload("r", [1], None)
    assert original["cache_salt"] == "base"
    assert client._build_payload("r", [1], None, cache_salt="child") == {**original, "cache_salt": "child"}
    wire = {"weight_versions": [dict(start=i, end=i + 1, version="default") for i in (1, 0)]}
    assert client._check_weight_version_spans(wire, 2) == ((0, 1, 0), (1, 2, 0))


def test_native_drop_preserves_pinned_prompt_and_receipt(monkeypatch):
    from titaninfra.data.sft import normalize
    from titaninfra.rl.agent.compaction import compact
    from titaninfra.rl.environments.renderer import KimiVLRenderer

    renderer = KimiVLRenderer(SimpleNamespace(
        encode=lambda text, **kw: [163586 if c == '\0' else ord(c) for c in text.replace('<|im_end|>', '\0')],
        decode=lambda ids: ''.join('<|im_end|>' if i == 163586 else chr(i) for i in ids),
    ))
    pinned = ({"role": "system", "content": "rules"}, {"role": "user", "content": "task"})
    old = ({"role": "assistant", "content": "old" * 20}, {"role": "user", "content": "obs"})
    latest = ({"role": "assistant", "content": "recent"}, {"role": "user", "content": "next"})
    messages = pinned + old + latest
    before = renderer.render_prompt(messages)
    expected = renderer.render_prompt(pinned + latest)
    spy = Mock(wraps=normalize.from_sft_sample)
    monkeypatch.setattr(normalize, "from_sft_sample", spy)
    window, event = compact(renderer, messages, (2, 4), before, len(expected))
    assert spy.call_args.kwargs["history"] == window
    assert spy.call_args.args[0]["messages"] == list(messages)
    assert window.policy.keep_last_n == 1
    a, b = event.replaced_span
    assert before[:a] + before[b:] == event.after_tokens == expected
    assert event.summary_tokens == ()
    hook = Mock(return_value="99")
    summary_result = compact(renderer, messages, (2, 4), before, len(before) - 1, summarize=hook)
    assert summary_result is not None
    summary_window, summary_event = summary_result
    assert summary_window.summary is not None and summary_window.summary.style == "system_prefix"
    assert renderer.detokenize(summary_event.summary_tokens) == '<|im_system|>system<|im_middle|>99<|im_end|>'
    hook.assert_called_once()
