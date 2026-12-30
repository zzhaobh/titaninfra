"""Single-turn snapshot contracts and token-level vLLM response replay."""

import asyncio
import json
import re
from pathlib import Path

import pytest

from tests.rl.vllm_response_support import _config, _FakeTransport, _tokens_response
from titaninfra.config import RendererConfig
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.backends.vllm.http import HttpResponse
from titaninfra.rl.environments.function import run_function_rollout
from titaninfra.rl.environments.renderer import build_configured_renderer
from titaninfra.rl.environments.text_renderer import SingleTurnTextRenderer, build_text_renderer
from titaninfra.rl.runtime.monarch import _build_renderer, _with_renderer_stop_policy
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import RolloutStatus, Sample

_TEMPLATES = Path(__file__).resolve().parents[1] / "fixtures" / "tokenizers"
_MESSAGES = ({"role": "system", "content": "Math"}, {"role": "user", "content": "6 × 7?"})
_CASES = [
    ("deepseek_v3", False, "deepseek_v3"),
    ("deepseek_v4", True, "deepseek_v4"),
    ("qwen3_5", True, "qwen3_5_moe"),
    ("qwen3_5", False, "qwen3_5"),
]


class _Tokenizer:
    """Atomic marker IDs plus a sampled spelling that differs after re-encoding."""

    def __init__(self, family, thinking):
        self.chat_template = None
        if family != "deepseek_v4":
            self.chat_template = (_TEMPLATES / family / "chat_template.jinja").read_text()
        if family == "qwen3_5":
            if not thinking:
                # The official 2B template swaps the two generation branches.
                lines = self.chat_template.splitlines()
                lines[-6] = lines[-6].replace("enable_thinking is false", "enable_thinking is true")
                lines[-5], lines[-3] = lines[-3], lines[-5]
                self.chat_template = "\n".join(lines)
            self.eos_token_id = 248046
            self.markers = {
                "<|endoftext|>": 248044,
                "<|im_start|>": 248045,
                "<|im_end|>": 248046,
                "<think>": 248068,
                "</think>": 248069,
                "<tool_call>": 248058,
                "</tool_call>": 248059,
            }
        else:
            self.eos_token_id = 1
            self.markers = {
                "<｜begin▁of▁sentence｜>": 0,
                "<｜end▁of▁sentence｜>": 1,
                "<｜User｜>": 128803,
                "<｜Assistant｜>": 128804,
                "<｜tool▁calls▁begin｜>": 128806,
                "<｜tool▁calls▁end｜>": 128807,
                "<｜tool▁call▁begin｜>": 128808,
                "<｜tool▁call▁end｜>": 128809,
                "<｜tool▁sep｜>": 128814,
                "<think>": 128821,
                "</think>": 128822,
                "｜DSML｜": 128825,
            }
        self.decoder = {v: k for k, v in self.markers.items()} | {900: "42"}
        self.all_special_ids = tuple(self.markers.values())
        self.split = re.compile("(" + "|".join(map(re.escape, self.markers)) + ")")

    def convert_tokens_to_ids(self, marker):
        return self.markers.get(marker)

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        ids = []
        for part in self.split.split(text):
            ids.extend([self.markers[part]] if part in self.markers else [1000 + ord(c) for c in part])
        return ids

    def decode(self, ids):
        return "".join(self.decoder[i] if i in self.decoder else chr(i - 1000) for i in ids)


def _snapshot(tmp_path, monkeypatch, family, thinking, model_type):
    tokenizer = _Tokenizer(family, thinking)
    expected = [248046, 248044] if family == "qwen3_5" else [1]
    cfg = {"model_type": model_type}
    if family == "qwen3_5":
        cfg["text_config"] = {"model_type": model_type + "_text", "eos_token_id": 248044}
    else:
        cfg["eos_token_id"] = 1
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": 1 if expected == [1] else expected}))

    def load_tokenizer(path, *, local_files_only, trust_remote_code):
        assert Path(path) == tmp_path and local_files_only and not trust_remote_code
        return tokenizer

    monkeypatch.setattr("titaninfra.data.sft_utils.load_tokenizer", load_tokenizer)
    return tokenizer, tuple(expected)


@pytest.mark.parametrize(("family", "thinking", "model_type"), _CASES)
def test_both_roles_share_the_official_text_trailer_and_stops(tmp_path, monkeypatch, family, thinking, model_type):
    tokenizer, stops = _snapshot(tmp_path, monkeypatch, family, thinking, model_type)
    config = RendererConfig(family=family)
    if family == "qwen3_5":
        expected = "<|im_start|>system\nMath<|im_end|>\n<|im_start|>user\n6 × 7?<|im_end|>\n<|im_start|>assistant\n"
        expected += "<think>\n" if thinking else "<think>\n\n</think>\n\n"
    else:
        expected = "<｜begin▁of▁sentence｜>Math<｜User｜>6 × 7?<｜Assistant｜>" + ("<think>" if thinking else "")
    for settings in (config, None):
        renderer = _build_renderer(str(tmp_path), model_family=family, renderer_family=family, renderer_config=settings)
        prompt = renderer.render(_MESSAGES)
        assert prompt.token_ids == tuple(tokenizer.encode(expected))
        assert prompt.token_ids == build_configured_renderer(tokenizer, config).render_prompt(_MESSAGES)
        assert prompt.receipt.options["generation_start"] == prompt.token_spans[-1].end == len(prompt.token_ids)
        assert all(span.loss_scale == 0 for span in prompt.token_spans)
        assert prompt.stop_token_ids == stops == _with_renderer_stop_policy(_config(), renderer).stop_token_ids
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": 163586}))
    with pytest.raises(ValueError, match="stop tokens"):
        build_text_renderer(tmp_path, family)


@pytest.mark.parametrize(("family", "thinking", "model_type"), _CASES)
def test_vllm_wire_response_preserves_exact_actions_through_training(
    tmp_path, monkeypatch, family, thinking, model_type
):
    tokenizer, stops = _snapshot(tmp_path, monkeypatch, family, thinking, model_type)
    renderer = build_text_renderer(tmp_path, family)
    prompt = renderer.render_prompt(_MESSAGES)
    assert tokenizer.encode("42") != [900]
    for stop in stops:
        thought = tokenizer.encode("reason</think>") if thinking else []
        actions = (*thought, 900, stop)
        scores = tuple(-0.125 * (i + 1) for i in range(len(actions)))
        body = _tokens_response(token_ids=actions, logprobs=scores, stop_reason=stop)
        transport = _FakeTransport(HttpResponse(status=200, headers={}, body=json.dumps(body).encode()))
        config = _with_renderer_stop_policy(_config(), renderer)
        client = VLLMGenerateClient(config, transport=transport, parse_completion=renderer.parse_completion)

        async def generate(messages, client=client):
            assert messages == _MESSAGES
            return await client.generate("req-1", prompt)

        rollout = asyncio.run(
            run_function_rollout(
                Sample(sample_id="six", messages=_MESSAGES),
                generate,
                prompt_token_ids=prompt,
                policy_version=config.policy_version,
                reward_fn=lambda _, c: float(c.message["content"] == "42"),
            )
        )
        assert rollout.status is RolloutStatus.COMPLETED and rollout.reward.reward == 1.0
        sent = transport.requests[0]["json_body"]
        assert sent["token_ids"] == list(prompt)
        assert sent["sampling_params"]["stop_token_ids"] == list(stops)
        completion = rollout.turns[0].completion
        assert completion.token_ids == actions and completion.behavior_logprobs == scores
        assert completion.stop_reason == stop
        packed = rollout_to_training_sample(rollout, 1.0, collect_block_ids=False)
        assert packed.token_ids.tolist() == [*prompt, *actions]
        assert packed.loss_mask.tolist() == [False] * len(prompt) + [True] * len(actions)
        assert packed.logprobs[-len(actions) :].tolist() == list(scores)
        partial = renderer.parse_completion(actions[:-1], "length")
        assert partial.stop_token_id is None and partial.finish_reason == "length"
        with pytest.raises(ValueError, match="Missing terminal"):
            renderer.parse_completion(actions[:-1], "stop")


@pytest.mark.parametrize(("family", "thinking", "model_type"), _CASES)
def test_text_only_rejects_unknown_context_and_wrong_snapshot(tmp_path, monkeypatch, family, thinking, model_type):
    tokenizer, _ = _snapshot(tmp_path, monkeypatch, family, thinking, model_type)
    renderer = build_text_renderer(tmp_path, family)
    for bad in (
        [{"role": "user", "content": [{"type": "image"}]}],
        [{"role": "user", "content": "Hi", "tools": []}],
        [*_MESSAGES, {"role": "assistant", "content": "42"}, _MESSAGES[-1]],
    ):
        with pytest.raises(ValueError):
            renderer.render_prompt(bad)
    with pytest.raises(ValueError, match="history"):
        renderer.render_prompt(_MESSAGES, history_policy=object())
    tokenizer.eos_token_id = 163586
    with pytest.raises(ValueError, match="stop tokens"):
        SingleTurnTextRenderer(tokenizer, family)
    if family != "deepseek_v4":
        tokenizer.eos_token_id = renderer.stop_token_ids[0]
        tokenizer.chat_template += "changed"
        with pytest.raises(ValueError, match="template"):
            SingleTurnTextRenderer(tokenizer, family)
