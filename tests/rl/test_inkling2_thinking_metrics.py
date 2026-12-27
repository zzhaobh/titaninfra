from types import SimpleNamespace

import pytest

from titaninfra.rl.diagnostics.blocks import classify, rollout_counts
from titaninfra.rl.diagnostics.rollouts import rollout_json_records, summarize_rollout_groups
from titaninfra.rl.types import Completion, Rollout, RolloutGroup, RolloutStatus, RubricOutput, Turn

_MODEL, _TEXT, _EOS, _ACTION, _THINK, _END = 200001, 200004, 200006, 200007, 200008, 200010


class _Tokenizer:
    def __init__(self, *, action, bad_token=None):
        self.init_kwargs = {"message_recipe": "action/v1"} if action else {}
        self.bad_token = bad_token
        action_token = "<|content_action|>" if action else "<|unused_200007|>"
        self.added = {
            "<|message_model|>": _MODEL,
            "<|message_user|>": 200000,
            "<|message_system|>": 200002,
            "<|message_tool|>": 200003,
            "<|content_text|>": _TEXT,
            "<|content_model_end_sampling|>": _EOS,
            action_token: _ACTION,
            "<|content_thinking|>": _THINK,
            "<|end_message|>": _END,
        }
        self.added_tokens_decoder = dict.fromkeys(self.added.values(), SimpleNamespace(special=True))
        self.vocab_reads = 0

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        token = self.added[text]
        return [token, 0] if token == self.bad_token else [token]

    def get_added_vocab(self):
        self.vocab_reads += 1
        return self.added.copy()


class _Renderer:
    family = "inkling2_loop"
    stop_token_ids = (_EOS,)

    def __init__(self, *, action=False, bad_token=None):
        self._tokenizer = _Tokenizer(action=action, bad_token=bad_token)

    def parse_completion(self, *_):
        raise ValueError("Raw thinking evidence must survive an unavailable span parser")


def _rollout(ids, *, finish="stop", provenance=None, reward=None):
    completion = Completion(
        ids, (0.0,) * len(ids), finish, 0, {"role": "assistant", "content": ""}, "request", provenance=provenance
    )
    status = RolloutStatus.COMPLETED if finish == "stop" else RolloutStatus.TRUNCATED_MAX_LENGTH
    return Rollout("sample", 0, status, (Turn(completion, (_MODEL, _THINK, 91, _END)),), reward)


def _groups(*rollouts):
    return [RolloutGroup("group", "sample", rollouts)]


def test_thinking_summary_excludes_truncation_but_retains_raw_evidence():
    renderer = _Renderer(action=True)
    text = _rollout(
        (_MODEL, _THINK, 91, _END, _MODEL, _TEXT, 92, _END, _EOS),
        reward=RubricOutput(0.0, {"expected": "answer", "extracted": None, "task_success": False}),
    )
    action = _rollout((_MODEL, _THINK, 91, _END, _MODEL, _ACTION, 92, _END, _EOS))
    truncated = _rollout((_MODEL, _THINK, *([91] * 62)), finish="length")
    before = _groups(text, action, truncated)
    after = _groups(*(classify(rollout, renderer) for rollout in before[0].rollouts))
    assert rollout_json_records(before) == rollout_json_records(after)
    assert "block_metrics" not in summarize_rollout_groups(before)
    summary = summarize_rollout_groups(after)
    m = summary["block_metrics"]
    assert m["thinking/observed_turns"] == m["thinking/opened_frames"] == 2
    assert m["thinking/unclosed_frames"] == 0
    assert m["thinking/closure_rate"] == pytest.approx(1.0)
    assert m["thinking/followed_by_text_frames"] == m["thinking/followed_by_action_frames"] == 1
    assert m["thinking/final_visible_turns"] == m["thinking/eos_turns"] == 2
    assert m["agent/task_success_rate"] == 0
    assert summary["signals"]["answer_extracted"] == 0
    assert summary["signals"]["answer_extraction_observed"] == 1
    assert after[0].candidate_indices == before[0].candidate_indices == (0, 1)
    assert renderer._tokenizer.vocab_reads == 2  # Native and ActionRecipe validation, once per renderer.


def test_native_framing_distinguishes_unused_action_marker_empty_text_and_eos():
    renderer = _Renderer()
    invalid = _rollout((_MODEL, _THINK, 91, _MODEL, _TEXT, 92, _END, _EOS))
    unused = _rollout((_MODEL, _THINK, 91, _END, _MODEL, _ACTION, 92, _END, _EOS))
    empty = _rollout((_MODEL, _TEXT, _END, _EOS))
    eos_in_thinking = _rollout((_MODEL, _THINK, 91, _EOS))
    m = rollout_counts(_groups(*(classify(row, renderer) for row in (invalid, unused, empty, eos_in_thinking))))
    assert m["block_metrics"]["thinking/unclosed_frames"] == 2
    assert m["block_metrics"]["thinking/eos_turns"] == 4
    assert m["block_metrics"]["thinking/final_visible_turns"] == 0
    assert m["block_metrics"]["thinking/followed_by_action_frames"] == 0
    assert "thinking/followed_by_action_rate" not in m["block_metrics"]


def test_absent_protocol_and_denominators_do_not_create_false_rates():
    row = _rollout((_MODEL, _TEXT, 92, _END, _EOS))
    no_thinking = rollout_counts(_groups(classify(row, _Renderer())))["block_metrics"]
    assert no_thinking["thinking/opening_rate"] == 0
    assert "thinking/closure_rate" not in no_thinking
    other = _Renderer()
    other.family = "qwen3"
    rendered = _rollout((_MODEL, _THINK, 91, _END, _EOS), provenance="rendered")
    for result in (classify(row, _Renderer(bad_token=_THINK)), classify(row, other), classify(rendered, _Renderer())):
        assert not any(key.startswith("thinking/") for key in rollout_counts(_groups(result))["block_metrics"])
