import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from titaninfra.rl.agent.config import CompactionConfig
from titaninfra.rl.environments.message import EnvInit, EnvStep, MessageRolloutConfig, run_message_rollout
from titaninfra.rl.types import BridgeAction, Completion, RolloutGroup, Sample


class Scenario:
    family = "kimi_vl"

    def render(self, messages, *, history):
        from titaninfra.data.sft import normalize

        sample = normalize.from_sft_sample({"messages": list(messages)}, history=history)
        assert sample.history_policy.keep_last_n == 1
        return SimpleNamespace(token_ids=tuple(int(m.blocks[0].text) for m in sample.messages))
    def __init__(self):
        self.calls = []

    async def init(self, sample):
        return EnvInit(messages=sample.messages)

    async def step(self, message):
        if len(self.calls) == 4:
            return EnvStep(done=True)
        return EnvStep(messages=({"role": "user", "content": str(10 + len(self.calls))},))

    async def close(self):
        self.closed = True

    def render_prompt(self, messages):
        return tuple(int(m["content"]) for m in messages)

    def bridge(self, prompt, ids, messages, **kwargs):
        return SimpleNamespace(
            action=BridgeAction.EXTEND,
            prefix_len=len(prompt) + len(ids),
            prompt=self.render(messages, history=kwargs["history"]) if "history" in kwargs else SimpleNamespace(
                token_ids=self.render_prompt(messages)
            ),
        )

    def parse_completion(self, ids, reason):
        return SimpleNamespace(content=str(ids[0]))

    async def generate(self, request, prompt, **kwargs):
        self.calls.append(kwargs)
        n = len(self.calls)
        return Completion(
            (n,),
            (-float(n),),
            "stop",
            0,
            {"role": "assistant", "content": str(n)},
            request,
            weight_version_spans=((0, 1, 0),),
        )


def episode(limit=2):
    env = Scenario()
    rollout = asyncio.run(
        run_message_rollout(
            Sample("s", ({"role": "user", "content": "9"},)),
            environment=env,
            renderer=env,
            generate_ids_fn=env.generate,
            request_id_prefix="r",
            policy_version=0,
            config=MessageRolloutConfig(
                max_turns=4, max_context_tokens=5, compaction=CompactionConfig(trigger_tokens=3, max_compactions=limit)
            ),
        )
    )
    assert env.closed
    return rollout, env.calls


def test_full_render():
    rollout, calls = episode()
    assert calls[:2] == [{}, {}]
    assert calls[2]["cache_salt"] != calls[3]["cache_salt"]
    assert [t.prompt_token_ids for t in rollout.turns] == [(9,), (9, 1, 11), (9, 2, 12), (9, 3, 13)]
    assert rollout.turns[2].prompt_prefix_len == 0
    assert rollout.turns[2].bridge_action is BridgeAction.FULL_RENDER
    root, child, last = rollout.segments
    assert child.parent_segment_id == root.segment_id and last.parent_segment_id == child.segment_id
    event = rollout.turns[2].compaction_event
    assert (event.tokens_before, event.tokens_after, event.replaced_span) == (5, 3, (1, 3))
    with pytest.raises(ValueError):
        replace(event, tokens_after=4)
    assert len(episode(1)[0].turns) == 3


def test_expansion():
    from titaninfra.rl.config import GRPOConfig
    from titaninfra.rl.services.trainer import _build_training_sample_group

    rollout, _ = episode()
    group = RolloutGroup("g", "s", (rollout, rollout), (2.0, -2.0))
    packed = _build_training_sample_group(
        group,
        GRPOConfig(
            group_size=2,
            num_prompts_per_step=1,
            clip_epsilon=0.2,
            kl_coef=0,
            normalize_advantage=True,
            advantage_epsilon=1e-6,
        ),
        7,
    )
    assert packed.group_id == 7 and len(packed.training_samples) == 6
    assert [s.rollout_id.turn_id for s in packed.training_samples] == [0, 2, 3] * 2
    for i, s in enumerate(packed.training_samples):
        assert s.loss_mask.tolist() == ([False, True, False, True] if i % 3 == 0 else [False] * 3 + [True])
        assert set(s.advantage[s.loss_mask]) == {2.0 if i < 3 else -2.0}
        assert s.logprobs[s.loss_mask].tolist() == [[-1.0, -2.0], [-3.0], [-4.0]][i % 3]


def test_summary_window(monkeypatch):
    from titaninfra.data.schema import HistorySummaryBlock
    from titaninfra.data.sft import capabilities as caps
    from titaninfra.data.sft.encoders import kimi_vl
    from titaninfra.rl.agent.compaction import compact

    monkeypatch.setattr(kimi_vl, "SUPPORTED_FEATURES", frozenset({
        caps.FEATURE_HISTORY_POLICY_SUMMARIZE, caps.FEATURE_HISTORY_SUMMARY_BLOCK,
        caps.FEATURE_HISTORY_SUMMARY_SYSTEM_PREFIX,
    }))
    messages = tuple({"role": role, "content": str(i)} for i, role in enumerate(
        ("user", "assistant", "user", "assistant", "user"), 1
    ))

    class SummaryRenderer(Scenario):
        def render(self, messages, *, history):
            from titaninfra.data.sft import normalize

            sample = normalize.from_sft_sample({"messages": list(messages)}, history=history)
            summary = sample.messages[1]
            assert sample.history_policy.insert_summary and summary.turn_role == "summary"
            assert summary.weight == 0 and summary.blocks == (HistorySummaryBlock("99", 1, "system_prefix", 0.0),)
            ids = tuple(int(m.blocks[0].text) for m in sample.messages)
            span = SimpleNamespace(start=1, end=2, msg_index=1, loss_scale=0, role="system")
            return SimpleNamespace(token_ids=ids, token_spans=(span,))

    seen = []
    window, event = compact(SummaryRenderer(), messages, (1, 3), (1, 2, 3, 4, 5), 4,
                            summarize=lambda old: seen.append(old) or "99")
    assert seen == [messages[1:3]]
    assert event.summary_tokens == (99,) and event.after_tokens == (1, 99, 4, 5)
    assert SummaryRenderer().render(messages + messages[-2:], history=window).token_ids == (1, 99, 4, 5, 4, 5)
