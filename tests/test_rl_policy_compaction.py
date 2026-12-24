import asyncio
import json
from dataclasses import asdict, replace

import pytest

from titaninfra.config import CompactionConfig, MessageRolloutConfig, PolicyCompactionConfig
from titaninfra.rl.agent import summary_training_samples
from titaninfra.rl.environments.message import EnvInit, EnvStep, run_message_rollout
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.types import BridgeAction, Completion, Sample


class Tokenizer:
    def encode(self, text, **kwargs):
        return [163586 if c == '\0' else ord(c) for c in text.replace('<|im_end|>', '\0')]

    def decode(self, ids):
        return ''.join('<|im_end|>' if i == 163586 else chr(i) for i in ids)


class Episode:
    def __init__(self, train, *, text='brief', version=3, spans=True, on_invalid_summary='drop_oldest', capped=False):
        self.requests = []
        self.renderer = KimiVLRenderer(Tokenizer())
        self.count = 0
        self.text = text
        self.version = version
        self.spans = spans
        self.capped = capped
        self.config = MessageRolloutConfig(
            max_turns=4, max_context_tokens=1024,
            compaction=CompactionConfig(trigger_tokens=350, max_compactions=2, policy=PolicyCompactionConfig(
                enabled=True, max_summary_tokens=12, train_summary_tokens=train,
                on_invalid_summary=on_invalid_summary,
            )),
        )

    async def init(self, sample):
        return EnvInit(sample.messages)

    async def step(self, message):
        self.count += 1
        if self.count == 4:
            return EnvStep(done=True)
        return EnvStep(messages=({'role': 'user', 'content': f'obs{self.count}'},))

    async def close(self):
        pass

    async def generate(self, request, prompt, *, max_tokens=None, cache_salt=None):
        summary = '-summary-' in request
        self.requests.append((request, prompt, cache_salt, max_tokens))
        text = self.text if summary else str(self.count) * 85
        version = self.version if summary else 3
        if summary and self.capped:
            assert max_tokens == 12
            ids = tuple(map(ord, text))
            return Completion(ids, (-0.5,) * len(ids), 'length', version, {'role': 'assistant', 'content': text},
                              request, weight_version_spans=((0, len(ids), version),) if self.spans else ())
        ids = (*map(ord, text), 163586)
        return Completion(ids, (-0.5,) * len(ids), 'stop', version, {'role': 'assistant', 'content': text},
                          request, weight_version_spans=((0, len(ids), version),) if self.spans else ())

    def run(self):
        return asyncio.run(run_message_rollout(
            Sample('s', ({'role': 'user', 'content': 'task'},)), environment=self, renderer=self.renderer,
            generate_ids_fn=self.generate, request_id_prefix='r', policy_version=3, config=self.config,
        ))


@pytest.mark.parametrize('train', [False, True])
def test_policy_compaction(train):
    from titaninfra.rl.training import rollout_to_training_documents

    env = Episode(train)
    rollout = env.run()
    assert len(rollout.turns) == 4 and len(rollout.segments) == 3
    assert len({salt for _, _, salt, _ in env.requests if salt}) == 4
    for i, turn in enumerate(rollout.turns[2:]):
        assert turn.bridge_action is BridgeAction.FULL_RENDER
        event = turn.compaction_event
        receipt = event.policy_receipt
        assert json.loads(json.dumps(asdict(event)))['policy_receipt']['train_summary_tokens'] is train
        with pytest.raises(ValueError, match='summary'):
            replace(event, summary_tokens=(0,) * len(event.summary_tokens))
        assert receipt.replaced_turn_span == (0, i + 1)
        assert receipt.prompt_token_ids == env.requests[2 + i * 2][1]
        prompt = env.renderer.detokenize(receipt.prompt_token_ids)
        assert f'obs{i + 1}' in prompt and f'obs{i + 2}' not in prompt
        assert receipt.completion.policy_version == 3
        assert receipt.summary_token_ids == tuple(map(ord, 'brief'))
        assert event.after_tokens == turn.prompt_token_ids
        assert event.before_tokens[event.replaced_span[1]:] == event.suffix_tokens
        assert env.renderer.detokenize(event.summary_tokens) == '<|im_system|>system<|im_middle|>brief<|im_end|>'
        assert env.renderer.detokenize(turn.prompt_token_ids).index('brief') < env.renderer.detokenize(
            turn.prompt_token_ids).index('task')
        with pytest.raises(ValueError):
            replace(receipt, summary_token_ids=(42,))
    docs = rollout_to_training_documents(rollout, 2.0, group_index=1, rollout_index=2)
    aux = summary_training_samples(rollout, episode_advantage=2.0, group_index=1, rollout_index=2)
    assert len(docs) == 3 + len(aux)
    assert all(not d.loss_mask[:len(t.prompt_token_ids)].any() for d, t in zip(docs[1:3], rollout.turns[2:], strict=True))
    assert len(aux) == (2 if train else 0)
    assert len(docs[3:]) == len(aux)
    for packed, expected in zip(docs[3:], aux, strict=True):
        assert packed.rollout_id == expected.rollout_id
        assert packed.token_ids.tolist() == expected.token_ids.tolist()
        assert packed.loss_mask.tolist() == expected.loss_mask.tolist()
        assert packed.logprobs.tolist() == pytest.approx(expected.logprobs.tolist())
        assert packed.advantage.tolist() == pytest.approx(expected.advantage.tolist())
    for sample in aux:
        assert sample.rollout_id.turn_id >= len(rollout.turns)
        assert sample.token_ids[sample.loss_mask].tolist() == list(map(ord, 'brief'))
        assert set(sample.advantage[sample.loss_mask]) == {2.0}
        assert set(sample.logprobs[sample.loss_mask]) == {-0.5}
        assert not sample.advantage[~sample.loss_mask].any()


@pytest.mark.parametrize('kwargs,match', [
    ({'version': 2}, 'policy_version'), ({'spans': False}, 'weight_version_spans'),
    ({'text': ' '}, 'nonempty'), ({'text': 'x' * 13}, 'max_summary_tokens'),
])
def test_bad_summary(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Episode(True, on_invalid_summary='fail', **kwargs).run()


@pytest.mark.parametrize('text', [' ', 'x' * 13])
def test_invalid_policy_summary_falls_back_to_pruning(text):
    from titaninfra.rl.training import rollout_to_training_documents

    episode = Episode(True, text=text)
    rollout = episode.run()
    assert len(rollout.turns) == 4 and len(rollout.segments) >= 2
    assert summary_training_samples(rollout, episode_advantage=1.0, group_index=0, rollout_index=0) == []
    assert len(rollout_to_training_documents(rollout, 1.0, group_index=0, rollout_index=0)) == len(rollout.segments)
    summary_requests = [r for r in episode.requests if '-summary-' in r[0]]
    assert summary_requests and all(r[3] == 12 for r in summary_requests)


def test_token_capped_summary_is_trainable():
    rollout = Episode(True, text='capped-brief', capped=True).run()
    aux = summary_training_samples(rollout, episode_advantage=1.0, group_index=0, rollout_index=0)
    assert len(aux) == 2
    for sample in aux:
        assert sample.token_ids[sample.loss_mask].tolist() == list(map(ord, 'capped-brief'))


def test_forged_spans():
    rollout = Episode(True).run()
    receipt = rollout.turns[2].compaction_event.policy_receipt
    object.__setattr__(receipt.completion, 'weight_version_spans', ((1, 6, 3),))
    with pytest.raises(ValueError, match='weight_version_spans'):
        summary_training_samples(rollout, episode_advantage=1.0, group_index=0, rollout_index=0)


def test_policy_config_roundtrip_and_defaults():
    assert not CompactionConfig(trigger_tokens=10).policy.enabled
    config = Episode(True).config
    assert MessageRolloutConfig.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(ValueError, match='requires enabled'):
        PolicyCompactionConfig(train_summary_tokens=True)
    with pytest.raises(ValueError, match='summarizer_policy'):
        PolicyCompactionConfig(enabled=True, summarizer_policy='external')


def test_receipt_rechecked_against_committed_version_and_actual_turn_span():
    rollout = Episode(True).run()
    with pytest.raises(ValueError, match='policy_version'):
        summary_training_samples(replace(rollout, policy_version=4), episode_advantage=1, group_index=0, rollout_index=0)
    last = rollout.turns[-1]
    event = last.compaction_event
    forged = replace(event.policy_receipt, replaced_turn_span=(0, 1))
    invalid = replace(last, compaction_event=replace(event, policy_receipt=forged))
    with pytest.raises(ValueError, match='turn span'):
        _ = replace(rollout, turns=(*rollout.turns[:-1], invalid)).segments
