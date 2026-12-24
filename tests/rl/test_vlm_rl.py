import base64
import io
import re

import pytest
from PIL import Image

from titaninfra.config import VLLMConfig
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn


class Tokenizer:
    def decode(self, ids):
        return ''.join(map(chr, ids))

    def encode(self, text, **kwargs):
        return [ord(t) if len(t) == 1 else (163605 if 'media_pad' in t else 163586)
                for t in re.findall(r'<\|(?:media_pad|im_end)\|>|.', text, re.S)]


def messages(color='red'):
    data = io.BytesIO()
    Image.new('RGB', (55, 56), color).save(data, 'PNG')
    return [{'role': 'user', 'blocks': [
        {'type': 'image', 'source': {'type': 'base64', 'data': base64.b64encode(data.getvalue()).decode()}},
        {'type': 'text', 'text': 'Color?'},
    ]}]


def test_image_identity_and_payload():
    renderer = KimiVLRenderer(Tokenizer())
    prompt = renderer.render(messages())
    assert prompt.token_ids.count(163605) == 4
    assert prompt.multimodal[0].digest == renderer.render(messages()).multimodal[0].digest
    assert prompt.multimodal[0].digest != renderer.render(messages('blue')).multimodal[0].digest
    assert prompt.multimodal != renderer.render(messages('blue')).multimodal
    config = VLLMConfig(base_url='http://localhost', image_inputs=True)
    payload = VLLMGenerateClient(config)._build_payload('req', list(prompt.token_ids), None, images=prompt.multimodal)
    assert payload['token_ids'].count(163605) == 1
    assert payload['content_parts'] == [{'type': 'image_url', 'url': 'data:image/png;base64,' + messages()[0]['blocks'][0]['source']['data']}]
    with pytest.raises(ValueError, match='image_inputs'):
        VLLMGenerateClient(VLLMConfig(base_url='http://localhost'))._build_payload(
            'req', list(prompt.token_ids), None, images=prompt.multimodal)


def test_training_images():
    prompt = KimiVLRenderer(Tokenizer()).render(messages())
    completion = Completion((12, 13), (-0.2, -0.3), 'stop', 0, {'role': 'assistant', 'content': 'red'}, 'req')
    turn = Turn(completion, prompt.token_ids, images=prompt.multimodal)
    sample = rollout_to_training_sample(Rollout('s', 0, RolloutStatus.COMPLETED, (turn,)), 2.0)
    assert sample.images[0].grid_thw == (1, 4, 4)
    assert sample.image_placeholders[0].offset == prompt.token_ids.index(163605)
    assert sample.image_placeholders[0].length == 4
    for values in (sample.loss_mask, sample.logprobs, sample.advantage):
        assert not values[:-2].any() and values[-2:].all()


@pytest.mark.parametrize('source', [{}, {'type': 'base64', 'data': 'bad!'}, {'type': 'base64', 'data': 'abcd'}])
def test_bad_image(source):
    rows = messages()
    rows[0]['blocks'][0]['source'] = source
    with pytest.raises(ValueError, match='image|source'):
        KimiVLRenderer(Tokenizer()).render(rows)


def test_text_only():
    prompt = KimiVLRenderer(Tokenizer()).render([{'role': 'user', 'content': 'Color?'}])
    assert prompt.multimodal is None
    client = VLLMGenerateClient(VLLMConfig(base_url='http://localhost'))
    payload = client._build_payload('req', list(prompt.token_ids), None)
    assert 'content_parts' not in payload and tuple(payload['token_ids']) == prompt.token_ids


@pytest.mark.asyncio
async def test_gym_rollout_and_expansion_check():
    import json

    from examples.rl.kimi_vlm_grpo import build_config
    from titaninfra.rl.backends.vllm.http import HttpResponse
    from titaninfra.rl.gym import image_qa_dataset, image_qa_reward, make_image_qa_environment
    from titaninfra.rl.services.rollout import RolloutService

    sample = next(image_qa_dataset())
    renderer = KimiVLRenderer(Tokenizer())
    prompt = renderer.render(sample.messages)
    assert prompt.token_ids.count(163605) == 64
    assert sample == next(image_qa_dataset())

    class Transport:
        echo = list(prompt.token_ids)

        async def request(self, method, path, *, json_body):
            assert path == '/inference/v1/generate'
            assert json_body['content_parts'][0]['url'].startswith('data:image/png;base64,')
            assert json_body['token_ids'].count(163605) == 1
            choice = {'token_ids': [52], 'finish_reason': 'stop',
                      'logprobs': {'content': [{'token_id': 52, 'logprob': -0.1}]}}
            body = {'request_id': json_body['request_id'], 'prompt_token_ids': self.echo, 'choices': [choice],
                    # vLLM 0.35 serializes the placeholder range through a
                    # Pydantic model that keeps the unset ``is_embed`` key.
                    'mm_placeholders': {'image': [{'offset': prompt.token_ids.index(163605), 'length': 64,
                                                   'is_embed': None}]}}
            return HttpResponse(200, {}, json.dumps(body).encode())

    transport = Transport()
    client = VLLMGenerateClient(VLLMConfig(base_url='http://localhost', image_inputs=True),
                                transport=transport, detokenize=lambda _: '4')
    service = RolloutService(renderer, client, reward_fn=image_qa_reward, config=build_config().environment,
                             environment_factory=make_image_qa_environment)
    group = await service.run_group(sample, 'group', 2, 0)
    for rollout in group.rollouts:
        assert rollout.reward.reward == 1.0
        assert rollout.turns[0].images == prompt.multimodal
    transport.echo = []
    with pytest.raises(ValueError, match='expanded image prompt'):
        await client.generate('req', prompt.token_ids, images=prompt.multimodal)


def test_normalized_placeholders_drops_unset_is_embed_only():
    from titaninfra.rl.backends.vllm.client import _normalized_placeholders

    # An unset ``is_embed`` carries no information and is dropped.
    assert _normalized_placeholders(
        {'image': [{'offset': 15, 'length': 64, 'is_embed': None}]}
    ) == {'image': [{'offset': 15, 'length': 64}]}
    # A populated mask stays, so a real change in the embedding positions
    # still fails the comparison.
    masked = {'image': [{'offset': 14, 'length': 65, 'is_embed': [False] + [True] * 64}]}
    assert _normalized_placeholders(masked) == masked
    # A shape that is not a mapping is returned unchanged.
    assert _normalized_placeholders(None) is None
    assert _normalized_placeholders({'image': 'bad'}) == {'image': 'bad'}


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', [None, 'missing', 'session', 'sample', 'nan'])
async def test_image_session(fault):
    from dataclasses import replace

    from titaninfra.config import MessageRolloutConfig
    from titaninfra.rl.environments.message import EnvInit, EnvStep, run_message_rollout
    from titaninfra.rl.types import BridgeAction, Sample, SessionScore
    from titaninfra.rl.vision import image_payload

    renderer = KimiVLRenderer(Tokenizer())
    calls = []

    class Env:
        closed = False

        async def init(self, sample):
            return EnvInit(messages())

        async def step(self, assistant):
            return EnvStep(messages('blue')) if len(calls) == 1 else EnvStep(done=True)

        async def score_session(self, session_id, policy_version):
            assert not self.closed
            if fault == 'missing':
                return None
            return SessionScore('other' if fault == 'session' else session_id,
                                'wrong' if fault == 'sample' else 's', policy_version, 2,
                                float('nan') if fault == 'nan' else 0.25, 'private')

        async def close(self):
            self.closed = True

    async def generate(key, ids, *, images):
        calls.append(image_payload(ids, images))
        assert 'private' not in renderer.detokenize(ids)
        return Completion((52, 163586), (-0.2, -0.3), 'stop', 0, {'role': 'assistant', 'content': '4'}, key)

    env = Env()
    result = await run_message_rollout(Sample('s', tuple(messages('green')), {}), environment=env,
                                       renderer=renderer, generate_ids_fn=generate, request_id_prefix='a',
                                       policy_version=0, config=MessageRolloutConfig(require_session_score=True))
    assert env.closed
    if fault:
        assert result.status is RolloutStatus.ERROR_INFRA and result.reward is None
        return
    assert result.environment_score.state_digest == 'private' and result.reward.reward == 0.25
    first, second = result.turns
    assert second.bridge_action is BridgeAction.EXTEND
    assert calls[1]['token_ids'].count(163605) == len(calls[1]['content_parts']) == 2
    assert calls[1]['content_parts'][:1] == calls[0]['content_parts']
    packed = rollout_to_training_sample(result, 1.0)
    assert [i.hash_value for i in packed.images] == [i.digest for i in second.images]
    assert [i.grid_thw for i in packed.images] == [(1, 4, 4)] * 2
    assert packed.loss_mask.nonzero()[0].tolist() == [len(t.prompt_token_ids) + j for t in result.turns for j in range(2)]
    with pytest.raises(ValueError):
        rollout_to_training_sample(replace(result, turns=(first, replace(second, images=second.images[::-1]))), 1.0)
    for prior in (messages('blue'), [{'role': 'user', 'content': 'Color?'}]):
        bridge = renderer.bridge(first.prompt_token_ids, first.completion.token_ids,
                                 [*prior, first.completion.message, *messages('blue')],
                                 previous_images=first.images, allow_full_render=True)
        assert bridge.action is BridgeAction.REJECT


def test_image_turn_config():
    from examples.rl.kimi_vlm_grpo import build_config
    from titaninfra.config import RLConfig

    data = build_config().model_dump()
    for n in range(2, 9):
        data['environment']['max_turns'] = n
        assert RLConfig(**data).environment.max_turns == n
    data['environment']['compaction'] = {'trigger_tokens': 256, 'max_compactions': 1}
    with pytest.raises(ValueError, match='compaction'):
        RLConfig(**data)
