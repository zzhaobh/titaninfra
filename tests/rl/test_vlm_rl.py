import base64
import io
import re

import pytest
from PIL import Image

from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.backends.vllm.config import VLLMConfig
from titaninfra.rl.environments.renderer import KimiVLRenderer
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Completion, Rollout, RolloutStatus, Turn


class Tokenizer:
    def decode(self, ids):
        return ''.join(map(chr, ids))

    def encode(self, text, **kwargs):
        return [163605 if t == '<|media_pad|>' else ord(t) for t in re.findall(r'<\|media_pad\|>|.', text, re.S)]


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
                    'mm_placeholders': {'image': [{'offset': prompt.token_ids.index(163605), 'length': 64}]}}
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
