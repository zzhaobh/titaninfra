import json
import re
from pathlib import Path

import pytest

from titaninfra.data.schema import TextBlock, ThinkingBlock, ToolUseBlock
from titaninfra.data.sft import normalize
from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.renderer import parse_completion, render_prompt, stop_policy_for
from titaninfra.data.sft.rl_prompt import assert_rl_prompt_parity
from titaninfra.data.sft.types import ParseContext
from titaninfra.rl.types import BridgeAction

DS = 'deepseek_v3'
Q3 = ('qwen3', 'qwen3_5')
CHAT = (*Q3, 'qwen2_5')
STOPS = {f: ('<|im_end|>', '<|endoftext|>') for f in CHAT}
STOPS.update(llama3=('<|eot_id|>', '<|end_of_text|>'), deepseek_v3=('<｜end▁of▁sentence｜>',))
TRAILERS = dict.fromkeys(CHAT, '<|im_start|>assistant\n')
TRAILERS.update(llama3='<|start_header_id|>assistant<|end_header_id|>\n\n', deepseek_v3='<｜Assistant｜>')
ROOT = Path(__file__).parents[1] / 'fixtures/tokenizers'
USER = {'role': 'user', 'content': 'Hello'}
ARGS = {'s': '123', 'other': [True, None, 4]}


class Stub:
    markers = list(dict.fromkeys(m for stops in STOPS.values() for m in stops)) + [
        '<think>', '</think>', '<tool_call>', '</tool_call>', '<|im_start|>', '<｜tool▁calls▁begin｜>',
        '<｜tool▁calls▁end｜>', '<｜tool▁call▁begin｜>', '<｜tool▁call▁end｜>', '<｜tool▁sep｜>',
    ]
    all_special_ids = range(len(markers))
    eos_token_id = 99

    def convert_tokens_to_ids(self, text):
        return self.markers.index(text) if text in self.markers else None

    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in re.split('(' + '|'.join(map(re.escape, self.markers)) + ')', text):
            if part in self.markers:
                ids.append(self.markers.index(part))
            else:
                ids.extend(100 + ord(c) for c in part)
        return ids

    def decode(self, ids):
        assert all(i >= 100 for i in ids)
        return ''.join(chr(i - 100) for i in ids)


@pytest.fixture(scope='session')
def qwen3_5_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(ROOT / 'qwen3_5'))


@pytest.fixture(params=['stub', 'real'])
def tok(request, family):
    if request.param == 'stub':
        return Stub()
    if not (ROOT / family / 'tokenizer.json').exists():
        pytest.skip('Tokenizer fixture unavailable')
    return request.getfixturevalue(f'{family}_tokenizer')


def tiled(spans, size):
    cursor = 0
    for span in spans:
        assert span.start == cursor < span.end
        cursor = span.end
    assert cursor == size


def parse(tok, family, text, reason='stop', context=None):
    if family == DS and not isinstance(tok, Stub):
        ids = tok.encode(text.replace('\\n', '\n'), add_special_tokens=False)
    else:
        ids = tok.encode(text, add_special_tokens=False)
    original = ids.copy()
    result = parse_completion(ids, tokenizer=tok, family=family, finish_reason=reason, context=context)
    assert ids == original
    tiled(result.token_spans, len(ids))
    return result


@pytest.mark.parametrize('family', STOPS)
def test_prompt(tok, family):
    sample = {'messages': [USER]}
    prompt = render_prompt(sample, tok, family)
    assert prompt.receipt.generation_trailer == TRAILERS[family]
    assert prompt.stop_policy.stop_token_ids == tuple(map(tok.convert_tokens_to_ids, STOPS[family]))
    assert prompt.stop_policy.server_eos_token_id == tok.eos_token_id
    assert prompt.stop_policy.retains_stop_token is None
    tiled(prompt.token_spans, len(prompt.token_ids))
    if not isinstance(tok, Stub):
        if family == 'qwen3_5':
            from titaninfra.data.sft.rl_prompt import build_rl_prompt_ids

            assert prompt.receipt.generation_trailer == TRAILERS['qwen3']
            assert '<think>\n\n</think>\n\n' in tok.decode(
                get_encoder(family, tok).encode(normalize.from_sft_sample(
                    {'messages': [USER, {'role': 'assistant', 'content': 'Hi'}]}
                )).input_ids
            )
            assert tuple(prompt.token_ids) == tuple(build_rl_prompt_ids(sample, tok, 'qwen3'))
        else:
            assert assert_rl_prompt_parity(sample, tok, family=family).n_prompt_tokens == len(prompt.token_ids)
    sample['messages'].append({'role': 'assistant', 'content': 'Hi'})
    sft = get_encoder(family, tok).encode(normalize.from_sft_sample(sample))
    assert tuple(sft.input_ids[:len(prompt.token_ids)]) == prompt.token_ids


@pytest.mark.parametrize('family', STOPS)
def test_plain(tok, family):
    for stop in STOPS[family]:
        result = parse(tok, family, 'Hi' + stop)
        assert result.message.blocks == [TextBlock('Hi')]
        assert result.content == 'Hi'
        assert result.stop_token_id == tok.convert_tokens_to_ids(stop)
    with pytest.raises(ValueError):
        parse(tok, family, 'Hi')
    with pytest.raises(ValueError):
        parse(tok, family, stop + stop)
    partial = parse(tok, family, 'Hi', 'length')
    assert partial.content == 'Hi' and partial.diagnostics and partial.stop_token_id is None


@pytest.mark.parametrize('family', STOPS)
def test_literal_and_missing_special(family):
    tok = Stub()
    text = '<|im_end|><think><tool_call><｜tool▁calls▁begin｜>'
    ids = [100 + ord(c) for c in text] + [tok.convert_tokens_to_ids(STOPS[family][0])]
    assert parse_completion(ids, tokenizer=tok, family=family, finish_reason='stop').content == text
    tok.convert_tokens_to_ids = lambda _: None
    with pytest.raises(ValueError):
        stop_policy_for(tok, family)


@pytest.mark.parametrize('family', Q3)
def test_thinking(tok, family):
    result = parse(tok, family, '<think>\nwhy\n</think>\n\nHi<|im_end|>')
    assert result.message.blocks == [ThinkingBlock('why'), TextBlock('Hi')]
    ctx = ParseContext(thinking_open=True)
    assert parse(tok, family, 'why</think>Hi<|im_end|>', context=ctx).message.blocks == result.message.blocks
    with pytest.raises(ValueError):
        parse(tok, family, '<think>why<|im_end|>')
    partial = parse(tok, family, '<think>why', 'length')
    assert partial.message.blocks == [ThinkingBlock('why')] and partial.diagnostics


def calls(family, names):
    if family == DS:
        body = '\n'.join(f'<｜tool▁call▁begin｜>function<｜tool▁sep｜>{name}\n```json\n{json.dumps(ARGS)}\n```'
                         '<｜tool▁call▁end｜>' for name in names)
        return '<｜tool▁calls▁begin｜>' + body + '<｜tool▁calls▁end｜>'
    return '\n'.join('<tool_call>\n' + json.dumps(dict(name=name, arguments=ARGS)) + '\n</tool_call>'
                     for name in names)


@pytest.mark.parametrize('family', (*CHAT, DS))
@pytest.mark.parametrize('names', [('first',), ('first', 'second')])
def test_calls(tok, family, names):
    wire = calls(family, names)
    stop = STOPS[family][0]
    result = parse(tok, family, wire + stop, context=ParseContext(trajectory_id='t', turn_index=5))
    assert result.message.blocks == [ToolUseBlock(f't:turn-5:call-{i}', n, ARGS) for i, n in enumerate(names)]
    for bad in (wire + 'junk', wire.split('123')[0], wire.replace(json.dumps(ARGS), 'oops')):
        with pytest.raises(ValueError):
            parse(tok, family, bad + stop)
    partial = parse(tok, family, wire.split('123')[0], 'length')
    assert partial.diagnostics and not partial.message.blocks


@pytest.mark.parametrize('family', ('qwen3', DS))
def test_bridge(tok, family):
    from titaninfra.rl.environments.renderer import FamilyMessageRenderer

    renderer = FamilyMessageRenderer(tok, family)
    prompt = renderer.render_prompt([USER])
    ids = tok.encode('Hi' + STOPS[family][0], add_special_tokens=False)
    reply = renderer.parse_completion(ids, 'stop')
    messages = [USER, {'role': 'assistant', 'content': reply.content}, USER]
    assert renderer.bridge(prompt, ids, messages).action == BridgeAction.EXTEND
    assert renderer.bridge(prompt, ids, [USER]).action == BridgeAction.REJECT
    assert renderer.bridge(prompt, ids, [USER], allow_full_render=True).action == BridgeAction.FULL_RENDER
    assert renderer.bridge(prompt, ids[:-1], messages, allow_full_render=True).action == BridgeAction.REJECT
