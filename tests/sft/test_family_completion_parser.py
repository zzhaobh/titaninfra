import re
from pathlib import Path

import pytest

from titaninfra.data.schema import TextBlock, ThinkingBlock, ToolUseBlock
from titaninfra.data.sft import normalize
from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.renderer import parse_completion, render_prompt, stop_policy_for
from titaninfra.data.sft.rl_prompt import assert_rl_prompt_parity
from titaninfra.data.sft.types import ParseContext
from titaninfra.rl.environments.renderer import KimiVLRenderer

DS = 'deepseek_v4'
EOS = '<｜end▁of▁sentence｜>'
ROOT = Path(__file__).parents[1] / 'fixtures/tokenizers/deepseek_v4'
CALLS = '''\n\n<｜DSML｜tool_calls>
<｜DSML｜invoke name="first">
<｜DSML｜parameter name="s" string="true">123</｜DSML｜parameter>
<｜DSML｜parameter name="a" string="false">[true, 2, null]</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name="second">
</｜DSML｜invoke>
</｜DSML｜tool_calls>'''


class Stub:
    specials = ['<｜begin▁of▁sentence｜>', EOS, '<｜User｜>', '<｜Assistant｜>', '<think>', '</think>', '｜DSML｜']
    all_special_ids = list(range(len(specials)))
    eos_token_id = 1

    def convert_tokens_to_ids(self, text):
        return self.specials.index(text) if text in self.specials else None

    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in re.split('(' + '|'.join(map(re.escape, self.specials)) + ')', text):
            if part in self.specials:
                ids.append(self.specials.index(part))
            else:
                ids.extend(100 + ord(c) for c in part)
        return ids

    def decode(self, ids):
        return ''.join(self.specials[i] if i < 100 else chr(i - 100) for i in ids)


@pytest.fixture(params=['stub', 'real'] if (ROOT / 'tokenizer.json').exists() else ['stub'])
def tok(request):
    return Stub() if request.param == 'stub' else request.getfixturevalue('deepseek_v4_tokenizer')


@pytest.mark.parametrize('options', [{}, {'thinking_intent': {'mode': 'off'}}, {'thinking_intent': {'mode': 'on'}},
                                     {'tools': [{'name': 'search', 'description': 'Search', 'input_schema': {}}]}])
def test_prompt(tok, options):
    sample = dict(messages=[{'role': 'user', 'content': 'What is the capital of France?'}], **options)
    prompt = render_prompt(sample, tok, DS)
    assert assert_rl_prompt_parity(sample, tok, family=DS).n_prompt_tokens == len(prompt.token_ids)
    trailer = '<｜Assistant｜>' + ('</think>' if options.get('thinking_intent', {}).get('mode') == 'off' else '<think>')
    assert tok.decode(prompt.token_ids).endswith(trailer)
    assert prompt.receipt.generation_trailer == trailer
    assert prompt.stop_policy.retains_stop_token is None
    assert prompt.stop_policy.stop_token_ids == (tok.convert_tokens_to_ids(EOS),)
    sample['messages'].append({'role': 'assistant', 'content': 'Paris'})
    sft = get_encoder(DS, tok).encode(normalize.from_sft_sample(sample))
    assert tuple(sft.input_ids[:len(prompt.token_ids)]) == prompt.token_ids


def parse(tok, text, reason='stop', context=None):
    ids = tok.encode(text, add_special_tokens=False)
    original = ids.copy()
    result = parse_completion(ids, tokenizer=tok, family=DS, finish_reason=reason, context=context)
    assert original == ids
    assert result.token_spans[-1].end == len(ids)
    return result


def test_calls(tok):
    result = parse(tok, 'why</think>answer' + CALLS + EOS, context=ParseContext(trajectory_id='t', turn_index=3))
    assert result.content == 'answer'
    assert result.message.role == 'assistant'
    assert result.message.blocks == [ThinkingBlock('why'), TextBlock('answer'),
                                     ToolUseBlock('t:turn-3:call-0', 'first', {'s': '123', 'a': [True, 2, None]}),
                                     ToolUseBlock('t:turn-3:call-1', 'second', {})]
    assert parse(tok, 'chat' + EOS, context=ParseContext(thinking_open=False)).message.blocks == [TextBlock('chat')]


@pytest.mark.parametrize('bad', ['why' + EOS, 'why</think>', '</think><｜User｜>' + EOS, '</think>' + CALLS + 'x' + EOS,
                                 '</think>' + CALLS.replace('</｜DSML｜invoke>', '') + EOS,
                                 '</think>' + CALLS.replace('</｜DSML｜parameter>', '') + EOS,
                                 '</think>' + CALLS.replace('[true, 2, null]', 'oops') + EOS])
def test_malformed(tok, bad):
    with pytest.raises(ValueError):
        parse(tok, bad)


@pytest.mark.parametrize('partial', ['why', 'why</think>text', '</think>' + CALLS[:80], '</think>' + EOS])
def test_partial(tok, partial):
    result = parse(tok, partial, 'length')
    assert result.stop_token_id is None and result.diagnostics
    assert not any(isinstance(block, ToolUseBlock) for block in result.message.blocks)


def test_literal_and_bad_policy():
    tok = Stub()
    ids = [5, *(100 + ord(c) for c in EOS), 1]
    assert parse_completion(ids, tokenizer=tok, family=DS, finish_reason='stop').content == EOS
    tok.convert_tokens_to_ids = lambda _: None
    with pytest.raises(ValueError):
        stop_policy_for(tok, DS)
    with pytest.raises(ValueError):
        stop_policy_for(Stub(), 'qwen3')
    with pytest.raises(ValueError, match='Unknown encoder'):
        parse_completion([], tokenizer=Stub(), family='unsupported-family', finish_reason='stop')


@pytest.mark.parametrize('reason, tail', [('length', [163586]), ('stop', [163586, 7]), ('stop', [])])
def test_kimi(reason, tail):
    class Kimi:
        eos_token_id = 7
        decode = staticmethod(str)

    ids = [3, 163586, 4] + tail
    parsed = parse_completion(ids, tokenizer=Kimi(), family='kimi_vl', finish_reason=reason)
    legacy = KimiVLRenderer(Kimi()).parse_completion(ids, reason)
    assert parsed.content == legacy.content == str(ids if reason == 'length' else ids[:3])
    assert parsed.message.blocks == [TextBlock(parsed.content)]
    assert parsed.stop_token_id == legacy.stop_token_id == (163586 if reason == 'stop' and tail else None)
    assert parsed.diagnostics == legacy.diagnostics
    assert ids == [3, 163586, 4] + tail


def test_multiturn_oracle(tok):
    sample = {"system": "be precise", "messages": [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
    ]}
    assert_rl_prompt_parity(sample, tok, family=DS)


def test_golden_completion(tok):
    golden = (ROOT / "encoding/tests/test_output_2.txt").read_text().rstrip("\n")
    completion = golden.rsplit("<｜Assistant｜><think>", 1)[1]
    parsed = parse(tok, completion)
    assert parsed.content == "The capital of France is Paris."
    assert parsed.stop_token_id == tok.convert_tokens_to_ids(EOS)
    assert isinstance(parsed.message.blocks[0], ThinkingBlock)
