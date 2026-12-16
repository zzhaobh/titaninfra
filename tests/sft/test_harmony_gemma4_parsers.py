"""Native prompt and sampled-token contracts for Harmony and Gemma 4."""

import pytest

from titaninfra.data.schema import TextBlock, ThinkingBlock, ToolUseBlock
from titaninfra.data.sft import normalize
from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.renderer import parse_completion, render_prompt, stop_policy_for
from titaninfra.data.sft.rl_prompt import assert_rl_prompt_parity, build_rl_prompt_ids
from titaninfra.data.sft.types import ParseContext

H = "gpt_oss"
G = "gemma4"
ANALYSIS = "<|channel|>analysis<|message|>think"
NEXT = "<|end|><|start|>assistant"
FINAL = "<|channel|>final<|message|>"
CALL = " to=functions.foo<|channel|>commentary json<|message|>"
THOUGHT = "<|channel>thought\nthink\n<channel|>"
STOPS = {H: ("<|return|>", "<|call|>"), G: ("<turn|>", "<|tool_response>", "<eos>")}


class Stub:
    markers = (*STOPS[H], *STOPS[G], "<|start|>", "<|channel|>", "<|message|>", "<|end|>",
               "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", '<|"|>')
    all_special_ids = range(len(markers))
    eos_token_id = 0

    def convert_tokens_to_ids(self, marker):
        return self.markers.index(marker)

    def encode(self, text, add_special_tokens=False):
        ids = []
        while text:
            marker = next((m for m in self.markers if text.startswith(m)), None)
            ids.append(self.convert_tokens_to_ids(marker) if marker else ord(text[0]) + 100)
            text = text[len(marker) if marker else 1:]
        return ids

    def decode(self, ids, **kwargs):
        reverse = {self.convert_tokens_to_ids(marker): marker for marker in self.markers}
        return ''.join(reverse[i] if i in reverse else chr(i - 100) for i in ids)


def tiled(spans, ids):
    offset = 0
    for span in spans:
        assert span.start == offset < span.end
        offset = span.end
    assert offset == len(ids)


@pytest.mark.parametrize('family,trailer', [(H, '<|start|>assistant'), (G, '<|turn>model\n')])
def test_receipt(request, family, trailer):
    tok = request.getfixturevalue(family + '_tokenizer')
    messages = [{'role': 'user', 'content': 'Hi'}]
    sample = {'messages': messages}
    if family == H:
        sample['system'] = 'You are ChatGPT, a large language model trained by OpenAI.'
        sample['metadata'] = {'reasoning_effort': 'medium'}
    prompt = render_prompt(sample, tok, family)
    assert prompt.receipt.family == family
    assert prompt.token_ids == tuple(build_rl_prompt_ids(sample, tok, family=family))
    assert tok.decode(prompt.token_ids).endswith(trailer)
    tiled(prompt.token_spans, prompt.token_ids)
    policy = prompt.stop_policy
    assert policy.stop_token_ids == tuple(map(tok.convert_tokens_to_ids, STOPS[family]))
    assert policy.server_eos_token_id == tok.eos_token_id
    assert policy.retains_stop_token is None
    decoded = tok.decode(prompt.token_ids, skip_special_tokens=False)
    assert decoded.endswith(trailer)
    assert tuple(build_rl_prompt_ids(sample, tok, family=family)) == prompt.token_ids
    if family == G:
        assert_rl_prompt_parity(sample, tok, family=family)


def parse(family, wire, tok=None, reason='stop'):
    tok = tok or Stub()
    ids = tok.encode(wire, add_special_tokens=False) if isinstance(wire, str) else list(wire)
    result = parse_completion(ids, tokenizer=tok, family=family, finish_reason=reason,
                              context=ParseContext(trajectory_id='t', turn_index=3))
    tiled(result.token_spans, ids)
    assert result.message.role == 'assistant'
    assert result.stop_token_id == (ids[-1] if reason == 'stop' else None)
    assert bool(result.diagnostics) == (reason == 'length')
    return result


@pytest.mark.parametrize('real', [False, True])
def test_harmony(request, real):
    tok = request.getfixturevalue('gpt_oss_tokenizer') if real else Stub()
    assert parse(H, ANALYSIS + '<|return|>', tok).message.blocks == [ThinkingBlock('think')]
    result = parse(H, ANALYSIS + NEXT + FINAL + 'yes<|return|>', tok)
    assert result.content == 'yes'
    assert result.message.blocks == [ThinkingBlock('think'), TextBlock('yes')]
    call = parse(H, ANALYSIS + NEXT + CALL + '{"x":1}<|call|>', tok)
    assert call.message.blocks == [ThinkingBlock('think'), ToolUseBlock('t:turn-3:call-0', 'foo', {'x': 1})]


@pytest.mark.parametrize('real', [False, True])
def test_gemma(request, real):
    tok = request.getfixturevalue('gemma4_tokenizer') if real else Stub()
    assert parse(G, 'yes<eos>', tok).content == 'yes'
    wire = ('<|channel>thought\nthink\n<channel|>'
            '<|tool_call>call:foo{x:1}<tool_call|><|tool_response>')
    assert parse(G, wire, tok).message.blocks == [
        ThinkingBlock('think'), ToolUseBlock('t:turn-3:call-0', 'foo', {'x': 1})
    ]
    call = '<|tool_call>call:foo{x:<|\"|>a,b<|\"|>,nested:{ok:true}}<tool_call|><|tool_response>'
    assert parse(G, call, tok).message.blocks == [
        ToolUseBlock('t:turn-3:call-0', 'foo', {'x': 'a,b', 'nested': {'ok': True}})
    ]


@pytest.mark.parametrize('family,literal', [(H, '<|end|>'), (G, '<turn|>')])
def test_literal(family, literal):
    tok = Stub()
    ids = tok.encode(FINAL if family == H else '') + [ord(c) + 100 for c in literal] + tok.encode(STOPS[family][0])
    assert parse(family, ids).content == literal


@pytest.mark.parametrize('family,wire', [
    (H, ANALYSIS + '<|end|>'), (H, FINAL + 'yes'), (H, FINAL + 'yes<|return|>extra'),
    (H, CALL + '[]<|call|>'), (H, CALL + '{<|call|>'), (H, FINAL + '{}<|call|>'),
    (H, '<|channel|>bad<|message|>no<|return|>'), (H, ANALYSIS + NEXT + 'bad<|return|>'),
    (G, 'yes'), (G, 'yes<|tool_response>extra'),
    (G, '<|channel>other\nx<channel|><turn|>'), (G, 'x<turn|>extra<turn|>'),
    (G, '<|tool_call>call:f{x:}<tool_call|><turn|>'), (G, '<|tool_call>call:f{}<turn|>'),
])
def test_invalid(family, wire):
    with pytest.raises(ValueError):
        parse(family, wire)


@pytest.mark.parametrize('family,wire', [(H, ANALYSIS + NEXT + CALL + '{"x":'), (G, THOUGHT + '<|tool_call>call:f{')])
def test_partial(family, wire):
    result = parse(family, wire, reason='length')
    assert result.diagnostics
    assert tuple(result.message.blocks) in ((), (ThinkingBlock('think'),))


@pytest.mark.parametrize('family', [H, G])
def test_split_stop(family):
    tok = Stub()
    tok.encode = lambda *args, **kwargs: [1, 2]
    with pytest.raises(ValueError):
        stop_policy_for(tok, family)


def test_gpt_oss_official_history_final_uses_end_not_return():
    tok = Stub()
    messages = [
        {'role': 'user', 'content': 'First?'},
        {'role': 'assistant', 'content': 'First answer'},
        {'role': 'user', 'content': 'Second?'},
        {'role': 'assistant', 'blocks': [ThinkingBlock('Reason'), TextBlock('Second answer')]},
    ]
    prompt = render_prompt({'messages': messages[:-1]}, tok, H)
    encoded = get_encoder(H, tok).encode(normalize.from_sft_sample({'messages': messages}))
    assert tuple(encoded.input_ids[:len(prompt.token_ids)]) == prompt.token_ids
    return_id = tok.convert_tokens_to_ids('<|return|>')
    end_id = tok.convert_tokens_to_ids('<|end|>')
    assert encoded.input_ids.count(return_id) == 1
    assert encoded.input_ids[-1] == return_id
    history = render_prompt({'messages': messages + [{'role': 'user', 'content': 'Third?'}]}, tok, H)
    assert history.token_ids.count(return_id) == 0
    assert end_id in history.token_ids


def test_gpt_oss_bridge_rejects_return_to_end_history_rewrite():
    from titaninfra.rl.environments.renderer import FamilyMessageRenderer
    from titaninfra.rl.types import BridgeAction

    tok = Stub()
    renderer = FamilyMessageRenderer(tok, H)
    messages = [{'role': 'user', 'content': 'First?'}]
    prompt = renderer.render_prompt(messages)
    completion = tuple(tok.encode(FINAL + 'First answer<|return|>'))
    next_messages = [*messages, {'role': 'assistant', 'content': 'First answer'},
                     {'role': 'user', 'content': 'Second?'}]
    result = renderer.bridge(prompt, completion, next_messages)
    assert result.action is BridgeAction.REJECT
    assert result.prompt is None
    full = renderer.bridge(prompt, completion, next_messages, allow_full_render=True)
    assert full.action is BridgeAction.FULL_RENDER
    assert full.prefix_len == 0
