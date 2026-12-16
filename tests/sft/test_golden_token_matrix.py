"""Offline SFT / generation boundary contracts. MATRIX contains expectations, not run results."""

from pathlib import Path
from typing import NamedTuple

import pytest

from titaninfra.data.sft import normalize
from titaninfra.data.sft.assembler import assemble
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.loss_policy import LossPolicy, resolve_weights
from titaninfra.data.sft.renderer import parse_completion, render_prompt, stop_policy_for
from titaninfra.data.sft.rl_prompt import build_rl_prompt_ids
from titaninfra.data.sft.types import ParseContext, SegKind

from .test_family_completion_parser import Stub


class DeepSeekStub(Stub):
    specials = [*Stub.specials, '<｜Assistant｜>', '<｜end▁of▁sentence｜>']
    all_special_ids = list(range(len(specials)))

    def convert_tokens_to_ids(self, text):
        return self.specials.index(text) if text in self.specials else None

    def decode(self, ids):
        return ''.join(self.specials[i] if i < len(self.specials) else chr(i - 100) for i in ids)


class Row(NamedTuple):
    thinking: bool
    tools: bool
    parallel: bool
    trailer: str | None = None


MATRIX = {
    'stub': Row(True, True, False, '<｜Assistant｜><think>'),
    'qwen3': Row(True, True, True, '<|im_start|>assistant\n'),
    'qwen3_5': Row(True, True, True, '<|im_start|>assistant\n'),
    'qwen2_5': Row(False, False, False, '<|im_start|>assistant\n'),
    'llama3': Row(False, False, False, '<|start_header_id|>assistant<|end_header_id|>\n\n'),
    'deepseek_v3': Row(False, True, True, '<｜Assistant｜>'),
    'deepseek_v4': Row(True, True, False, '<｜Assistant｜><think>'),
    'gpt_oss': Row(True, True, True, '<|start|>assistant'),
    'gemma4': Row(True, True, True, '<|turn>model\n'),
    'kimi_vl': Row(False, False, False, '<|im_assistant|>assistant<|im_middle|>'),
}
ROOT = Path(__file__).resolve().parents[1] / 'fixtures/tokenizers'


@pytest.fixture(scope='module')
def tokenizer(request):
    family = request.param
    if family == 'stub':
        return DeepSeekStub()
    files = ('tiktoken.model', 'tokenization_moonshot.py') if family == 'kimi_vl' else ('tokenizer.json',)
    for name in files:
        if not (ROOT / family / name).is_file():
            pytest.skip(f'Missing offline tokenizer fixture: {family}/{name}')
    if family == 'qwen3_5':
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(ROOT / family), local_files_only=True)
    return request.getfixturevalue(f'{family}_tokenizer')


def cases():
    for source in MATRIX:
        family = 'deepseek_v4' if source == 'stub' else source
        scenarios = ['plain', 'system', 'multi', 'current', 'historical', 'tools', 'boundary']
        if family in ('deepseek_v4', 'kimi_vl'):
            scenarios.append('summary')
        if MATRIX[family].parallel:
            scenarios.append('parallel')
        if family != 'kimi_vl':
            scenarios.append('unsupported')
        if family == 'deepseek_v4':
            scenarios.append('off')
        if family == 'deepseek_v4':
            scenarios.append('summary_unsupported')
        for scenario in scenarios:
            yield pytest.param(source, family, scenario, id=f'{source}-{scenario}')


def sample(scenario):
    messages = []
    prompt = {'messages': messages}
    user = {'role': 'user', 'content': 'Question?'}
    reply = {'role': 'assistant', 'blocks': [{'type': 'text', 'text': 'Answer'}]}
    thought = {'type': 'thinking', 'text': 'Reason'}
    if scenario == 'system':
        prompt['system'] = 'Be concise.'
    if scenario == 'off':
        prompt['thinking_intent'] = {'mode': 'off'}
    if scenario in ('summary', 'summary_unsupported'):
        messages.extend([
            {'role': 'user', 'content': 'First?'},
            {'role': 'assistant', 'content': 'First answer'},
        ])
        style = 'latest_reminder' if scenario == 'summary' else 'system_prefix'
        messages.append({'role': 'system', 'blocks': [
            {'type': 'history_summary', 'text': 'Earlier context', 'style': style}]})
    if scenario == 'current':
        reply['blocks'].insert(0, thought)
    if scenario == 'unsupported':
        user = {'role': 'user', 'blocks': [{'type': 'image', 'url': 'unused'},
                                          {'type': 'text', 'text': 'Question?'}]}
    if scenario == 'boundary':
        reply['blocks'] = [{'type': 'text', 'text': s} for s in ('Answer.\n', '\nNext')]
    if scenario in ('multi', 'historical', 'tools', 'parallel'):
        messages.append({'role': 'user', 'content': 'First?'})
        if scenario in ('tools', 'parallel'):
            prompt['tools'] = [{'name': 'lookup', 'description': 'Lookup', 'input_schema': {'type': 'object', 'properties': {}}}]
            calls = [{'type': 'tool_use', 'id': f'c{i}', 'name': 'lookup', 'input': {}}
                     for i in range(2 if scenario == 'parallel' else 1)]
            messages.append({'role': 'assistant', 'blocks': calls})
            for call in calls:
                messages.append({'role': 'tool', 'blocks': [
                    {'type': 'tool_result', 'tool_use_id': call['id'], 'text': 'Found'}]})
        blocks = [thought] if scenario == 'historical' else []
        messages.append({'role': 'assistant', 'blocks': [*blocks, {'type': 'text', 'text': 'First'}]})
    messages.append(user)
    return prompt, reply


def check_render(prompt, tokenizer, family, ids, stop, completion, off):
    trailer = MATRIX[family].trailer
    if trailer is None:
        with pytest.raises(NotImplementedError, match=family):
            stop_policy_for(tokenizer, family)
        with pytest.raises(NotImplementedError, match=family):
            parse_completion(completion, finish_reason='stop', tokenizer=tokenizer, family=family)
        with pytest.raises(NotImplementedError, match=family):
            render_prompt(prompt, tokenizer, family)
        return
    rendered = render_prompt(prompt, tokenizer, family)
    assert list(rendered.token_ids) == ids
    assert rendered.receipt.family == rendered.receipt.encoder == family
    expected_trailer = '<｜Assistant｜></think>' if off else trailer
    assert rendered.receipt.generation_trailer == expected_trailer
    cursor = 0
    for span in rendered.token_spans:
        assert span.start == cursor < span.end
        assert span.loss_scale == 0
        cursor = span.end
    assert cursor == len(ids)
    policy = stop_policy_for(tokenizer, family)
    assert rendered.stop_policy == policy
    assert stop in policy.stop_token_ids
    if family == 'gpt_oss':
        completion_text = '<|channel|>final<|message|>Answer'
    elif family == 'deepseek_v4':
        completion_text = 'Reason</think>Answer'
    else:
        completion_text = 'Answer'
    completion_ids = tokenizer.encode(completion_text, add_special_tokens=False) + [stop]
    parsed = parse_completion(completion_ids, finish_reason='stop', tokenizer=tokenizer, family=family,
                              context=ParseContext(thinking_open=family == 'deepseek_v4'))
    assert parsed.stop_token_id == stop
    assert parsed.content == 'Answer'


@pytest.mark.parametrize('scenario', ['plain', 'system', 'boundary'])
def test_stub_tokenizer_executes_matrix_logic(scenario):
    tokenizer = DeepSeekStub()
    prompt, reply = sample(scenario)
    full = {**prompt, 'messages': [*prompt['messages'], reply]}
    encoded = tokenize_sample(full, tokenizer, family='deepseek_v4')
    ids = build_rl_prompt_ids(prompt, tokenizer, family='deepseek_v4')
    assert ids == list(encoded.input_ids[:len(ids)])
    assert len(encoded.input_ids) == len(encoded.labels)
    assert any(label != -100 for label in encoded.labels)
    rendered = render_prompt(prompt, tokenizer, family='deepseek_v4')
    assert rendered.token_ids == tuple(ids)
    cursor = 0
    for span in rendered.token_spans:
        assert span.start == cursor < span.end
        assert span.loss_scale == 0
        cursor = span.end
    assert cursor == len(ids)


@pytest.mark.parametrize('tokenizer,family,scenario', list(cases()), indirect=['tokenizer'])
def test_golden(tokenizer, family, scenario, caplog):
    row = MATRIX[family]
    prompt, reply = sample(scenario)
    full = {**prompt, 'messages': [*prompt['messages'], reply]}
    if scenario.startswith('summary'):
        summary = prompt['messages'][-1]
        full['messages'] = [summary, {'role': 'user', 'content': 'Question?'}, reply]
        full['history_policy'] = None
    if scenario == 'summary_unsupported':
        if family != 'deepseek_v4':
            pytest.skip('Summary-style rejection is covered by test_summary_capability.py')
        full['messages'][0] = {'role': 'system', 'blocks': [
            {'type': 'history_summary', 'text': 'Earlier context', 'style': 'system_prefix'}]}
        with pytest.raises(ValueError, match='history_summary_system_prefix'):
            tokenize_sample(full, tokenizer, family)
        return
    if scenario == 'summary':
        if family == 'kimi_vl':
            full['messages'][0] = {'role': 'system', 'blocks': [
                {'type': 'history_summary', 'text': 'Earlier context', 'style': 'system_prefix'}]}
            encoded = tokenize_sample(full, tokenizer, family, train_on_inputs=True)
            expected = tokenizer.encode(
                '<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|>'
                '<|im_system|>system<|im_middle|>Earlier context<|im_end|>', add_special_tokens=False,
            )
            assert encoded.input_ids[:len(expected)] == tuple(expected)
            assert set(encoded.labels[:len(expected)]) == {-100}
            return
        full['messages'][0] = {'role': 'system', 'blocks': [
            {'type': 'history_summary', 'text': 'Earlier context', 'style': 'latest_reminder'}]}
        full['history_policy'] = None
        encoded_summary = tokenize_sample(full, tokenizer, family)
        normalized_summary = normalize.from_sft_sample(full)
        assert any(message.role == 'latest_reminder' and message.weight == 0
                   for message in normalized_summary.messages)
        assert len(encoded_summary.input_ids) == len(encoded_summary.labels)
        reminder_id = tokenizer.convert_tokens_to_ids('<｜latest_reminder｜>')
        if reminder_id is not None:
            index = encoded_summary.input_ids.index(reminder_id)
            assert encoded_summary.labels[index] == -100
        return
    if family == 'qwen3_5' and scenario == 'unsupported':
        with pytest.raises(ValueError, match='decoded_images'):
            tokenize_sample(full, tokenizer, family)
        return
    if family == 'kimi_vl' and scenario == 'tools':
        with pytest.raises(NotImplementedError, match='tools_declaration'):
            tokenize_sample(full, tokenizer, family)
        assert 'capability_mismatch family=kimi_vl feature=tools_declaration' in caplog.text
        return
    full['messages'][-1]['weight'] = 0.5
    encoded = tokenize_sample(full, tokenizer, family)
    weights = encoded.loss_weights or tuple(float(label != -100) for label in encoded.labels)
    assert len(encoded.input_ids) == len(encoded.labels) == len(weights) > 0
    for token, label, weight in zip(encoded.input_ids, encoded.labels, weights, strict=True):
        assert label == (token if weight else -100)
    rejected = []
    if scenario == 'unsupported' and family != 'qwen3_5':
        rejected.append('ImageBlock')
    if scenario in ('current', 'historical') and not row.thinking:
        rejected.append('ThinkingBlock')
    if scenario in ('tools', 'parallel') and not row.tools:
        rejected.extend(['ToolUseBlock', 'ToolResultBlock'])
    if family == 'gpt_oss' and scenario in ('tools', 'parallel'):
        assert encoded.loss_weights is None
        return
    if rejected:
        for block in rejected:
            assert any('capability_mismatch' in r.message and f'family={family}' in r.message
                       and f'block={block}' in r.message for r in caplog.records)
        assert any(weights)
        return
    normalized = normalize.from_sft_sample(full)
    normalized = resolve_weights(normalized, LossPolicy())
    segments = get_encoder(family, tokenizer).encode_segments(normalized)
    trace = assemble(segments, tokenizer, mode='sft', include_token_spans=True)
    assert trace.input_ids == encoded.input_ids
    stops = []
    for span in trace.debug['token_spans']:
        span_weights = weights[span.start:span.end]
        if span.role != 'assistant':
            assert not any(span_weights)
        elif span.kind == SegKind.STOP_MARKER:
            assert all(w > 0 for w in span_weights)
            stops.append(span)
    assert stops
    if scenario == 'boundary':
        joined = tokenizer.encode('Answer.\n\nNext', add_special_tokens=False)
        assert any(list(encoded.input_ids[i:i+len(joined)]) == joined for i in range(stops[-1].start))
    ids = build_rl_prompt_ids(prompt, tokenizer, family)
    assert ids and ids == list(encoded.input_ids[:len(ids)])
    stop = stops[-1]
    completion_end = max(span.end for span in trace.debug['token_spans']
                         if span.role == 'assistant' and span.kind == SegKind.STOP_MARKER)
    assert len(ids) <= stop.start
    completion = list(encoded.input_ids[len(ids):completion_end])
    check_render(prompt, tokenizer, family, ids, encoded.input_ids[stop.start], completion, scenario == 'off')
