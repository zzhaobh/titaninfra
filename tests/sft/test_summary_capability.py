import pytest

from tests.fixtures.tokenizers.deepseek_v4.encoding.encoding_dsv4 import encode_messages
from tests.sft.test_family_completion_parser import DS, ROOT, Stub
from titaninfra.data.schema import HistoryPolicy, HistorySummaryBlock
from titaninfra.data.sft import dispatch, normalize
from titaninfra.data.sft.encoders import get_encoder
from titaninfra.data.sft.renderer import render_prompt
from titaninfra.data.sft.segment import TokenClass
from titaninfra.data.sft.types import IGNORE_INDEX
from titaninfra.rl.agent.compaction import compact


class ReminderTokenizer(Stub):
    specials = [*Stub.specials, '<｜latest_reminder｜>']
    all_special_ids = list(range(len(specials)))


@pytest.mark.parametrize('tokenizer', ['stub', 'real'] if (ROOT / 'tokenizer.json').exists() else ['stub'])
def test_summary_wire(request, tokenizer):
    tok = ReminderTokenizer() if tokenizer == 'stub' else request.getfixturevalue('deepseek_v4_tokenizer')
    summary = HistorySummaryBlock('prior', 1, 'latest_reminder')
    row = {'system': 'rules', 'messages': [
        {'role': 'system', 'blocks': [summary]}, {'role': 'user', 'content': 'question'},
        {'role': 'assistant', 'content': 'answer'},
    ]}
    sample = normalize.from_sft_sample(row)
    msg = sample.messages[0]
    assert (msg.role, msg.turn_role, msg.weight) == ('latest_reminder', 'summary', 0)
    seg, = [s for s in get_encoder(DS, tok).encode_segments(sample) if s.msg_index == 0]
    assert seg.token_class == TokenClass.PROTOCOL and not seg.is_generation and seg.loss_scale == 0
    expected = encode_messages([{'role': 'system', 'content': 'rules'},
                                {'role': 'latest_reminder', 'content': 'prior'}, row['messages'][1]],
                               thinking_mode='thinking')
    encoded = dispatch.tokenize_sample(row, tok, DS, train_on_inputs=True)
    ids = tuple(tok.encode(expected, add_special_tokens=False))
    assert encoded.input_ids[:len(ids)] == ids
    start = ids.index(tok.convert_tokens_to_ids('<｜latest_reminder｜>'))
    stop = ids.index(tok.convert_tokens_to_ids('<｜User｜>'))
    assert set(encoded.labels[start:stop]) == {IGNORE_INDEX}
    assert encoded.labels[-1] != IGNORE_INDEX
    assert tok.decode(encoded.input_ids).find('<｜latest_reminder｜>prior') > 0


@pytest.mark.parametrize('keep_last_n', [1, 2])
def test_dsv4_summary_compaction_preserves_prefix_suffix_and_zero_loss(keep_last_n):
    tok = ReminderTokenizer()
    messages = tuple({'role': role, 'content': str(i)} for i, role in enumerate(
        ('system', 'user', 'assistant', 'user', 'assistant', 'user', 'assistant', 'user')
    ))

    class Renderer:
        family = DS

        def render(self, messages, *, history):
            return render_prompt({'messages': list(messages)}, tok, DS, history=history)

    renderer = Renderer()
    before = renderer.render(messages, history=None).token_ids
    starts = (1, 3, 5, 7)
    candidate = normalize.resolve_history_window(
        messages, starts, HistoryPolicy(keep_last_n=keep_last_n), family=DS, summarize=lambda old: 'summary',
    )
    trigger = len(renderer.render(messages, history=candidate).token_ids)
    result = compact(renderer, messages, starts, before, trigger, summarize=lambda old: 'summary')
    assert result is not None
    window, event = result
    after = renderer.render(messages, history=window)
    text = tok.decode(after.token_ids)
    assert '<｜latest_reminder｜>summary' in text
    assert after.token_ids[:event.replaced_span[0]] == before[:event.replaced_span[0]]
    assert before[:event.replaced_span[0]] == after.token_ids[:event.replaced_span[0]]
    assert event.after_tokens == after.token_ids
    assert event.after_tokens == before[:event.replaced_span[0]] + event.summary_tokens + event.suffix_tokens
    reminder_spans = [s for s in after.token_spans if s.role == 'latest_reminder']
    assert len(reminder_spans) == 1
    summary_span = reminder_spans[0]
    assert summary_span.loss_scale == 0
    assert after.token_ids[summary_span.start:summary_span.end] == event.summary_tokens
    retained = messages[starts[-keep_last_n]:]
    suffix = renderer.render(retained, history=None).token_ids
    assert after.token_ids[-(len(suffix) - 1):] == suffix[1:]
    assert window.end == starts[-keep_last_n]
    assert len(event.after_tokens) < len(before)
    with pytest.raises(ValueError, match='repeated summary compaction'):
        compact(renderer, messages + messages[-1:], starts + (len(messages),), after.token_ids,
                trigger, previous=window, summarize=lambda old: 'next summary')


@pytest.mark.parametrize('style', ['ephemeral_block', 'system_prefix'])
def test_unsupported_style(style):
    with pytest.raises(ValueError, match='history_summary_' + style):
        dispatch.tokenize_sample({'messages': [
            {'role': 'system', 'blocks': [HistorySummaryBlock('prior', style=style)]},
            {'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': 'answer'},
        ]}, ReminderTokenizer(), DS)


@pytest.mark.parametrize('system', [None, 'rules'])
@pytest.mark.parametrize('insert', [False, True])
def test_kimi_summary_wire(kimi_vl_tokenizer, system, insert):
    from titaninfra.data.sft.segment import SegKind

    tok = kimi_vl_tokenizer
    prefix = [{'role': 'system', 'content': system}] if system else []
    summary = {'role': 'system', 'blocks': [HistorySummaryBlock('prior', 1, 'system_prefix')]}
    user = {'role': 'user', 'content': 'question'}
    row = {'messages': [*prefix, summary, user, {'role': 'assistant', 'content': 'answer'}]}
    if insert:
        row['history_policy'] = {'insert_summary': True}
    segments = get_encoder('kimi_vl', tok).encode_segments(normalize.from_sft_sample(row))
    seg = segments[1]
    assert seg.text == '<|im_system|>system<|im_middle|>prior<|im_end|>'
    assert (seg.kind, seg.token_class, seg.loss_scale, seg.is_generation) == (
        SegKind.SYSTEM, TokenClass.PROTOCOL, 0, False,
    )
    expected = f'<|im_system|>system<|im_middle|>{system or "You are a helpful assistant"}<|im_end|>'
    assert segments[0].text == expected
    encoded = dispatch.tokenize_sample(row, tok, 'kimi_vl', train_on_inputs=True)
    prompt = render_prompt({**row, 'messages': row['messages'][:-1]}, tok, 'kimi_vl')
    span, = [s for s in prompt.token_spans if s.msg_index == len(prefix)]
    assert span.loss_scale == 0 and span.role == 'system'
    assert prompt.token_ids[:span.end] == tuple(tok.encode(expected + seg.text, add_special_tokens=False))
    assert encoded.input_ids[:len(prompt.token_ids)] == prompt.token_ids
    assert set(encoded.labels[span.start:span.end]) == {IGNORE_INDEX}
    assert encoded.labels[-1] != IGNORE_INDEX


@pytest.mark.parametrize('explicit', [False, True])
def test_kimi_native_compaction(kimi_vl_tokenizer, explicit):
    from titaninfra.rl.environments.renderer import KimiVLRenderer

    renderer = KimiVLRenderer(kimi_vl_tokenizer)
    prefix = ({'role': 'system', 'content': 'rules'},) if explicit else ()
    pinned = (*prefix, {'role': 'user', 'content': 'task'})
    old = ({'role': 'assistant', 'content': 'old' * 50}, {'role': 'user', 'content': 'next'})
    retained = ({'role': 'assistant', 'content': 'recent'}, {'role': 'user', 'content': 'question'})
    messages = pinned + old + retained
    before = renderer.render_prompt(messages)
    window, event = compact(renderer, messages, (len(pinned), len(pinned) + 2), before, len(before) - 1,
                            summarize=lambda _: 'brief')
    assert window.summary.style == 'system_prefix'
    assert event.after_tokens == renderer.render(messages, history=window).token_ids
    assert event.suffix_tokens == before[event.replaced_span[1]:]
    assert renderer.detokenize(event.pinned_tokens) == '<|im_user|>user<|im_middle|>task<|im_end|>'
    assert renderer.detokenize(event.suffix_tokens).startswith('<|im_assistant|>assistant<|im_middle|>recent')
    assert renderer.detokenize(event.summary_tokens) == '<|im_system|>system<|im_middle|>brief<|im_end|>'
