"""History admission at the SFT and normalized prompt boundaries."""

import pytest

from titaninfra.data.schema import HistoryAction, HistoryPolicy, HistorySummaryBlock
from titaninfra.data.sft import dispatch, history, normalize

FAMILIES = ('qwen3', 'qwen3_5', 'qwen2_5', 'llama3', 'deepseek_v3', 'deepseek_v4', 'gpt_oss', 'gemma4', 'kimi_vl')


class _StubTok:
    bos_token_id = 1
    eos_token_id = 2
    bos_token = '<s>'
    eos_token = '</s>'

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))

    def convert_tokens_to_ids(self, token):
        return sum(map(ord, token))

    def get_vocab(self):
        return {}


def _sample(summary=None):
    messages = [
        {'role': 'user', 'content': 'first'},
        {'role': 'assistant', 'blocks': [
            {'type': 'thinking', 'text': 'reason'}, {'type': 'text', 'text': 'first answer'},
        ]},
        {'role': 'user', 'content': 'second'},
        {'role': 'assistant', 'content': 'second answer'},
    ]
    if summary is not None:
        messages.insert(0, {'role': 'system', 'blocks': [summary]})
    return {'messages': messages}


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('policy', [HistoryPolicy(per_type={'thinking': HistoryAction(action='drop')}),
                                    HistoryPolicy(keep_last_n=1)])
def test_supported_history(family, policy):
    sample = _sample()
    normalized = normalize.from_sft_sample({**sample, 'history_policy': policy})
    history.require_normalized_history(family, normalized)
    assert dispatch.tokenize_sample(sample, _StubTok(), family, history_policy=policy) is not None


def _assert_rejected(family, policy, summary, match):
    sample = _sample(summary)
    with pytest.raises(ValueError, match=match) as sft:
        dispatch.tokenize_sample(sample, _StubTok(), family, history_policy=policy)
    with pytest.raises(ValueError, match=match) as prompt:
        history.require_normalized_history(family, normalize.from_sft_sample({**sample, 'history_policy': policy}))
    assert str(sft.value) == str(prompt.value)


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize(('policy', 'summary', 'match'), [
    (HistoryPolicy(per_type={'thinking': HistoryAction(action='summarize')}), None, 'history_policy_summarize'),
    ({'insert_summary': True}, None, '^insert_summary requires a supplied HistorySummaryBlock$'),
    ({'insert_summary': True}, {'type': 'history_summary', 'text': 'prior', 'style': 'system_prefix'},
     'history_summary_block.*history_summary_system_prefix'),
    (None, HistorySummaryBlock(text='prior', style='latest_reminder'), 'history_summary_latest_reminder'),
    (None, HistorySummaryBlock(text='prior', style='ephemeral_block'), 'history_summary_ephemeral_block'),
    (None, {'type': 'history_summary', 'text': 'prior'}, 'history_summary_block'),
])
def test_unsupported_history(family, policy, summary, match):
    if family == 'kimi_vl' and isinstance(summary, dict):
        sample = _sample(summary)
        assert dispatch.tokenize_sample(sample, _StubTok(), family, history_policy=policy) is not None
        return
    if family == 'deepseek_v4' and isinstance(summary, dict) and summary.get('type') == 'history_summary':
        style = summary.get('style', 'system_prefix')
        match = f'history_summary_{style}'
    if family == 'deepseek_v4' and summary is None and policy == {'insert_summary': True}:
        match = r'^insert_summary requires a supplied HistorySummaryBlock$'
    if family == 'deepseek_v4' and isinstance(summary, HistorySummaryBlock) and summary.style == 'latest_reminder':
        sample = _sample(summary)
        assert dispatch.tokenize_sample(sample, _StubTok(), family, history_policy=policy) is not None
        return
    _assert_rejected(family, policy, summary, match)


@pytest.mark.parametrize(('field', 'value'), [
    ('style', 'unknown'), ('style', []), ('text', '  '), ('text', None),
    ('compressed_turn_count', -1), ('compressed_turn_count', True),
    ('compressed_turn_count', 1.5), ('compressed_turn_count', 'bad'),
])
def test_invalid_summary(field, value):
    summary = {'type': 'history_summary', 'text': 'prior', field: value}
    _assert_rejected('qwen3', {'insert_summary': True}, summary, field)


def test_history_features():
    sample = _sample(HistorySummaryBlock(text='prior', style='ephemeral_block'))
    sample['history_policy'] = {'per_type': {'thinking': {'action': 'summarize'}}, 'keep_last_n': 1}
    assert {feature for feature in dispatch._detect_features(sample) if feature.startswith('history_')} == {
        'history_policy_drop', 'history_policy_summarize', 'history_summary_block', 'history_summary_ephemeral_block',
    }
