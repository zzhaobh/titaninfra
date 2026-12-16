from __future__ import annotations

import pytest
from pydantic import ValidationError

from titaninfra.rl.config import RendererConfig
from titaninfra.rl.environments.renderer import (
    FamilyMessageRenderer,
    KimiVLRenderer,
    renderer_for_family,
)


class Tokenizer:
    eos_token_id = 0

    def __init__(self, markers):
        self.markers = tuple(markers)

    def convert_tokens_to_ids(self, token):
        return self.markers.index(token) if token in self.markers else None

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        if text in self.markers:
            return [self.markers.index(text)]
        return [100 + ord(char) for char in text]

    def decode(self, ids):
        return ''.join(self.markers[i] if i < len(self.markers) else chr(i - 100) for i in ids)


@pytest.mark.parametrize(
    ('family', 'stops'),
    [
        ('gpt_oss', ('<|return|>', '<|call|>')),
        ('qwen3', ('<|im_end|>', '<|endoftext|>')),
        ('qwen3_5', ('<|im_end|>', '<|endoftext|>')),
        ('qwen2_5', ('<|im_end|>', '<|endoftext|>')),
        ('llama3', ('<|eot_id|>', '<|end_of_text|>')),
        ('deepseek_v3', ('<｜end▁of▁sentence｜>',)),
        ('gemma4', ('<turn|>', '<|tool_response>', '<eos>')),
    ],
)
def test_factory_builds_declared_family_renderer(family, stops):
    renderer = renderer_for_family(Tokenizer(stops), family)
    assert type(renderer) is FamilyMessageRenderer
    assert renderer.family == family
    assert len(renderer.stop_token_ids) == len(stops)


def test_factory_preserves_kimi_renderer_contract():
    tokenizer = Tokenizer(('<|im_end|>',))
    tokenizer.convert_tokens_to_ids = lambda token: 163586 if token == '<|im_end|>' else None
    renderer = renderer_for_family(tokenizer, 'kimi_vl')
    assert type(renderer) is KimiVLRenderer
    parsed = renderer.parse_completion((163586,), 'stop')
    assert (parsed.content, parsed.stop_token_id, parsed.finish_reason, parsed.diagnostics) == ('', 163586, 'stop', ())


def test_factory_rejects_unknown_family_loudly():
    with pytest.raises(ValueError, match='Unknown encoder'):
        renderer_for_family(Tokenizer(()), 'unknown_family')


def test_live_renderer_config_remains_kimi_only():
    assert RendererConfig().family == 'kimi_vl'
    with pytest.raises(ValidationError):
        RendererConfig(family='gpt_oss')
