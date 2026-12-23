"""Grain validation uses exact token IDs without materializing an HF vocabulary."""

from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from titaninfra.data.grain_documents import _image_header, _validate_vision, _vision_tokenizer
from titaninfra.data.multimodal.vision_tokens import _resolve_vision_token_ids


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        ({"<|content_image|>": 7, "<|unused_200054|>": 200054, "<|end_message|>": 8}, (7, 200054, 8)),
        ({"<|vision_start|>": 4, "<|image_pad|>": 5, "<|vision_end|>": 6}, (4, 5, 6)),
        (
            {"<|media_start|>": 4, "<|media_pad|>": 0, "<|media_end|>": 6, "<|unused_200054|>": 200054},
            (4, 0, 6),
        ),
    ],
)
def test_backend_lookup_matches_shared_resolver_without_vocab_copy(entries, expected):
    backend = Tokenizer(WordLevel({"<unk>": 1, **entries}, unk_token="<unk>"))

    def reject_copy():
        pytest.fail("vision lookup should not copy the vocabulary")

    fast = SimpleNamespace(backend_tokenizer=backend, get_vocab=reject_copy)
    fallback = SimpleNamespace(get_vocab=lambda: {**entries, "<unk>": 1})
    assert _resolve_vision_token_ids(_vision_tokenizer(fast)) == expected
    assert _resolve_vision_token_ids(_vision_tokenizer(fallback)) == expected


def test_vision_validation_uses_exact_membership_and_observes_added_tokens():
    backend = Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>"))
    tokenizer = SimpleNamespace(backend_tokenizer=backend)
    assert _image_header(tokenizer) == ()
    with pytest.raises(ValueError, match="missing vision token"):
        _validate_vision([], tokenizer)
    backend.add_special_tokens(["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"])
    _validate_vision([(0, -100)], tokenizer)
    with pytest.raises(ValueError, match="image_span"):
        _validate_vision([(backend.token_to_id("<|image_pad|>"), -100)], tokenizer)
