"""The explicit Mini Base SFT format has no Chat effort prefix or assistant prefill."""

import re
from types import SimpleNamespace

import pytest
import torch

from titaninfra.data.block_metrics import capture_segments
from titaninfra.data.inkling2_base import RECIPE, uses_base_sft_template
from titaninfra.data.inkling2_tokenizer import validate_mini_tokenizer
from titaninfra.data.native_documents import _messages_settings
from titaninfra.data.sft.dispatch import finish_tokenize_sample, prepare_tokenize_sample, tokenize_sample
from titaninfra.data.sft.encoders.inkling2_loop import Inkling2Encoder
from titaninfra.data.sft.normalize import from_sft_sample
from titaninfra.data.sft.segment import SegKind, TokenClass

FAMILY = "inkling2_loop"
THINKING = "  Look at the two sides.\nThey have the same length. "
ANSWER = "Therefore the lengths agree.\n"


class Tokenizer:
    """One ordinary ID per character and explicit Base control IDs."""

    bos_token_id = None
    eos_token_id = 199999
    pad_token_id = 199998
    chat_template = None
    init_kwargs = {"message_recipe": "inkling2-base/geometry3k-shared-v3"}
    controls = {
        "<|unused|>": 199998,
        "<|endoftext|>": 199999,
        "<|message_user|>": 200000,
        "<|message_model|>": 200001,
        "<|message_system|>": 200002,
        "<|content_text|>": 200004,
        "<|content_image|>": 200005,
        "<|content_model_end_sampling|>": 200006,
        "<|content_thinking|>": 200008,
        "<|end_message|>": 200010,
        "<|unused_200054|>": 200054,
    }

    def __init__(self):
        self.added_tokens_decoder = {i: SimpleNamespace(content=tag, special=True) for tag, i in self.controls.items()}

    def __len__(self):
        return 200058

    def get_vocab(self):
        return SimpleNamespace(get=self.controls.get, values=lambda: range(len(self)))

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [self.controls[t] if t in self.controls else ord(t) for t in re.findall(r"<\|\w+\|>|.", text, re.S)]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(map(chr, ids))


def _sample(left="", right="Question?"):
    blocks = [{"type": "image", "source": {"type": "base64", "data": "AA=="}}]
    if left:
        blocks.insert(0, {"type": "text", "text": left})
    if right:
        blocks.append({"type": "text", "text": right})
    return {
        "messages": [
            {"role": "user", "blocks": blocks},
            {
                "role": "assistant",
                "blocks": [
                    {"type": "thinking", "text": THINKING},
                    {"type": "text", "text": ANSWER},
                ],
            },
        ]
    }


def _question_frame(text):
    return (200000, 200004, *map(ord, text), 200010) if text else ()


@pytest.mark.parametrize("left,right", [("", "Q?"), ("Q?", ""), ("See ", " please.")])
def test_base_masks_and_stop_match_in_serial_and_split_assembly(left, right):
    tokenizer = Tokenizer()
    sample = _sample(left, right)
    pixels = torch.arange(6 * 40 * 40 * 3, dtype=torch.float32).view(6, 40, 40, 3)
    images = [(pixels, torch.tensor([1, 2, 3]))]
    image = (200000, 200005, *([200054] * 6), 200010)
    prompt = _question_frame(left) + image + _question_frame(right)
    thought = (200001, 200008, *map(ord, THINKING), 200010)
    answer = (200001, 200004, *map(ord, ANSWER), 200010)
    target = thought + answer + (199999,)
    expected_codes = [0] * len(prompt) + [2] * len(thought) + [1] * len(answer) + [4]

    plan = prepare_tokenize_sample(sample, tokenizer, FAMILY)
    with capture_segments() as split_codes:
        split = finish_tokenize_sample(plan, tokenizer, images)
    with capture_segments() as serial_codes:
        serial = tokenize_sample(sample, tokenizer, FAMILY, decoded_images=images)
    assert list(split_codes) == list(serial_codes) == expected_codes

    stream = SimpleNamespace(messages_key="messages", family=FAMILY, resolve_stream_id=lambda: "base")
    width = len(prompt) + len(target) - 1
    for encoded in (serial, split):
        assert encoded.input_ids == prompt + target
        assert encoded.labels == (-100,) * len(prompt) + target
        assert encoded.labels[1:] == (-100,) * (len(prompt) - 1) + target
        assert encoded.positions == tuple(range(width + 1))
        assert encoded.loss_weights is None
        assert encoded.grid_thw == [(1, 2, 3)]
        torch.testing.assert_close(encoded.pixel_values, pixels, rtol=0, atol=0)
        # Grain budgets complete records including the final shifted EOS label.
        assert _messages_settings(stream, width, strict=True).rejection_reason(encoded) is None
        assert _messages_settings(stream, width - 1, strict=True).rejection_reason(encoded) == "overlength"


def test_base_policy_has_no_assistant_prefill_or_rollout_fallback():
    tok = Tokenizer()
    assert RECIPE == tok.init_kwargs["message_recipe"] and uses_base_sft_template(tok)
    validate_mini_tokenizer(tok)
    encoder = Inkling2Encoder(tok)
    policy = encoder.stop_policy()
    assert policy.stop_token_ids == (199999,) and policy.server_eos_token_id == 199999
    segments = encoder.encode_segments(from_sft_sample(_sample()))
    assert [part.kind for part in segments] == [
        SegKind.IMAGE,
        SegKind.CONTENT,
        SegKind.THINKING,
        SegKind.CONTENT,
        SegKind.STOP_MARKER,
    ]
    assert all(
        not part.is_generation and part.loss_scale == 0 and part.token_class == TokenClass.PROTOCOL
        for part in segments[:2]
    )
    assert all(
        part.is_generation and part.loss_scale == 1 and part.token_class == TokenClass.DECODED for part in segments[2:]
    )
    with pytest.raises(ValueError, match="rollout parsing"):
        encoder.parse_completion([200006], finish_reason="stop")
    with pytest.raises(ValueError, match="vocabulary override"):
        validate_mini_tokenizer(tok, override={"size": 200058})


@pytest.mark.parametrize(
    "change",
    [
        {"init_kwargs": {}},
        {"init_kwargs": {"message_recipe": "inkling2-base/geometry3k-v1"}},
        {"init_kwargs": {"message_recipe": "inkling2-base/geometry3k-native-v2"}},
        {"init_kwargs": {"message_recipe": "action/v1"}},
        {"chat_template": "{{ messages }}"},
        {"bos_token_id": 1},
        {"pad_token_id": 199999},
        {"eos_token_id": 200006, "pad_token_id": 199999},
    ],
)
def test_profile_conflicts_never_fall_back_to_chat(change):
    tok = Tokenizer()
    vars(tok).update(change)
    for validate in (validate_mini_tokenizer, Inkling2Encoder):
        with pytest.raises(ValueError, match="Base"):
            validate(tok)


def test_native_text_wrapper_cannot_silently_select_chat_for_base():
    with pytest.raises(ValueError, match="shared-v3"):
        Inkling2Encoder(SimpleNamespace(eos_id=199999))


def test_marker_identity_and_assistant_roundtrip():
    tok = Tokenizer()
    tok.added_tokens_decoder[200008].special = False
    with pytest.raises(ValueError, match="marker 200008"):
        Inkling2Encoder(tok)
    tok = Tokenizer()
    tok.decode = lambda ids, **kwargs: "".join(map(chr, ids)).strip()
    with pytest.raises(ValueError, match="round-trip"):
        Inkling2Encoder(tok).encode_segments(from_sft_sample(_sample()))


def test_chat_keeps_effort_and_chat_stop():
    tok = Tokenizer()
    tok.init_kwargs = {}
    tok.chat_template = "{{ messages }}"
    tok.eos_token_id, tok.pad_token_id = 200006, 199999
    assert not uses_base_sft_template(tok)
    validate_mini_tokenizer(tok)
    encoder = Inkling2Encoder(tok)
    assert encoder.stop_policy().stop_token_ids == (200006,)
    parts = encoder.encode_segments(from_sft_sample(_sample()))
    assert "Thinking effort level" in parts[0].text
    assert parts[-1].text == "<|content_model_end_sampling|>"


@pytest.mark.parametrize(
    "case",
    [
        "no_image",
        "duplicate_image",
        "answer_only",
        "reversed",
        "empty",
        "injected",
        "assistant_weight",
        "block_weight",
        "multi_turn",
        "effort",
        "system",
        "tools",
    ],
)
def test_reject_incomplete_or_unsupported_messages(case):
    sample = _sample()
    user, reply = sample["messages"]
    if case == "no_image":
        user["blocks"].pop(0)
    elif case == "duplicate_image":
        user["blocks"].append(user["blocks"][0])
    elif case == "answer_only":
        reply["blocks"].pop(0)
    elif case == "reversed":
        reply["blocks"].reverse()
    elif case == "empty":
        reply["blocks"][0]["text"] = " "
    elif case == "injected":
        reply["blocks"][1]["text"] += "<|end_message|>"
    elif case == "assistant_weight":
        reply["weight"] = 0
    elif case == "block_weight":
        reply["blocks"][0]["weight"] = 0.5
    elif case == "multi_turn":
        sample["messages"] *= 2
    elif case == "effort":
        sample["thinking_intent"] = {"effort": 0.5}
    elif case == "system":
        sample["system"] = "System prompt"
    else:
        sample["tools"] = [{"name": "calculator"}]
    with pytest.raises(ValueError, match="Base"):
        Inkling2Encoder(Tokenizer()).encode_segments(from_sft_sample(sample))


@pytest.mark.parametrize(
    "options",
    [
        {"loss_config": {"supervise_only": ["text", "thinking"]}},
        {"loss_config": {"type_overrides": {"thinking": 0.5}}},
        {"train_on_inputs": True},
    ],
)
def test_no_policy_may_drop_eos_or_reweight_the_frozen_target(options):
    for encode in (tokenize_sample, prepare_tokenize_sample):
        with pytest.raises(ValueError, match="supervise_only|Mini Base"):
            encode(_sample(), Tokenizer(), FAMILY, **options)
