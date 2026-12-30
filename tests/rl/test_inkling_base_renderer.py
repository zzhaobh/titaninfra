"""CPU-only Mini Base image rendering and final-answer projection."""

import base64
import io
import re
from copy import deepcopy
from types import SimpleNamespace

import pytest
from PIL import Image

from titaninfra.config import MessageRolloutConfig, RendererConfig
from titaninfra.data.sft.segment import SegKind
from titaninfra.rl.backends.vllm.client import VLLMGenerateClient
from titaninfra.rl.environments.message import EnvInit, EnvStep, run_message_rollout
from titaninfra.rl.environments.renderer import build_configured_renderer, renderer_for_family
from titaninfra.rl.rubrics.geometry3k import geometry3k_reward
from titaninfra.rl.training import rollout_to_training_sample
from titaninfra.rl.types import Completion, RolloutGroup, RolloutStatus, Sample
from titaninfra.rl.vision import image_payload, server_ranges

FAMILY = "inkling2_loop"
EOS = 199999


class Tokenizer:
    """One ordinary ID per ASCII character and the exact Base control inventory."""

    bos_token_id = None
    pad_token_id = 199998
    eos_token_id = EOS
    chat_template = None
    init_kwargs = {"message_recipe": "inkling2-base/geometry3k-v1"}
    special = {
        "<|unused|>": 199998,
        "<|endoftext|>": 199999,
        "<|message_user|>": 200000,
        "<|message_model|>": 200001,
        "<|content_text|>": 200004,
        "<|content_image|>": 200005,
        "<|content_model_end_sampling|>": 200006,
        "<|content_thinking|>": 200008,
        "<|end_message|>": 200010,
        "<|unused_200054|>": 200054,
    }

    def __init__(self):
        self.added_tokens_decoder = {i: SimpleNamespace(content=name, special=True) for name, i in self.special.items()}

    def __len__(self):
        return 200058

    def convert_tokens_to_ids(self, name):
        return self.special[name]

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [
            ord(piece) if len(piece) == 1 else self.special[piece] for piece in re.findall(r"<\|\w+\|>|.", text, re.S)
        ]

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def question(color="red"):
    data = io.BytesIO()
    Image.new("RGB", (41, 81), color).save(data, "PNG")
    return [
        {
            "role": "user",
            "blocks": [
                {"type": "text", "text": "A "},
                {"type": "image", "source": {"type": "base64", "data": base64.b64encode(data.getvalue()).decode()}},
                {"type": "text", "text": " ?"},
            ],
        }
    ]


def frame(kind, text):
    return (200001, kind, *map(ord, text), 200010)


THOUGHT = frame(200008, r"\boxed{7}")
ANSWER = frame(200004, r"\boxed{4}")


def test_base_prompt_matches_independent_block_layout_without_prefill():
    renderer = build_configured_renderer(Tokenizer(), RendererConfig(family=FAMILY))
    messages = question()
    original = deepcopy(messages)
    prompt = renderer.render(messages)
    assert messages == original
    assert prompt.token_ids == (
        200000,
        200004,
        65,
        32,
        200010,
        200000,
        200005,
        *([200054] * 6),
        200010,
        200000,
        200004,
        32,
        63,
        200010,
    )
    assert renderer.render_prompt(messages) == prompt.token_ids
    assert prompt.stop_token_ids == (EOS,) and prompt.stop_policy.server_eos_token_id == EOS
    assert prompt.receipt.generation_trailer == ""
    assert [s.kind for s in prompt.token_spans] == [SegKind.CONTENT, SegKind.IMAGE, SegKind.CONTENT]
    assert all(not s.is_generation and s.loss_scale == 0 for s in prompt.token_spans)
    (image,) = prompt.multimodal
    assert image.grid_thw == (1, 3, 2) and image.family == FAMILY
    wire = image_payload(prompt.token_ids, prompt.multimodal)
    assert wire["token_ids"] == [t for t in prompt.token_ids if t != 200054]
    assert server_ranges(prompt.token_ids, prompt.multimodal) == [
        {"offset": 6, "length": 7, "is_embed": [False] + [True] * 6}
    ]
    with Image.open(io.BytesIO(base64.b64decode(image.png))) as decoded:
        assert decoded.mode == "RGBA" and decoded.getpixel((40, 80)) == (255, 0, 0, 255)
    for index in (0, 2):
        one = question()
        one[0]["blocks"].pop(index)
        assert renderer.render_prompt(one) == (prompt.token_ids[5:] if index == 0 else prompt.token_ids[:-5])


@pytest.mark.parametrize(
    "field,value",
    [
        ("eos_token_id", 200006),
        ("pad_token_id", EOS),
        ("bos_token_id", 1),
        ("chat_template", "chat"),
        ("init_kwargs", {}),
        ("init_kwargs", {"message_recipe": "inkling2-base/geometry3k-shared-v3"}),
    ],
)
def test_reject_foreign_asset(field, value):
    tok = Tokenizer()
    setattr(tok, field, value)
    with pytest.raises(ValueError, match="Mini Base"):
        renderer_for_family(tok, FAMILY)


def test_controls_and_chat_are_separate():
    tok = Tokenizer()
    tok.added_tokens_decoder[200054].special = False
    with pytest.raises(ValueError, match="200054"):
        renderer_for_family(tok, FAMILY)
    chat = Tokenizer()
    chat.init_kwargs = {}
    chat.chat_template = "chat"
    chat.eos_token_id = 200006
    renderer = renderer_for_family(chat, FAMILY)
    assert not renderer.uses_base_images and renderer.stop_token_ids == (200006,)


@pytest.mark.parametrize("options", [{"system_instruction": "extra"}, {"reasoning_effort": 0.0}])
def test_reject_preamble(options):
    with pytest.raises(ValueError, match="Mini Base"):
        build_configured_renderer(Tokenizer(), RendererConfig(family=FAMILY, **options))


def test_reject_unexpected_prompt():
    renderer = renderer_for_family(Tokenizer(), FAMILY)
    (q,) = question()
    for messages in (
        [q, q],
        [{**q, "content": "extra"}],
        [{**q, "blocks": q["blocks"][:1]}],
        [{**q, "blocks": q["blocks"] + [q["blocks"][1]]}],
        [{**q, "blocks": [q["blocks"][1], {"type": "text", "text": "<|message_model|>"}]}],
    ):
        with pytest.raises(ValueError):
            renderer.render(messages)


@pytest.mark.parametrize("thought", [(), THOUGHT])
def test_parse_keeps_original_frame_boundaries(thought):
    renderer = renderer_for_family(Tokenizer(), FAMILY)
    tokens = [*thought, *ANSWER, EOS]
    parsed = renderer.parse_completion(tokens, "stop")
    assert parsed.content == r"\boxed{4}" and not parsed.diagnostics and parsed.stop_token_id == EOS
    assert parsed.message.blocks[-1].text == parsed.content
    if thought:
        assert parsed.message.blocks[0].text == r"\boxed{7}"
    assert tokens == [*thought, *ANSWER, EOS]
    assert [(s.start, s.end, s.kind) for s in parsed.token_spans] == (
        ([(0, len(thought), SegKind.THINKING)] if thought else [])
        + [(len(thought), len(tokens) - 1, SegKind.CONTENT), (len(tokens) - 1, len(tokens), SegKind.STOP_MARKER)]
    )
    assert all(span.loss_scale == 1 and span.is_generation for span in parsed.token_spans)


@pytest.mark.parametrize(
    "tokens",
    [
        (*THOUGHT, EOS),
        (*THOUGHT, *ANSWER),
        (*ANSWER, 200006),
        (*ANSWER, *ANSWER, EOS),
        (*ANSWER, EOS, EOS),
        (*THOUGHT, 200001, 200004, 199998, 200010, EOS),
        (*ANSWER[:-1], EOS),
        (*frame(200004, "<think>"), EOS),
    ],
)
def test_never_recover_an_answer_from_a_broken_turn(tokens):
    parsed = renderer_for_family(Tokenizer(), FAMILY).parse_completion(tokens, "stop")
    assert parsed.diagnostics and not parsed.content and not parsed.message.blocks


async def episode(answer, *, finish="stop", cached=False, fault=None):
    renderer = renderer_for_family(Tokenizer(), FAMILY)
    source = question()
    prompt = renderer.render(source)
    tokens = (*THOUGHT, *answer, *((EOS,) if finish == "stop" else ()))
    policy = 3

    class Env:
        closed = False

        async def init(self, sample):
            return EnvInit(question("blue") if fault == "image" else sample.messages)

        async def step(self, message):
            assert finish == "stop" and message["content"] != r"\boxed{7}"
            return EnvStep(done=True)

        async def close(self):
            self.closed = True

    env = Env()

    async def generate(key, ids, *, images):
        assert images == prompt.multimodal and ids == prompt.token_ids
        message = VLLMGenerateClient._validate_parsed_message(renderer.parse_completion(tokens, finish))
        if fault == "content":
            message["content"] = r"\boxed{7}"
        return Completion(
            tokens, (-0.2,) * len(tokens), finish, policy, message, key, stop_reason=EOS if finish == "stop" else None
        )

    result = await run_message_rollout(
        Sample("sample", tuple(source), {"answer": "4"}),
        environment=env,
        renderer=renderer,
        generate_ids_fn=generate,
        request_id_prefix="g",
        policy_version=policy,
        reward_fn=geometry3k_reward,
        config=MessageRolloutConfig(max_turns=1),
        images=prompt.multimodal if cached else (),
        prompt_token_ids=prompt.token_ids if cached else None,
    )
    assert env.closed
    assert result.turns[0].images == prompt.multimodal and result.turns[0].completion.token_ids == tokens
    return result


@pytest.mark.asyncio
async def test_only_completed_final_answers_score_and_train():
    correct = await episode(ANSWER)
    incorrect = await episode(frame(200004, r"\boxed{3}"), cached=True)
    cut = await episode(ANSWER, finish="length")
    assert correct.reward.reward == 1 and incorrect.reward.reward == 0
    assert cut.status is RolloutStatus.TRUNCATED_MAX_LENGTH and cut.reward is None
    assert RolloutGroup("g", "sample", (cut, correct, incorrect)).candidate_indices == (1, 2)
    training = rollout_to_training_sample(correct, 1.0)
    assert training.images[0].hash_value == correct.turns[0].images[0].digest
    assert training.image_placeholders[0].offset == 7 and training.image_placeholders[0].length == 6
    size = len(THOUGHT) + len(ANSWER) + 1
    assert not training.loss_mask[:-size].any() and training.loss_mask[-size:].all()


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["image", "content"])
async def test_reject_changed_group_image_or_injected_score(fault):
    with pytest.raises(ValueError, match="Mini Base"):
        await episode(ANSWER, cached=True, fault=fault)
