"""Compare a sampled action with the native SFT serialization and supervision."""

from itertools import zip_longest

import msgspec

from titaninfra.data.native_encoder import MessageResult
from titaninfra.data.schema import ActionBlock
from titaninfra.data.sft.dispatch import tokenize_sample
from titaninfra.data.sft.segment import SegKind
from titaninfra.rl.vision import prepare_images

from .protocol import check_action_tokens


def verify_action(encoder, messages, token_ids, *, finish_reason) -> MessageResult:
    check_action_tokens(encoder.tokenizer, encoder.family)
    prompt = encoder.render(messages)
    ids = tuple(token_ids)
    parsed = encoder.decode(ids, finish_reason=finish_reason)
    if finish_reason != "stop" or not any(isinstance(b, ActionBlock) for b in parsed.message.blocks):
        raise ValueError("expected a complete sampled action")
    decoded = []
    if prompt.multimodal:
        if encoder.image_budget is not None:
            messages = encoder._prompt_sample(messages)["messages"]
        images = prepare_images(messages, encoder.family, decoded=decoded)
        if images != prompt.multimodal:
            raise ValueError("prompt image mismatch")
    sample = encoder._sample([*messages, {"role": "assistant", "blocks": msgspec.to_builtins(parsed.message.blocks)}])
    encoded = tokenize_sample(
        sample,
        encoder.tokenizer,
        encoder.family,
        decoded_images=decoded or None,
        loss_config={"supervise_only": ["action"]},
        sft_mask_mode="manual",
    )
    expected = (*prompt.token_ids, *ids)
    # ChatML appends an ungenerated newline after the sampled stop.
    if encoder.family == "qwen3":
        expected += tuple(encoder.tokenizer.encode("\n", add_special_tokens=False))
    for i, (left, right) in enumerate(zip_longest(encoded.input_ids, expected)):
        if left != right:
            raise ValueError(f"first token mismatch at {i}: SFT={left}, inference={right}")
    targets = {i for span in parsed.token_spans if span.kind is SegKind.ACTION for i in range(span.start, span.end)}
    if not targets:
        raise ValueError("missing sampled action spans")
    for offset, token in enumerate(ids):
        i = len(prompt.token_ids) + offset
        if encoded.labels[i] != (token if offset in targets else -100):
            raise ValueError(f"first action label mismatch at {i}")
    return MessageResult(prompt, ids, parsed)
