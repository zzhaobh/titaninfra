"""Shared action layout and supervised spans for SFT and sampled policy tokens."""

from titaninfra.config.message_mask import block_multiplier
from titaninfra.data.schema import InvalidSampleError
from titaninfra.data.sft.segment import SegKind, Segment, TokenClass

from .protocol import PROTOCOLS


def action_segments(blocks, *, family, index, generation, weight, overrides, header=""):
    """Frame one contiguous action once, independently of loss boundaries."""
    protocol = PROTOCOLS[family]
    payload = "".join(b.text for b in blocks)
    reserved = (
        *protocol.special_tokens,
        "<|message_model|>",
        "<|end_message|>",
        "<|im_end|>",
        "<|im_start|>",
        "<|content_model_end_sampling|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|unused_200054|>",
    )
    if any(marker in payload for marker in reserved):
        raise InvalidSampleError("action text must not contain action delimiters")
    scales = [weight * block_multiplier("action", b.weight, overrides) for b in blocks]

    def segment(text, kind, scale):
        return Segment(
            text,
            None,
            kind,
            "assistant",
            generation,
            TokenClass.DECODED,
            index,
            scale,
            has_target=kind is SegKind.ACTION,
        )

    if header:
        yield segment(header, SegKind.CONTENT, scales[0])
    for j, (block, scale) in enumerate(zip(blocks, scales, strict=True)):
        text = (protocol.opening if j == 0 else "") + block.text
        if j == len(blocks) - 1:
            text += protocol.closing
        yield segment(text, SegKind.ACTION, scale)
    if protocol.native_end:
        yield segment(protocol.native_end, SegKind.STOP_MARKER, scales[-1])
