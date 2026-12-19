"""Build interleaved multimodal Pretrain documents from raw samples.

For each image position, emit vision_start, N image_pad tokens with label -100,
and vision_end before the next text segment. decode_pool preprocesses images in
parallel, while pixel values are concatenated and grid metadata is preserved.

Invariant: N = grid_thw.prod() // merge^2 must agree with the offline estimate
and preprocess_image's internal validation.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from titaninfra.data.packer import MMDoc
from titaninfra.data.schema import InvalidSampleError, sample_identity

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from torchtitan.components.tokenizer import BaseTokenizer

    from titaninfra.data.multimodal.decode_pool import ImageDecodePool


def _resolve_vision_token_ids(tokenizer: BaseTokenizer) -> tuple[int, int, int]:
    """Resolve vision_start/image_pad/vision_end IDs or raise ValueError."""
    vocab = tokenizer.get_vocab()
    if "<|media_pad|>" in vocab:
        return vocab["<|media_start|>"], vocab["<|media_pad|>"], vocab["<|media_end|>"]
    if vocab.get("<|unused_200054|>") == 200054:
        return vocab["<|content_image|>"], 200054, vocab["<|end_message|>"]
    try:
        return (
            vocab["<|vision_start|>"],
            vocab["<|image_pad|>"],
            vocab["<|vision_end|>"],
        )
    except KeyError as e:
        raise ValueError(
            f"tokenizer 词表缺少 vision 特殊 token {e}"
        ) from e


def _grid_to_n_tokens(grid_thw: tuple[int, int, int], spatial_merge_size: int) -> int:
    """Return image_pad token count N = grid_t*h*w // merge^2."""
    grid_t, grid_h, grid_w = grid_thw
    return (grid_t * grid_h * grid_w) // (spatial_merge_size * spatial_merge_size)


def _build_interleaved_doc(
    text_segments: list[str],
    image_positions: list[int],
    decoded: list[tuple[Any, Any]],
    tokenizer: BaseTokenizer,
    vision_ids: tuple[int, int, int],
    *,
    spatial_merge_size: int,
    add_bos_eos: bool,
    image_header: tuple[int, ...] = (),
) -> MMDoc | None:
    """Rebuild one interleaved document as tokens and image tensors.

    Each position p inserts all images assigned to p before text_segments[p].
    Position N means after the final segment. Empty documents return None.
    """
    import torch

    vision_start_id, image_pad_id, vision_end_id = vision_ids
    n_segs = len(text_segments)
    if len(image_positions) != len(decoded) or image_positions != sorted(image_positions) or any(
        not 0 <= p <= n_segs for p in image_positions
    ):
        raise ValueError("image_positions must match decoded images in ascending insertion order")

    tokens: list[tuple[int, int]] = []
    pixel_values_parts: list[Any] = []
    grid_thw_all: list[tuple[int, int, int]] = []

    if add_bos_eos and tokenizer.bos_id is not None:
        tokens.append((tokenizer.bos_id, tokenizer.bos_id))

    img_cursor = 0
    for p in range(n_segs + 1):
        # Emit all images assigned to insertion point p in their original order.
        while img_cursor < len(image_positions) and image_positions[img_cursor] == p:
            pixel_values, grid_thw = decoded[img_cursor]
            grid_tuple = tuple(int(x) for x in grid_thw.tolist())
            n_tokens = _grid_to_n_tokens(grid_tuple, spatial_merge_size)
            if image_pad_id == 200054 and pixel_values.shape != (n_tokens, 40, 40, 3):
                raise ValueError("image patches disagree with grid")
            # Vision markers and image pads never contribute to loss.
            tokens.append((vision_start_id, -100))
            tokens.extend((token, -100) for token in image_header)
            tokens.extend((image_pad_id, -100) for _ in range(n_tokens))
            tokens.append((vision_end_id, -100))
            pixel_values_parts.append(pixel_values)
            grid_thw_all.append(grid_tuple)
            img_cursor += 1

        if p < n_segs:
            seg_tokens = tokenizer.encode(text_segments[p], add_bos=False, add_eos=False)
            if image_pad_id == 200054 and image_pad_id in seg_tokens:
                raise InvalidSampleError("reserved image ID 200054 in text segment")
            tokens.extend((t, t) for t in seg_tokens)

    if add_bos_eos and tokenizer.eos_id is not None:
        tokens.append((tokenizer.eos_id, tokenizer.eos_id))

    if not tokens:
        return None
    if not pixel_values_parts:
        return MMDoc(tokens=tokens, images=(None, []))

    pixel_values_cat = torch.cat(pixel_values_parts, dim=0)
    return MMDoc(tokens=tokens, images=(pixel_values_cat, grid_thw_all))


def _make_multimodal_pretrain_doc_iter(
    streaming_ds,
    tokenizer: BaseTokenizer,
    decode_pool: ImageDecodePool,
    *,
    spatial_merge_size: int = 2,
    add_bos_eos: bool = True,
    seq_len: int | None = None,
) -> Iterator[MMDoc]:
    """Yield multimodal MMDoc values from an ordered sample iterable.

    Every invocation creates a fresh generator and a new decode-pool lifetime,
    allowing the consumer to restart iteration safely.
    """
    vision_ids = _resolve_vision_token_ids(tokenizer)
    if vision_ids[1] == 200054:
        spatial_merge_size = 1

    def _images_of(sample: dict) -> list[bytes]:
        return list(sample.get("images", []) or [])

    excluded = 0
    with decode_pool:
        for sample, decoded in decode_pool.map_docs(iter(streaming_ds), _images_of):
            text_segments = list(sample.get("text_segments", []) or [])
            image_positions = list(sample.get("image_positions", []) or [])
            doc = _build_interleaved_doc(
                text_segments,
                image_positions,
                decoded,
                tokenizer,
                vision_ids,
                spatial_merge_size=spatial_merge_size,
                add_bos_eos=add_bos_eos,
            )
            length = len(doc.tokens) if doc else 0
            if length < 2 or (seq_len is not None and length > seq_len + 1):
                excluded += 1
                logger.warning("id=%s excluded=%d: pretrain length=%d limit=%s grid=%s",
                               sample_identity(sample), excluded, length, seq_len + 1 if seq_len else None,
                               doc.images[1] if doc else [])
                continue
            yield doc
