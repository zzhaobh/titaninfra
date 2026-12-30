"""Token collation and target range checks shared by local data backends."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from titaninfra.config import StreamConfig
from titaninfra.data.packer import PackedSample


def packed_sample_to_item(ps: PackedSample) -> tuple[dict[str, object], torch.Tensor] | None:
    """Convert an unshifted packed sample of length L+1 to (input L, labels L) item."""
    input_ids = list(ps.input_ids[:-1])
    labels = list(ps.labels[1:])
    if not input_ids or len(input_ids) != len(labels):
        return None
    item: dict[str, object] = {"input": torch.tensor(input_ids, dtype=torch.long)}
    if ps.positions is not None:
        pos = list(ps.positions[:-1])
        if len(pos) == len(input_ids):
            item["positions"] = torch.tensor(pos, dtype=torch.long)
    if ps.loss_weights is not None:
        weights = list(ps.loss_weights[1:])
        if len(weights) == len(input_ids):
            item["loss_weights"] = torch.tensor(weights, dtype=torch.float32)
    if ps.pixel_values is not None:
        item["pixel_values"] = ps.pixel_values
        item["grid_thw"] = ps.grid_thw
    return item, torch.tensor(labels, dtype=torch.long)


def validate_stream_loss_ids(streams: list[StreamConfig], ids: tuple[str, ...]) -> None:
    if ids and (len(set(ids)) != len(ids) or ids != tuple(s.resolve_stream_id() for s in streams)):
        raise ValueError("stream_loss_ids must match unique resolved stream IDs in loader order")


def attach_stream_ids(batch: TokenizedTrainingMicrobatch, rows: Iterable[tuple[int, int]]) -> None:
    """Expand (source index, shifted row length) after packing, before token sharding."""
    ids = torch.empty_like(batch.labels, dtype=torch.int32)
    start = 0
    for index, length in rows:
        end = start + length
        if length < 0 or end > ids.numel():
            raise ValueError("stream row exceeds collated token axis")
        ids[start:end].fill_(index)
        start = end
    ids[start:].fill_(-1)
    ids.masked_fill_(batch.padding_mask, -1)
    batch.model_kwargs.setdefault("loss_kwargs", {})["stream_ids"] = ids


def attach_mtp_target_mask(
    batch: TokenizedTrainingMicrobatch, row_tails: list[tuple[int, int]]
) -> None:
    """Preserve document membership of each shifted label without changing main CE.

    Rows were shifted independently before flattening. At each row's last
    input, the target position is no longer visible in the input positions.
    The loader supplies (flat input index, original target position) there.
    """
    positions = batch.positions
    mask = torch.zeros_like(batch.padding_mask)
    mask[:-1] = ~batch.padding_mask[1:] & positions[1:].eq(positions[:-1] + 1)
    for index, target_position in row_tails:
        if not 0 <= index < mask.numel() or batch.padding_mask[index] or target_position < 0:
            raise ValueError("Invalid last MTP target position")
        mask[index] = positions[index] + 1 == target_position
    mask &= ~batch.padding_mask
    batch.model_kwargs.setdefault("loss_kwargs", {})["mtp_target_mask"] = mask


class _FlatTokenCollator:
    """Flat token collator configuration and behavior."""

    def __init__(self, *, num_tokens_per_microbatch: int, max_context_length: int, pad_id: int) -> None:
        self._size = num_tokens_per_microbatch
        self._max_context_length = max_context_length
        self._pad_id = pad_id

    def __call__(self, batch: list[tuple[dict[str, torch.Tensor], torch.Tensor]]) -> TokenizedTrainingMicrobatch:
        outputs = [b[0] for b in batch]
        labels_list = [b[1] for b in batch]
        has_positions = bool(outputs) and "positions" in outputs[0]
        has_weights = any("loss_weights" in o for o in outputs)

        num_tokens = sum(len(o["input"]) for o in outputs)
        if num_tokens > self._size:
            raise ValueError(
                f"batch 的总 token 数 {num_tokens} 超过配置的 "
                f"num_tokens_per_microbatch={self._size}（每条样本理应已被 "
                "packer pad 到 seq_len，总数应恰好等于 "
                "local_batch_size * seq_len；请检查 batch_size/seq_len 配置）"
            )

        size = self._size
        input_ids = torch.full((size,), self._pad_id, dtype=torch.int64)
        labels = torch.full((size,), -100, dtype=torch.int64)
        positions = torch.full((size,), -1, dtype=torch.int64)
        loss_weights = torch.zeros((size,), dtype=torch.float32) if has_weights else None

        # On the final global wave a rank can have no real rows.
        if outputs:
            torch.cat([o["input"] for o in outputs], out=input_ids[:num_tokens])
            torch.cat(labels_list, out=labels[:num_tokens])
        if has_positions:
            torch.cat([o["positions"] for o in outputs], out=positions[:num_tokens])
        else:
            offset = 0
            for o in outputs:
                n = len(o["input"])
                positions[offset : offset + n] = torch.arange(n)
                offset += n
        if has_weights:
            torch.cat(
                [o["loss_weights"] if "loss_weights" in o else (target != -100).float() for o, target in batch],
                out=loss_weights[:num_tokens],
            )

        pad_len = size - num_tokens
        if pad_len:
            positions[num_tokens:] = torch.arange(pad_len) % self._max_context_length

        padding_mask = positions == -1
        if pad_len:
            padding_mask[num_tokens:] = True

        loss_token_counts = (labels != -100).sum()
        routing_token_counts = torch.stack([(~padding_mask).sum()])

        model_kwargs: dict[str, Any] = {}
        if has_weights:
            model_kwargs["loss_kwargs"] = {"loss_weights": loss_weights}

        return TokenizedTrainingMicrobatch(
            input=input_ids,
            labels=labels,
            positions=positions,
            padding_mask=padding_mask,
            loss_token_counts=loss_token_counts,
            routing_token_counts=routing_token_counts,
            model_kwargs=model_kwargs,
        )


@dataclass(frozen=True)
class _CheckedCollator:
    collate: Callable
    vocab_size: int

    def __call__(self, batch) -> TokenizedTrainingMicrobatch:
        result = self.collate(batch)
        labels = result.labels
        invalid = (labels != -100) & ((labels < 0) | (labels >= self.vocab_size))
        if invalid.any():
            index = invalid.nonzero()[0].item()
            raise ValueError(f"target {labels[index].item()} at token {index} outside [0, {self.vocab_size})")
        return result
