"""Token collation and target range checks shared by local data backends."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torchtitan.components.data.types import TokenizedTrainingMicrobatch


class _FlatTokenCollator:
    """Flat token collator configuration and behavior."""

    def __init__(self, *, num_tokens_per_microbatch: int, max_context_length: int, pad_id: int) -> None:
        self._size = num_tokens_per_microbatch
        self._max_context_length = max_context_length
        self._pad_id = pad_id

    def __call__(self, batch: list[tuple[dict[str, torch.Tensor], torch.Tensor]]) -> TokenizedTrainingMicrobatch:
        outputs = [b[0] for b in batch]
        labels_list = [b[1] for b in batch]
        has_positions = "positions" in outputs[0]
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
