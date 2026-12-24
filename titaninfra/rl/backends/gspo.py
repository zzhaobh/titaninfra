"""TorchTitan loss and engine mixin for sequence-level GSPO clipping."""

from dataclasses import dataclass
from typing import Literal

import torch
from torchtitan.components.loss import Loss, compute_logprobs
from torchtitan.distributed.spmd_types import spmd_mesh_group

from titaninfra.rl.token_counts import single_objective_count

__all__ = ["GSPOLoss", "GSPOPositionMixin"]


class GSPOPositionMixin:
    """Expose the batcher's document resets to the non-sharded loss."""

    def forward_backward(self, *, microbatch_groups, **kwargs):
        count = 0
        for (mb,) in microbatch_groups:
            active = mb.loss_mask & torch.isfinite(mb.generator_logprobs)
            ids = (mb.positions == 0).cumsum(0)
            count += ids[active].unique_consecutive().numel()
        self._global_sequences = torch.tensor(count, device=self.device)
        context = self.parallelism_context
        if context.dp_enabled:
            mesh = context.get_optional_mesh("dp")
            if mesh is not None and mesh.size() > 1:
                torch.distributed.all_reduce(self._global_sequences, group=mesh.get_group())
        return super().forward_backward(microbatch_groups=microbatch_groups, **kwargs)

    def _preprocess_microbatch_group(self, microbatch_group, **kwargs):
        inputs, labels, model_kwargs, loss_kwargs = super()._preprocess_microbatch_group(
            microbatch_group, **kwargs
        )
        (microbatch,) = microbatch_group
        positions = microbatch.positions.to(labels.device, non_blocking=True)
        return inputs, labels, model_kwargs, {
            **loss_kwargs, "positions": positions, "global_sequences": self._global_sequences,
        }


class GSPOLoss(Loss[torch.Tensor]):
    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        clip_eps: float
        global_vocab_size: int
        reduction: Literal["sequence_mean", "token_mean"]
        collect_metrics: bool = True

    def __init__(self, config: Config):
        self.config = config
        self.global_vocab_size = config.global_vocab_size

    def __call__(
        self, logits, labels, global_loss_token_counts=None, *, generator_logprobs,
        temperature, advantages, loss_mask, positions, global_sequences,
    ):
        collect = self.config.collect_metrics
        result = compute_logprobs(
            logits,
            labels,
            vocab_parallel_group=spmd_mesh_group("tp"),
            return_entropy=collect,
            global_vocab_size=self.global_vocab_size,
            temperature=temperature,
        )
        logprobs, entropy = result if collect else (result, None)
        mask = loss_mask & torch.isfinite(generator_logprobs)
        delta = torch.where(mask, logprobs - generator_logprobs, 0.0)
        # Use a fixed-size buffer: empty slots include pad-only documents and ranks.
        ids = (positions == 0).long().cumsum(0) - 1
        lengths = torch.zeros_like(delta).scatter_add_(0, ids, mask.float())
        sums = torch.zeros_like(delta).scatter_add_(0, ids, delta)
        counts = lengths.clamp_min(1)
        ratio = (sums / counts).exp()
        eps = self.config.clip_eps
        clipped = ratio.clamp(1 - eps, 1 + eps)
        scores = torch.zeros_like(delta).scatter_add_(0, ids, torch.where(mask, advantages, 0.0))
        if global_loss_token_counts is not None:
            global_loss_token_counts = single_objective_count(global_loss_token_counts)
        sequence_mean = self.config.reduction == "sequence_mean"
        if collect or not sequence_mean:
            token_count = (mask.sum() if global_loss_token_counts is None else global_loss_token_counts).clamp_min(1)
        if sequence_mean:
            weights = (lengths > 0).float() / global_sequences.clamp_min(1)
        else:
            weights = lengths / token_count
        advantage = scores / counts
        loss = -(torch.minimum(ratio * advantage, clipped * advantage) * weights).sum()
        if not collect:
            return loss, {"loss/mean": loss.detach()}
        with torch.no_grad():
            metrics = {
                "loss/mean": loss.detach(),
                "loss/ratio_mean": (ratio * weights).sum(),
                "loss/ratio_clipped_frac": ((ratio != clipped) * weights).sum(),
                "bit_wise/logprob_diff/mean": delta.sum() / token_count,
                "bit_wise/logprob_diff/max": delta.abs().max(),
                "bit_wise/ratio_tokens_different/mean": (delta.abs() > 1e-6).sum() / token_count,
                "trainer/entropy/mean": (entropy * mask).sum() / token_count,
            }
        return loss, metrics
