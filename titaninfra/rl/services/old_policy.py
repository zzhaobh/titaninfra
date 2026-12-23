"""Frozen old-policy scoring and rank-local packed TIS write-back."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

import torch
from torch import Tensor
from torchtitan.components.loss import compute_logprobs

from titaninfra.rl.config import TISConfig
from titaninfra.rl.expert_replay.engine import replay_microbatch
from titaninfra.rl.services.correction import (
    apply_correction_to_advantages,
    compute_geometric_sequence_mask,
    compute_token_tis_weights,
    ess_fraction,
    token_tis_keep,
)
from titaninfra.rl.services.trainer import TrainerStateError
from titaninfra.rl.token_counts import single_objective_count


def _validate(old: Tensor, mb: Any) -> None:
    if not isinstance(old, Tensor) or old.ndim != 1 or old.shape != mb.loss_mask.shape:
        raise TrainerStateError("old logprob shape must match packed [T]")
    if old.dtype != torch.float32 or not torch.isfinite(old).all():
        raise TrainerStateError("old logprobs must be finite fp32")


class OldPolicyMixin:
    @torch.no_grad()
    def forward_old_logprobs(
        self, *, microbatch_groups: list[list[Any]], global_routing_token_counts: Tensor
    ) -> list[list[Tensor]]:
        if not microbatch_groups or any(len(group) != 1 for group in microbatch_groups):
            raise TrainerStateError("non-PP TIS requires one microbatch per group")
        chunks: list[Tensor] = []

        def capture(logits, labels, global_loss_token_counts, **kwargs):
            # Use DAPO's full-vocabulary path at TP=1 without triggering the training observer.
            lp = compute_logprobs(logits, labels, vocab_parallel_group=None, temperature=kwargs.get("temperature"))
            chunks.append(lp)
            return lp.new_zeros(()), {}

        wrapper = self.loss_fn
        inner = wrapper.loss_fn
        tokens, flops = self.ntokens_seen, self._forward_backward_num_flops
        try:
            prepared = self._preprocess_microbatch_groups(
                microbatch_groups, global_routing_token_counts=global_routing_token_counts.to(self.device)
            )
            if len(prepared) != len(microbatch_groups):
                raise TrainerStateError("TIS preprocessing group count mismatch")
            wrapper.loss_fn = capture
            counts = torch.ones(1, dtype=torch.int64, device=self.device)
            result = []
            layers = getattr(self, "_expert_replay_expected_layers", ())
            for group, (inputs, labels, model_kwargs, loss_kwargs) in zip(microbatch_groups, prepared, strict=True):
                chunks.clear()
                with self.parallelism_context.activate_spmd():
                    with replay_microbatch(inputs, model_kwargs, layers) if layers else nullcontext():
                        hidden = self.model_parts[0](inputs, **model_kwargs)
                    wrapper(hidden.detach(), labels, global_loss_token_counts=counts, **loss_kwargs)
                    del hidden
                old = torch.cat(chunks).to(group[0].loss_mask.device)
                _validate(old, group[0])
                result.append([old])
            return result
        finally:
            wrapper.loss_fn = inner
            self.ntokens_seen, self._forward_backward_num_flops = tokens, flops


def _recount(engine: Any, groups: list[list[Any]], batch: Any) -> Any:
    counts = torch.zeros_like(batch.global_loss_token_counts)
    total = single_objective_count(counts)
    for group in groups:
        for mb in group:
            total.add_(single_objective_count(mb.loss_token_counts, "loss_token_counts"))
    context = engine.parallelism_context
    if getattr(context, "dp_enabled", True):
        mesh = context.get_optional_mesh("dp")
        if mesh is not None and mesh.size() > 1:
            counts = counts.to(engine.device)
            torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM, group=mesh.get_group())
            counts = counts.to(batch.global_loss_token_counts.device)
    if counts.item() == 0:
        raise TrainerStateError("TIS retained zero global loss tokens")
    return replace(batch, global_loss_token_counts=counts)


@torch.no_grad()
def run_tis_correction_writeback(
    engine: Any, microbatch_groups: list[list[Any]], batch: Any, config: TISConfig
) -> tuple[Any, dict[str, float | None]]:
    """Rank-local diagnostics use original actions; ESS counts rejected actions as zeros."""
    forward = getattr(engine, "forward_old_logprobs", None)
    if not callable(forward):
        raise TrainerStateError("TIS requires engine.forward_old_logprobs")
    scores = forward(microbatch_groups=microbatch_groups, global_routing_token_counts=batch.global_routing_token_counts)
    if not scores or list(map(len, scores)) != list(map(len, microbatch_groups)):
        raise TrainerStateError("forward_old_logprobs group shape mismatch")
    recount = config.sequence_mask != "none" or config.mask_low is not None
    token_keeps = []
    rejected = sequences = 0
    deltas, weights, effective = [], [], []
    for group, values in zip(microbatch_groups, scores, strict=True):
        for mb, old in zip(group, values, strict=True):
            _validate(old, mb)
            behavior = mb.generator_logprobs
            effective_mask = mb.loss_mask & torch.isfinite(behavior)
            old = old.detach().to(behavior.device)
            w = compute_token_tis_weights(old, behavior, effective_mask, cap=config.cap)
            # Preserve the batcher's exclusions when finite old scores replace behavior.
            mb.loss_mask = effective_mask
            if config.sequence_mask != "none":
                starts = (mb.positions == 0) & ~mb.padding_mask
                keep, stats = compute_geometric_sequence_mask(
                    old,
                    behavior,
                    effective_mask,
                    starts.cumsum(dim=0) - 1,
                    low=config.seq_low,
                    high=config.seq_high,
                    mode=config.sequence_mask,
                )
                rejected += stats["rejected_sequences"]
                sequences += stats["kept_sequences"] + stats["rejected_sequences"]
                mb.loss_mask = effective_mask & keep
            delta = old[effective_mask].double() - behavior[effective_mask].double()
            if config.mask_low is not None and config.mask_high is not None:
                token_keep = token_tis_keep(delta, config.mask_low, config.mask_high)
                token_keeps.append(token_keep)
                keep = torch.zeros_like(effective_mask)
                keep[effective_mask] = token_keep
                mb.loss_mask = mb.loss_mask & keep
                w.masked_fill_(~keep, 0.0)
            if recount:
                mb.loss_token_counts = mb.loss_mask.sum().reshape_as(mb.loss_token_counts).to(mb.loss_token_counts)
            mb.advantages = apply_correction_to_advantages(mb.advantages, w, mb.loss_mask)
            if config.replace_denominator:
                mb.generator_logprobs = old
            deltas.append(delta)
            weights.append(w[effective_mask])
            effective.append(w[mb.loss_mask])
    if recount:
        batch = _recount(engine, microbatch_groups, batch)
    delta = torch.cat(deltas)
    n = delta.numel()
    metrics = {
        "correction/tis_clip_fraction": (delta > math.log(config.cap)).double().mean().item() if n else None,
        "correction/tis_mean_weight": torch.cat(weights).double().mean().item() if n else None,
        "correction/ess_fraction": ess_fraction(torch.cat(effective), n) if n else None,
        "correction/seq_rejected_fraction": rejected / sequences if sequences else 0.0,
        "correction/old_policy_logprob_abs_diff_mean": delta.abs().mean().item() if n else None,
    }
    if config.mask_low is not None:
        metrics["correction/tis_masked_fraction"] = (~torch.cat(token_keeps)).double().mean().item() if n else None
    return batch, metrics
