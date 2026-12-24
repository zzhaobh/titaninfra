"""Detached importance-weighted objectives for TorchTitan 0.5.0's Loss API."""

import math
from abc import abstractmethod
from dataclasses import dataclass

import torch
from torchtitan.components.loss import Loss, compute_logprobs
from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.rl.trainer.losses.dapo import _MAX_LOG_RATIO, _normalize

from titaninfra.rl.token_counts import single_objective_count


class _WeightedLoss(Loss[torch.Tensor]):
    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        global_vocab_size: int | None = None
        collect_metrics: bool = True

    def __init__(self, config: Config):
        self.global_vocab_size = config.global_vocab_size
        self.config = config

    @abstractmethod
    def _weights(self, ratio, policy, behavior, advantages):
        """Return one coefficient per token and only the requested diagnostics."""

    @local_compile("loss", batch_invariant=False)
    def __call__(
        self, logits, labels, global_loss_token_counts=None, *, generator_logprobs, temperature, advantages, loss_mask
    ):
        if global_loss_token_counts is not None:
            single_objective_count(global_loss_token_counts)
        collect = self.config.collect_metrics
        result = compute_logprobs(
            logits,
            labels,
            temperature=temperature,
            global_vocab_size=self.global_vocab_size,
            vocab_parallel_group=spmd_mesh_group("tp"),
            return_entropy=collect,
        )
        policy, entropy = result if collect else (result, None)
        # The policy score alone carries gradients. Excluded tokens also stay
        # out of the diagnostics, including the maximum over the local shard.
        with torch.no_grad():
            valid = loss_mask & generator_logprobs.isfinite()
            behavior = torch.where(valid, generator_logprobs, policy)
            delta = policy - behavior
            ratio = delta.clamp(-_MAX_LOG_RATIO, _MAX_LOG_RATIO).exp()
            weight, metrics = self._weights(ratio, policy, behavior, advantages)
            if collect:
                metrics.update(
                    {
                        "loss/ratio_mean": ratio,
                        "bit_wise/logprob_diff/mean": delta.float(),
                        "bit_wise/ratio_tokens_different/mean": delta.abs() > 1e-6,
                        "trainer/entropy/mean": entropy,
                    }
                )
                metrics = {
                    key: _normalize(value.float().masked_fill(~valid, 0).sum(), global_loss_token_counts)
                    for key, value in metrics.items()
                }
                metrics["bit_wise/logprob_diff/max"] = delta.abs().max()

        # Dropped tokens have weight zero but still count towards the global
        # denominator. Chunked losses share this denominator across calls.
        terms = (-advantages * weight * policy).masked_fill(~valid, 0)
        loss = _normalize(terms.sum(), global_loss_token_counts)
        metrics["loss/mean"] = loss.detach()
        return loss, metrics


class CISPOLoss(_WeightedLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(_WeightedLoss.Config):
        max_ratio: float = 2.0

        def __post_init__(self):
            if not self.max_ratio >= 1:
                raise ValueError("max_ratio must be at least one")

    def _weights(self, ratio, policy, behavior, advantages):
        cap = self.config.max_ratio
        stats = {"loss/ratio_truncated_frac": ratio > cap} if self.config.collect_metrics else {}
        return ratio.clamp_max(cap), stats

    def log_token_weight(self, log_ratio, advantages, trainer_logprobs):
        return log_ratio.clamp(-_MAX_LOG_RATIO, min(_MAX_LOG_RATIO, math.log(self.config.max_ratio)))


class IcePopLoss(_WeightedLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(_WeightedLoss.Config):
        ratio_mask_low: float = 0.5
        ratio_mask_high: float = 5.0

        def __post_init__(self):
            if not 0 < self.ratio_mask_low <= 1 <= self.ratio_mask_high:
                raise ValueError("the positive ratio band must contain one")

    def _weights(self, ratio, policy, behavior, advantages):
        outside = (ratio < self.config.ratio_mask_low) | (ratio > self.config.ratio_mask_high)
        stats = {"loss/ratio_masked_frac": outside} if self.config.collect_metrics else {}
        return ratio.masked_fill(outside, 0), stats

    def log_token_weight(self, log_ratio, advantages, trainer_logprobs):
        outside = (log_ratio < math.log(self.config.ratio_mask_low)) | (
            log_ratio > math.log(self.config.ratio_mask_high)
        )
        return log_ratio.masked_fill(outside, -torch.inf)


class DPPOLoss(CISPOLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(CISPOLoss.Config):
        max_ratio: float = 5.0
        divergence_threshold: float = 0.2

        def __post_init__(self):
            CISPOLoss.Config.__post_init__(self)
            if not self.divergence_threshold > 0:
                raise ValueError("divergence_threshold must be positive")

    def _outside_region(self, policy, behavior, advantages):
        directed_move = (policy.exp() - behavior.exp()) * advantages.sign()
        return directed_move > self.config.divergence_threshold

    def _weights(self, ratio, policy, behavior, advantages):
        dropped = self._outside_region(policy, behavior, advantages)
        cap = self.config.max_ratio
        stats = {}
        if self.config.collect_metrics:
            stats["loss/trust_region_dropped_frac"] = dropped
            stats["loss/ratio_truncated_frac"] = (ratio > cap) & ~dropped
        return ratio.clamp_max(cap).masked_fill(dropped, 0), stats

    def log_token_weight(self, log_ratio, advantages, trainer_logprobs):
        weight = super().log_token_weight(log_ratio, advantages, trainer_logprobs)
        dropped = self._outside_region(trainer_logprobs, trainer_logprobs - log_ratio, advantages)
        return weight.masked_fill(dropped, -torch.inf)
