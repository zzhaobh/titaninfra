"""Actor-critic loss: the existing clipped policy loss plus a value loss.

``ActorCriticLossWrapper`` nests the EXISTING clipped policy loss (a
``GRPOLoss``/``DAPOLoss`` config — reused unmodified, never reimplemented) and
adds the masked, optionally clipped value loss of the actor-critic PPO arm
(``PPOConfig(advantage_estimator="gae")`` with a ``CriticConfig``). The value
loss is the squared error against the GAE returns over the SAME effective
tokens as the policy loss (``loss_mask & isfinite(generator_logprobs)``) with
the SAME token-mean denominator (``global_loss_token_counts``; ``None`` keeps
the raw masked sum, mirroring the upstream policy loss):

    unclipped:  (values - returns)^2
    clipped:    max((values - returns)^2,
                    (old_values + clamp(values - old_values, +/- eps) - returns)^2)

With ``value_clip_eps`` the per-token ``max`` picks the pessimistic branch
(PPO value clipping); positions outside the effective mask (prompt/user/env/
padding) contribute exactly zero loss and zero gradient — the value
prediction is replaced by its target there before any arithmetic, so a
non-finite padded value can never leak into the loss or the gradient.

The contract is loud where the policy loss is silent by design: value tensors
misaligned with ``loss_mask``, non-finite ``returns``/``old_values`` anywhere,
or non-finite ``values`` on an effective token raise ``ValueError`` before any
backward (non-finite generator logprobs stay the upstream drop-token case).
Metrics add ``value_loss/mean`` — and ``value_loss/clip_frac`` when clipping —
on top of the untouched policy metrics, pre-normalized for SUM reduction
across DP ranks like the upstream ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torchtitan.components.loss import Loss

from titaninfra.rl.token_counts import single_objective_count

__all__ = ["ActorCriticLossWrapper"]


def _token_mean(value: torch.Tensor, global_loss_token_counts: torch.Tensor | None) -> torch.Tensor:
    """The upstream RL token-mean: a masked sum over the global loss-token count.

    Mirrors ``torchtitan.rl.trainer.losses.dapo._normalize`` so the value term
    shares the policy term's denominator exactly (``None`` keeps the sum).
    """
    if global_loss_token_counts is None:
        return value
    counts = single_objective_count(global_loss_token_counts)
    # A device tensor is required because the count is a mutable CUDA graph
    # input; multiplication preserves the established scalar-division rounding.
    return value * counts.clamp_min(1).reciprocal()


def _require_positive_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")


class ActorCriticLossWrapper(Loss[torch.Tensor]):
    """Policy loss (reused) + masked/clipped token-mean value loss."""

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        policy_loss: Loss.Config
        """The existing clipped policy loss (e.g. ``GRPOLoss.Config``)."""

        value_coef: float
        """Positive weight of the value loss in the total loss."""

        value_clip_eps: float | None = None
        """Optional PPO value-clip range around the behavior values; ``None``
        keeps the unclipped squared error."""

        def __post_init__(self) -> None:
            # Explicit base call: zero-argument super() fails in slots=True dataclasses.
            Loss.Config.__post_init__(self)
            if not isinstance(self.policy_loss, Loss.Config):
                raise ValueError(
                    "policy_loss must be a torchtitan Loss.Config (the existing "
                    f"clipped policy loss), got {type(self.policy_loss).__name__}"
                )
            _require_positive_finite("value_coef", self.value_coef)
            if self.value_clip_eps is not None:
                _require_positive_finite("value_clip_eps", self.value_clip_eps)

    def __init__(self, config: Config) -> None:
        self._policy_loss = config.policy_loss.build()
        self._value_coef = config.value_coef
        self._value_clip_eps = config.value_clip_eps

    def __call__(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        *,
        generator_logprobs: torch.Tensor,
        temperature: torch.Tensor,
        advantages: torch.Tensor,
        loss_mask: torch.Tensor,
        values: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute ``policy_loss + value_coef * value_loss`` and the metrics.

        ``values`` are the current value-head predictions (gradient carriers);
        ``returns``/``old_values`` are the packed GAE targets/behavior values
        (constants). All three align one entry per packed token with
        ``loss_mask``; misalignment or non-finite data raises ``ValueError``
        before the policy loss runs.
        """
        for name, tensor in (("values", values), ("returns", returns), ("old_values", old_values)):
            if tensor.shape != loss_mask.shape:
                raise ValueError(
                    f"{name} must align with loss_mask one entry per packed token, "
                    f"got shape {tuple(tensor.shape)} vs {tuple(loss_mask.shape)}"
                )
        for name, tensor in (("returns", returns), ("old_values", old_values)):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(
                    f"{name} must be finite at every packed position, got non-finite entries"
                )
        effective_mask = loss_mask & torch.isfinite(generator_logprobs)
        num_non_finite_values = int((~torch.isfinite(values[effective_mask])).sum())
        if num_non_finite_values:
            raise ValueError(
                f"values must be finite on every effective loss token, got "
                f"{num_non_finite_values} non-finite value predictions"
            )

        if global_loss_token_counts is not None:
            single_objective_count(global_loss_token_counts)
        policy_loss, policy_metrics = self._policy_loss(
            logits,
            labels,
            global_loss_token_counts,
            generator_logprobs=generator_logprobs,
            temperature=temperature,
            advantages=advantages,
            loss_mask=loss_mask,
        )

        # Neutral fill at masked positions: the prediction is replaced by its
        # target there, so masked rows contribute exactly zero loss and zero
        # gradient and a non-finite padded value never enters the arithmetic.
        safe_values = torch.where(effective_mask, values, returns)
        squared_error = (safe_values - returns) ** 2
        metrics = dict(policy_metrics)
        if self._value_clip_eps is not None:
            eps = self._value_clip_eps
            clipped_values = old_values + torch.clamp(safe_values - old_values, -eps, eps)
            clipped_error = (clipped_values - returns) ** 2
            token_value_loss = torch.maximum(squared_error, clipped_error)
            clip_taken = (clipped_error > squared_error) & effective_mask
            metrics["value_loss/clip_frac"] = _token_mean(
                clip_taken.float().sum(), global_loss_token_counts
            ).detach()
        else:
            token_value_loss = squared_error
        masked_value_loss = torch.where(
            effective_mask, token_value_loss, torch.zeros_like(token_value_loss)
        )
        value_loss = _token_mean(masked_value_loss.sum(), global_loss_token_counts)
        metrics["value_loss/mean"] = value_loss.detach()
        return policy_loss + self._value_coef * value_loss, metrics
