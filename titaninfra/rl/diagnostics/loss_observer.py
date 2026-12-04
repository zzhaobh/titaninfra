"""Composable per-token logprob ULP observer over the trainer loss.

:class:`LogprobULPObserver` wraps the trainer's ``engine.loss_fn`` (the
upstream DAPO/GRPO loss object) without copying the loss, monkeypatching
globals, or running a second model forward. On every call it:

1. forwards to the inner loss and returns the original ``(loss, metrics)``
   objects verbatim — training semantics are untouched;
2. under ``torch.no_grad()``, recomputes the per-token trainer logprobs from
   the logits the engine already produced, with exactly the upstream DAPO
   arguments (``compute_logprobs`` with ``vocab_parallel_group=
   spmd_mesh_group("tp")``, ``return_entropy=True``,
   ``global_vocab_size=inner.global_vocab_size`` and the batch
   ``temperature``);
3. stashes a detached ``(trainer_logprobs, generator_logprobs, mask)`` triple,
   where the effective mask is ``loss_mask & isfinite(generator_logprobs)``
   (the same token selection the upstream DAPO loss uses).

``drain()`` concatenates every microbatch stashed since the last drain and
runs :func:`titaninfra.rl.diagnostics.logprob_ulp.logprob_ulp_metrics` once, yielding
rank-local full-step exact quantiles — never an average of per-microbatch
quantiles. The trainer service resets the observer before each
``forward_backward`` and drains once per optimizer step before ``optim_step``:
a failed attempt cannot contaminate a later step, and a drain failure
propagates with the policy version un-advanced. All failure modes (no
observation, non-2D logits, shape mismatches, missing loss inputs) are loud.
"""

from __future__ import annotations

from typing import Any

import torch

from titaninfra.rl.diagnostics.logprob_ulp import logprob_ulp_metrics

__all__ = ["LogprobULPObserver"]

_REQUIRED_INPUTS = ("generator_logprobs", "temperature", "loss_mask")


class LogprobULPObserver:
    """Wrap a trainer loss_fn and stash per-token logprob observations.

    Args:
        inner: the original ``engine.loss_fn`` (upstream ``Loss`` object). Its
            ``global_vocab_size`` attribute feeds the vocab-parallel
            ``compute_logprobs`` call, mirroring the upstream DAPO loss.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._pending: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._drain_count = 0

    @property
    def inner(self) -> Any:
        """The wrapped loss object, exposed for composition checks."""
        return self._inner

    @property
    def num_observations(self) -> int:
        """Microbatch observations stashed since the last drain."""
        return len(self._pending)

    @property
    def num_drains(self) -> int:
        """Completed drains since construction (test/ordering probe)."""
        return self._drain_count

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if global_loss_token_counts is None:
            loss, metrics = self._inner(pred, labels, **loss_inputs)
        else:
            loss, metrics = self._inner(
                pred, labels, global_loss_token_counts=global_loss_token_counts, **loss_inputs
            )
        self._observe(pred, labels, loss_inputs)
        return loss, metrics

    def _observe(
        self, pred: torch.Tensor, labels: torch.Tensor, loss_inputs: dict[str, Any]
    ) -> None:
        if not isinstance(pred, torch.Tensor) or pred.ndim != 2:
            shape = tuple(pred.shape) if isinstance(pred, torch.Tensor) else type(pred).__name__
            raise ValueError(
                f"LogprobULPObserver expects 2D logits [T, V], got {shape}; "
                "the observer reuses the loss logits and cannot observe other layouts"
            )
        missing = [name for name in _REQUIRED_INPUTS if name not in loss_inputs]
        if missing:
            raise ValueError(
                "LogprobULPObserver requires loss inputs "
                f"{_REQUIRED_INPUTS}, missing {tuple(missing)}"
            )
        generator_logprobs = loss_inputs["generator_logprobs"]
        temperature = loss_inputs["temperature"]
        loss_mask = loss_inputs["loss_mask"]
        num_tokens = pred.shape[0]
        expected = (num_tokens,)
        for name, tensor in (
            ("labels", labels),
            ("generator_logprobs", generator_logprobs),
            ("temperature", temperature),
            ("loss_mask", loss_mask),
        ):
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected:
                shape = tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__
                raise ValueError(
                    f"LogprobULPObserver expects {name} with shape {expected}, got {shape}"
                )

        # Lazy: importing torchtitan here keeps this module (and the service
        # module importing it) free of heavy backends at import time.
        from torchtitan.components.loss import compute_logprobs
        from torchtitan.distributed.spmd_types import spmd_mesh_group

        with torch.no_grad():
            trainer_logprobs, _entropy = compute_logprobs(
                pred,
                labels,
                vocab_parallel_group=spmd_mesh_group("tp"),
                return_entropy=True,
                global_vocab_size=self._inner.global_vocab_size,
                temperature=temperature,
            )
        effective_mask = loss_mask & torch.isfinite(generator_logprobs)
        self._pending.append(
            (
                trainer_logprobs.detach(),
                generator_logprobs.detach(),
                effective_mask.detach(),
            )
        )

    def reset(self) -> None:
        """Discard observations from an unfinished training attempt."""
        self._pending = []

    def drain(self) -> dict[str, Any]:
        """Reduce all stashed microbatches into one full-step ULP manifest.

        Raises loudly when there is nothing to drain — a step that produced no
        observation must never fabricate a manifest.
        """
        if not self._pending:
            raise RuntimeError(
                "LogprobULPObserver.drain called with no observation stashed; "
                "the wrapped loss was never invoked this step, so no logprob "
                "ULP manifest can be produced"
            )
        trainer_logprobs = torch.cat([stash[0] for stash in self._pending])
        generator_logprobs = torch.cat([stash[1] for stash in self._pending])
        effective_mask = torch.cat([stash[2] for stash in self._pending])
        self._pending = []
        self._drain_count += 1
        return logprob_ulp_metrics(trainer_logprobs, generator_logprobs, effective_mask)
