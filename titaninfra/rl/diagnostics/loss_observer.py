"""Composable per-token logprob ULP observer over the trainer loss.

:class:`LogprobULPObserver` wraps the trainer's ``engine.loss_fn`` (the
upstream DAPO/GRPO loss object) without copying the loss, monkeypatching
globals, or running a second model forward. On every call it:

1. forwards to the inner loss and returns the original ``(loss, metrics)``
   objects verbatim — training semantics are untouched;
2. under ``torch.no_grad()``, scores those logits with the same TP group,
   global vocabulary and temperature as the upstream DAPO loss. The
   observer skips entropy because it consumes only log probabilities.
3. stashes a detached ``(trainer_logprobs, generator_logprobs, mask)`` triple,
   where the effective mask is ``loss_mask & isfinite(generator_logprobs)``
   in observation-only mode. Parity checks the original loss mask so
   nonfinite behavior values fail the gate.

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

from dataclasses import replace
from typing import Any

import torch

from titaninfra.rl.diagnostics.logprob_ulp import logprob_ulp_metrics
from titaninfra.rl.diagnostics.response_origin import PackedResponseSpan

__all__ = ["LogprobULPObserver"]

_REQUIRED_INPUTS = ("generator_logprobs", "temperature", "loss_mask")
_DTYPE_FIELDS = ("logits", "temperature", "generator_logprobs", "trainer_logprobs")
_ChunkDtypes = tuple[torch.dtype, torch.dtype, torch.dtype, torch.dtype]


class LogprobULPObserver:
    """Wrap a trainer loss_fn and stash per-token logprob observations.

    Args:
        inner: the original ``engine.loss_fn`` (upstream ``Loss`` object). Its
            ``global_vocab_size`` attribute feeds the vocab-parallel
            ``compute_logprobs`` call, mirroring the upstream DAPO loss.
    """

    def __init__(self, inner: Any, *, parity: Any = None) -> None:
        self._inner = inner
        self.parity = parity if parity is not None and parity.mode != "off" else None
        self._pending: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._starts: list[torch.Tensor] | None = None
        self._skip_reason: str | None = None
        self._drain_count = 0
        self.reset()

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

    @property
    def observed_dtypes(self) -> dict[str, tuple[str, ...]] | None:
        """Distinct dtypes across all loss calls in the last nonempty local drain.

        Reports the live loss denominator and the observer's recomputed scores.
        A reset, new call, failed drain or no eligible local actions leaves no receipt.
        """
        if not self._drained_dtypes:
            return None
        return {
            name: tuple(sorted({str(dtype).removeprefix("torch.") for dtype in column}))
            for name, column in zip(_DTYPE_FIELDS, zip(*self._drained_dtypes, strict=True), strict=True)
        }

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        **loss_inputs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self._drained_dtypes = None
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

        if self._batches is not None:
            if self._mb_cursor >= len(self._batches):
                raise ValueError("extra loss chunk after all microbatches")
            mb, behavior = self._batches[self._mb_cursor]
            end = self._mb_offset + num_tokens
            if end > behavior.numel():
                raise ValueError(
                    f"microbatch {self._mb_cursor}: chunk of {num_tokens} exceeds "
                    f"remaining {behavior.numel() - self._mb_offset} tokens"
                )
            if self.parity:
                # Compare the actual loss call with its packed slice. Report at
                # drain_checked so peers finish backward before joining the vote.
                for field in ("labels", "temperature", "loss_mask", "advantages"):
                    packed = getattr(mb, field)
                    actual = labels if field == "labels" else loss_inputs[field]
                    wanted = packed[self._mb_offset:end].to(actual.device)
                    if not wanted.is_set_to(actual):
                        mismatch = wanted != actual
                        self._input_checks.append((field, self._mb_cursor, self._mb_offset, mismatch))
            # Validate against the live denominator, but measure against the saved behavior.
            live = mb.generator_logprobs
            if live.shape != behavior.shape:
                raise ValueError("misaligned denominator shape after writeback")
            chunk = live[self._mb_offset:end].to(generator_logprobs.device)
            if not chunk.is_set_to(generator_logprobs) and not torch.allclose(
                chunk, generator_logprobs, rtol=0, atol=0, equal_nan=True
            ):
                raise ValueError(
                    f"misaligned generator_logprobs at microbatch {self._mb_cursor}, "
                    f"offset {self._mb_offset}"
                )
            generator_logprobs = behavior[self._mb_offset:end].to(loss_mask.device)
            self._mb_offset = end
            if end == behavior.numel():
                self._mb_cursor += 1
                self._mb_offset = 0

        # Lazy: importing torchtitan here keeps this module (and the service
        # module importing it) free of heavy backends at import time.
        from torchtitan.components.loss import compute_logprobs
        from torchtitan.distributed.spmd_types import spmd_mesh_group

        with torch.no_grad():
            trainer_logprobs = compute_logprobs(
                pred,
                labels,
                vocab_parallel_group=spmd_mesh_group("tp"),
                return_entropy=False,
                global_vocab_size=self._inner.global_vocab_size,
                temperature=temperature,
            )
        effective_mask = loss_mask if self.parity else loss_mask & torch.isfinite(generator_logprobs)
        import os

        if folder := os.getenv('TITANINFRA_LOGPROB_DUMP'):
            import json
            from pathlib import Path

            rank = torch.distributed.get_rank()
            rows = list(zip(labels.tolist(), trainer_logprobs.tolist(), generator_logprobs.tolist(),
                            effective_mask.tolist(), strict=True))
            with (Path(folder) / f'rank-{rank}.jsonl').open('a') as stream:
                print(json.dumps(rows), file=stream)
        # TIS may have rebound the local generator_logprobs to the saved behavior.
        self._chunk_dtypes.append(
            (pred.dtype, temperature.dtype, loss_inputs["generator_logprobs"].dtype, trainer_logprobs.dtype)
        )
        self._pending.append(
            (
                trainer_logprobs.detach(),
                generator_logprobs.detach(),
                effective_mask.detach(),
            )
        )

    def reset(self, *, microbatch_groups: list[list[Any]] | None = None) -> None:
        """Capture behavior before TIS rebinds the loss denominator."""
        self._pending = []
        self._chunk_dtypes: list[_ChunkDtypes] = []
        self._drained_dtypes: list[_ChunkDtypes] | None = None
        self._response_spans: list[PackedResponseSpan] = []
        self._starts = None
        self._skip_reason = None
        self._mb_cursor = self._mb_offset = 0
        self._input_checks: list[tuple[str, int, int, torch.Tensor]] = []
        self._batches: list[tuple[Any, torch.Tensor]] | None = None
        if microbatch_groups is None:
            return
        self._batches = []
        packed_start = 0
        for group in microbatch_groups:
            for mb in group:
                behavior = getattr(mb, "generator_logprobs", None)
                if not isinstance(behavior, torch.Tensor) or behavior.ndim != 1:
                    raise ValueError("expected 1D behavior generator_logprobs before writeback")
                self._batches.append((mb, behavior))
                if self.parity:
                    previous_stop = 0
                    for span in getattr(mb, "response_spans", ()):
                        if not isinstance(span, PackedResponseSpan) or not (
                            previous_stop <= span.start < span.stop <= behavior.numel()
                        ):
                            raise ValueError("response origin lies outside the final packed label layout")
                        self._response_spans.append(
                            replace(span, start=span.start + packed_start, stop=span.stop + packed_start)
                        )
                        previous_stop = span.stop
                    packed_start += behavior.numel()

        starts = []
        for mb, behavior in self._batches:
            positions = getattr(mb, "positions", None)
            if not isinstance(positions, torch.Tensor) or positions.ndim != 1:
                self._skip_reason = "missing_or_invalid_positions"
                return
            if positions.shape != behavior.shape:
                self._skip_reason = "microbatch_length_mismatch"
                return
            start = positions == 0
            padding = getattr(mb, "padding_mask", None)
            if padding is not None:
                if not isinstance(padding, torch.Tensor) or padding.shape != start.shape:
                    self._skip_reason = "invalid_padding_mask"
                    return
                start &= ~padding.to(device=start.device, dtype=torch.bool)
            if not start.numel() or not start[0]:
                self._skip_reason = "missing_initial_boundary"
                return
            starts.append(start)
        self._starts = starts

    def drain(self) -> dict[str, Any]:
        """Reduce all stashed microbatches into one full-step ULP manifest."""
        self._drained_dtypes = None
        if not self._pending:
            raise RuntimeError(
                "LogprobULPObserver.drain called with no observation stashed; "
                "the wrapped loss was never invoked this step, so no logprob "
                "ULP manifest can be produced"
            )
        if self._batches is not None and self._mb_cursor != len(self._batches):
            raise RuntimeError(
                f"unconsumed behavior at microbatch {self._mb_cursor}/{len(self._batches)}, "
                f"offset {self._mb_offset}"
            )
        if self._input_checks:
            failed = torch.stack([mask.any() for _, _, _, mask in self._input_checks]).nonzero()
            if failed.numel():
                name, batch, start, mask = self._input_checks[int(failed[0, 0])]
                offset = start + int(mask.nonzero()[0, 0])
                raise ValueError(f"misaligned {name} at microbatch {batch}, offset {offset}")
        trainer_logprobs = torch.cat([stash[0] for stash in self._pending])
        generator_logprobs = torch.cat([stash[1] for stash in self._pending])
        effective_mask = torch.cat([stash[2] for stash in self._pending])
        ids = None
        reason = self._skip_reason
        if self._starts is not None:
            # Packed boundaries span chunks, including masked prompt starts.
            starts = torch.cat([s.to(effective_mask.device) for s in self._starts])
            ids = starts.cumsum(dim=0, dtype=torch.int64) - 1
        response_spans = self._response_spans
        dtypes = self._chunk_dtypes if len(self._chunk_dtypes) == len(self._pending) else None
        self.reset()
        self._drain_count += 1
        if self.parity:
            from titaninfra.rl.diagnostics.parity import check_parity

            result = check_parity(
                self.parity, trainer_logprobs, generator_logprobs, effective_mask, sequence_ids=ids,
                response_spans=response_spans,
            )
        else:
            result = logprob_ulp_metrics(
                trainer_logprobs, generator_logprobs, effective_mask, sequence_ids=ids
            )
        if reason:
            result["sequence_skip_reason"] = reason
        if result["count"] > 0:
            self._drained_dtypes = dtypes
        return result
