"""Opt-in independent FP64 DSpark loss readback for one real training step."""

from math import fsum, isfinite

import torch
import torch.distributed as dist

_MAX_LOGIT_ELEMENTS = 1 << 20


class DraftLossReference:
    """Collect local observations without a collective on the training path."""

    def __init__(self, max_logit_elements=_MAX_LOGIT_ELEMENTS):
        if type(max_logit_elements) is not int or max_logit_elements < 1:
            raise ValueError("max_logit_elements must be a positive integer")
        self._limit = max_logit_elements
        self._sums = None
        self._counts = None
        self._error = None
        self._finished = False
        self._calls = 0

    def observe(self, logits, targets):
        if self._error is None:
            try:
                self._observe(logits, targets)
            except (RuntimeError, ValueError, IndexError) as exc:
                # Report the error once all ranks have left the training step.
                self._error = f"draft loss capture failed: {exc}"

    @torch.no_grad()
    def _observe(self, logits, targets):
        if self._finished:
            raise RuntimeError("the draft loss reference has already been finished")
        logits = logits.detach()
        valid, tokens = targets.valid_mask.detach(), targets.token_ids.detach()
        if (
            valid.ndim < 1
            or valid.dtype != torch.bool
            or logits.shape[:-1] != valid.shape
            or tokens.shape != valid.shape
            or tokens.device != logits.device
            or valid.device != logits.device
            or not 0 < logits.shape[-1] <= self._limit
        ):
            raise ValueError("invalid masked draft logits or vocabulary exceeds the FP64 capture limit")
        depths, vocab = valid.shape[-1], logits.shape[-1]
        if self._sums is None:
            self._sums = torch.zeros(depths, dtype=torch.float64, device=logits.device)
            self._counts = [0] * depths
        if self._sums.shape != (depths,) or self._sums.device != logits.device:
            raise ValueError("draft capture changed depth or device within an update")
        chunk_rows = self._limit // vocab
        for depth in range(depths):
            # The leading grid may be strided. Select only the valid rows of
            # this depth and limit the temporary FP64 vocabulary matrix.
            depth_valid = valid[..., depth]
            if depth_valid.ndim:
                coords = depth_valid.nonzero(as_tuple=True)
                n = coords[0].numel()
                for start in range(0, n, chunk_rows):
                    selection = tuple(axis[start : start + chunk_rows] for axis in coords)
                    self._accumulate(depth, logits[..., depth, :][selection], tokens[..., depth][selection])
            else:
                n = int(depth_valid)
                if n:
                    self._accumulate(depth, logits[depth].unsqueeze(0), tokens[depth].unsqueeze(0))
            self._counts[depth] += n
        self._calls += 1

    def _accumulate(self, depth, rows, tokens):
        fp64 = rows.to(torch.float64)
        target = fp64.gather(-1, tokens.long().unsqueeze(-1)).squeeze(-1)
        self._sums[depth] += (torch.logsumexp(fp64, dim=-1) - target).sum()

    @torch.no_grad()
    def finish(self, *, depths=7, scale=0.3, device):
        """Reduce actual counts and FP64 sums once, after training has returned."""
        if self._finished:
            raise RuntimeError("the draft loss reference has already been finished")
        if type(depths) is not int or depths < 1 or type(scale) not in (int, float) or not isfinite(scale) or scale < 0:
            raise ValueError("reference requires a positive depth count and finite nonnegative scale")
        self._finished = True
        if self._counts is not None and depths != len(self._counts):
            self._error = "captured draft depth differs from the configured depth"
        counts = self._counts if self._error is None and self._counts is not None else [0] * depths
        size = dist.get_world_size() if dist.is_initialized() else 1
        integers = torch.tensor(
            [*counts, int(not any(counts)), self._calls, int(self._error is not None)],
            dtype=torch.int64,
            device=device,
        )
        if size > 1:
            dist.all_reduce(integers, op=dist.ReduceOp.SUM)
        *counts, empty_ranks, calls, errors = integers.tolist()
        if errors:
            raise ValueError(self._error or "another rank could not capture the reference draft loss")
        sums = (
            self._sums.to(device) if self._sums is not None else torch.zeros(depths, dtype=torch.float64, device=device)
        )
        if size > 1:
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        values = sums.tolist()
        if not all(isfinite(value) for value in values):
            raise ValueError("non-finite independent draft loss")
        loss = scale * fsum(value / count for value, count in zip(values, counts, strict=True) if count) / depths
        return {
            "loss": loss if any(counts) else None,
            "counts": counts,
            "sums": values,
            "empty_ranks": empty_ranks,
            "ranks": size,
            "captured_calls": calls,
        }
