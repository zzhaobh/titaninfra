"""Main CE by input stream. Policy resolution does not import the training runtime."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from torchtitan.observability.metrics import MetricsProcessor

    from titaninfra.config import ModelConfig, StreamConfig, TrainConfig
    from titaninfra.config._execution import Execution


# TorchTitan uses /mean for local chunk summation. Consume this private table
# before global metric processing. Only the committed window owns its denominator.
STREAM_SUMS = "grain/stream_sums/mean"


@dataclass(frozen=True, slots=True)
class StreamLossPolicy:
    """The position of each display ID is its packed token ownership index."""

    ids: tuple[str, ...] = ()
    reason: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.ids)


def stream_loss_skip_reason(
    train: TrainConfig, model: ModelConfig, *, validation: bool = False, execution: Execution | None = None,
) -> str | None:
    """Check the execution path independently of stream count and logging switches."""
    from titaninfra.config._execution import resolve_execution

    if train.receives_rollouts:
        return "RL uses policy losses and rewards"
    if train.use_torchtitan_npu:
        return "train.use_torchtitan_npu=True does not support stream CE counters"
    if model.pp != 1 or model.tp != 1:
        return f"stream CE requires pp=tp=1, got model.pp={model.pp}, model.tp={model.tp}"
    # Grain training consumes detached per-group CE sums for both replay
    # layouts, including the one selected at worker binding for an auto request.
    decision = execution if execution is not None else resolve_execution(train, model)
    if not decision.disable_accelerator_graphs and (not train.uses_grain or validation):
        return f"train.accelerator_graph={train.accelerator_graph!r} selects replay. Set accelerator_graph='off'"
    return None


# Add a loader and split only after matched warm measurements and sink readback.
_AUTO_PATHS: frozenset[tuple[str, bool]] = frozenset()


def resolve_stream_loss(
    streams: Sequence[StreamConfig], train: TrainConfig, model: ModelConfig, *,
    validation: bool = False, execution: Execution | None = None,
) -> StreamLossPolicy:
    """Resolve before constructing loaders. Validation always uses train.val_streams."""
    from titaninfra.config.schedule import resolve_schedule

    metrics = resolve_schedule(train).metrics
    if not metrics.enabled:
        return StreamLossPolicy(reason="scalar reporting disabled")
    if metrics.stream_loss is False:
        return StreamLossPolicy(reason="train.logging.metrics.stream_loss=False")
    selected = train.val_streams if validation else streams
    if not selected:
        return StreamLossPolicy(reason="no validation streams" if validation else "no training streams")
    if metrics.stream_loss is None and len(selected) == 1:
        return StreamLossPolicy(reason="single stream")
    reason = stream_loss_skip_reason(train, model, validation=validation, execution=execution)
    if reason:
        if metrics.stream_loss:
            raise ValueError(f"train.logging.metrics.stream_loss=True is unsupported. {reason}")
        return StreamLossPolicy(reason=reason)
    if metrics.stream_loss is None and (train.data_loading, validation) not in _AUTO_PATHS:
        return StreamLossPolicy(reason="automatic stream reporting pending verification")
    ids = tuple(stream.resolve_stream_id() for stream in selected)
    if len(set(ids)) != len(ids) or any(not s or s.strip() != s or not s.isprintable() for s in ids):
        raise ValueError(f"stream_loss requires unique printable stream_id values without outer spaces, got {ids!r}")
    return StreamLossPolicy(ids)


_active: ContextVar[StreamLossWindow | None] = ContextVar("stream_loss_window", default=None)


def active_stream_window() -> StreamLossWindow | None:
    return _active.get()


def _scatter_stream_sums(sums, stream_ids, per_token, weighted, labels, loss_weights):
    import torch

    if stream_ids is None or stream_ids.shape != labels.shape or stream_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("stream_ids must be integer indices aligned with labels")
    if per_token.shape != labels.shape or weighted.shape != labels.shape:
        raise ValueError("stream_loss requires unreduced CE aligned with labels")
    valid = labels != -100
    if loss_weights is not None:
        if loss_weights.shape != labels.shape:
            raise ValueError("loss_weights must be aligned with labels")
        valid &= loss_weights > 0
    count = sums.shape[1] - 2
    owners = torch.where((stream_ids >= 0) & (stream_ids < count), stream_ids, count + 1)
    # Masked prompts consume inputs. Only owner -1 denotes padding or dummy
    # work, and it must never receive a supervised label.
    excluded = ~valid
    index = torch.where((stream_ids == -1) & excluded, count, owners).long().flatten()
    # Unweighted CE already supplies the same tensor for both sums. Reuse
    # the masked result without inspecting any device values.
    ce = per_token.detach().masked_fill(excluded, 0)
    weighted_ce = ce if weighted is per_token else weighted.detach().masked_fill(excluded, 0)
    values = torch.stack((valid, ce, weighted_ce, torch.ones_like(per_token))).reshape(4, -1)
    sums.scatter_add_(1, index.expand_as(values), values.double())


def stream_sums(
    stream_ids: torch.Tensor,
    per_token: torch.Tensor,
    weighted: torch.Tensor,
    labels: torch.Tensor,
    loss_weights: torch.Tensor | None = None,
    *,
    count: int,
) -> torch.Tensor:
    """Return detached label counts, CE, weighted CE and input counts without touching a window."""
    import torch

    sums = per_token.new_zeros((4, count + 2), dtype=torch.float64)
    _scatter_stream_sums(sums, stream_ids, per_token, weighted, labels, loss_weights)
    return sums


class StreamLossWindow:
    """Stage microbatch statistics locally. Only committed updates enter a report."""

    def __init__(self, ids: tuple[str, ...], *, device: torch.device | str, replay: bool = False):
        import torch

        if not ids or len(set(ids)) != len(ids):
            raise ValueError("stream_loss needs nonempty, distinct stream IDs")
        self.ids = ids
        self.replay = replay
        # Keep separate columns for padding and unexpected owners. Check
        # the latter after reduction so no rank reads per-token data on the host.
        self._pending = torch.zeros((4, len(ids) + 2), device=device, dtype=torch.float64)
        # The last column stores the replicated main normalizer in row zero.
        self._sums = torch.zeros((4, len(ids) + 3), device=device, dtype=torch.float64)
        self._commits = 0
        self._epochs: dict[str, float] = {}

    @contextmanager
    def capture(self) -> Iterator[None]:
        token = _active.set(self)
        try:
            yield
        except BaseException:
            self.discard()
            raise
        finally:
            _active.reset(token)

    def observe(
        self,
        stream_ids: torch.Tensor,
        per_token: torch.Tensor,
        weighted: torch.Tensor,
        labels: torch.Tensor,
        loss_weights: torch.Tensor | None = None,
    ) -> None:
        """Consume only the shifted main CE, before normalization or auxiliary terms."""
        if self.replay:
            raise RuntimeError("stream replay must consume returned sums outside the captured loss")
        _scatter_stream_sums(self._pending, stream_ids, per_token, weighted, labels, loss_weights)

    def add_sums(self, sums: torch.Tensor) -> None:
        """Stage one real result before its producer can reuse the output buffer."""
        import torch

        if (
            not isinstance(sums, torch.Tensor)
            or sums.shape != self._pending.shape
            or sums.dtype != self._pending.dtype
            or sums.device != self._pending.device
        ):
            raise ValueError("stream sums must match the bound stream count, device and float64 counters")
        self._pending.add_(sums.detach())

    def consume_replay(self, loss_metrics: Sequence[Sequence[dict[str, torch.Tensor]]], *, groups: int) -> None:
        """Stage the sole CE result from each real group before the next replay."""
        if not self.replay:
            raise RuntimeError("consume_replay requires a replay stream loss window")
        try:
            if groups < 1 or not isinstance(loss_metrics, Sequence) or len(loss_metrics) != groups:
                raise ValueError(f"stream replay expected {groups} loss metric groups")
            for index, group in enumerate(loss_metrics):
                if not isinstance(group, Sequence) or len(group) != 1 or not isinstance(group[0], dict):
                    raise ValueError(f"stream replay group {index} requires one loss metric dictionary")
                if STREAM_SUMS not in group[0]:
                    raise ValueError(f"stream replay group {index} missing {STREAM_SUMS}")
                self.add_sums(group[0][STREAM_SUMS])
        except BaseException:
            self.discard()
            raise

    def discard(self) -> None:
        self._pending.zero_()

    def commit(
        self, global_normalizer: int | float | torch.Tensor, *, data_epochs: Mapping[str, float] | None = None
    ) -> None:
        """Commit once per successful update on every rank, even if this rank had no tokens."""
        import torch

        try:
            if data_epochs:
                for name, value in data_epochs.items():
                    if name not in self.ids or type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise ValueError(f"invalid committed data epoch {name!r}={value!r}")
            # Accept the caller's scalar before merging staged counts or
            # advancing the last known global cursor for this window.
            if isinstance(global_normalizer, torch.Tensor):
                global_normalizer = global_normalizer.detach().reshape(())
            self._sums[0, -1].add_(global_normalizer)
            self._sums[:, :-1].add_(self._pending)
            if data_epochs:
                self._epochs.update(data_epochs)
            self._commits += 1
        finally:
            # Grain commits outside capture(), including on the replay path.
            self.discard()

    def flush(
        self, *, group: torch.distributed.ProcessGroup | None = None, validation: bool = False
    ) -> dict[str, float]:
        """Reduce over distinct token shards only. None denotes a local loss mesh."""
        import torch.distributed as dist

        if not self._commits:
            return {}
        sums = self._sums
        try:
            if group is not None:
                # The CE denominator was supplied globally to every rank.
                if dist.get_rank(group) != 0:
                    sums[0, -1].zero_()
                dist.all_reduce(sums, group=group)
            return self._report(*sums.tolist(), validation=validation)
        finally:
            # In-place reduction can leave partial or already pooled counts
            # on failure. Never reduce them again or touch the next pending draw.
            self._commits = 0
            self._epochs.clear()
            sums.zero_()

    def _report(self, counts, ce, weighted, inputs, *, validation: bool) -> dict[str, float]:
        if inputs[-2]:
            raise ValueError("stream_ids missing or out of range for a supervised target")
        normalizer = counts[-1]
        total = sum(counts[: len(self.ids)])
        total_inputs = sum(inputs[: len(self.ids)])
        if normalizer > 0 and not total_inputs:
            raise RuntimeError("stream_loss received a positive denominator but no main CE observations")
        metrics: dict[str, float] = {}
        for i, name in enumerate(self.ids):
            n = counts[i]
            if n:
                prefix = "eval_loss_stream" if validation else "loss_stream"
                metrics[f"{prefix}/{name}"] = ce[i] / n
            if validation:
                continue
            metrics[f"tokens_stream/{name}"] = int(n)
            if total:
                metrics[f"ratio_stream/{name}"] = n / total
            if total_inputs:
                metrics[f"input_ratio_stream/{name}"] = inputs[i] / total_inputs
            if name in self._epochs:
                metrics[f"data_epoch_stream/{name}"] = self._epochs[name]
            if normalizer:
                metrics[f"loss_contribution_stream/{name}"] = weighted[i] / normalizer
        return metrics


def emit_stream_metrics(processor: MetricsProcessor, metrics: dict[str, float], step: int) -> None:
    """Publish a final partial window through the ordinary scalar owners after processor.flush()."""
    if metrics:
        for logger in processor.loggers:
            logger.log(metrics, step)
