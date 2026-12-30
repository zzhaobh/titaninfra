"""Non-intrusive MoE expert-load health monitoring.

Router hooks accumulate per-expert token counts. Metrics include coefficient of
variation, min/max utilization, imbalance ratio, sliding-window dead-expert
ratio, per-layer histograms, and optional periodic global reduction.
"""

from __future__ import annotations

import collections
import logging
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
import torch.distributed as dist
from torch import nn

logger = logging.getLogger(__name__)

_DEAD_EXPERT_THRESHOLD_FACTOR = 0.1


def _resolve_tokens_buffer(moe) -> torch.Tensor:
    """The pinned router owns the buffer. Older MoE blocks stored it directly."""
    current = getattr(getattr(moe, "router", None), "tokens_per_expert_E", None)
    if current is not None:
        return current
    buf = getattr(moe, "tokens_per_expert_E", None)
    if buf is None:
        buf = moe.tokens_per_expert
    return buf


@dataclass(slots=True)
class LayerLoadMetrics:
    expert_load_cv: float
    expert_util_min: float
    expert_util_max: float
    imbalance_ratio: float
    dead_expert_ratio: float

    def to_dict(self, prefix: str) -> dict[str, float]:
        return {
            f"{prefix}/expert_load_cv": self.expert_load_cv,
            f"{prefix}/expert_util_min": self.expert_util_min,
            f"{prefix}/expert_util_max": self.expert_util_max,
            f"{prefix}/imbalance_ratio": self.imbalance_ratio,
            f"{prefix}/dead_expert_ratio": self.dead_expert_ratio,
        }


def _compute_layer_load_metrics(
    all_counts: list[torch.Tensor],
    num_experts: int,
    dead_threshold_factor: float = _DEAD_EXPERT_THRESHOLD_FACTOR,
) -> LayerLoadMetrics | None:
    """Compute aggregate health metrics from per-layer token counts.

    Return None when no layer contains tokens.
    """
    layer_cvs: list[float] = []
    layer_util_mins: list[float] = []
    layer_util_maxs: list[float] = []
    layer_imbalance: list[float] = []

    for layer_counts in all_counts:
        layer_mean = layer_counts.mean()
        if layer_mean <= 0:
            continue
        layer_cvs.append((layer_counts.std() / layer_mean).item())
        layer_util_mins.append((layer_counts.min() / layer_mean).item())
        layer_util_maxs.append((layer_counts.max() / layer_mean).item())
        floor = (layer_mean * 0.001).item()
        effective_min = max(layer_counts.min().item(), floor)
        layer_imbalance.append(min(layer_counts.max().item() / effective_min, 1000.0))

    if not layer_cvs:
        return None

    dead_threshold = dead_threshold_factor / num_experts
    total_dead = 0
    total_count = 0
    for layer_counts in all_counts:
        layer_total = layer_counts.sum()
        if layer_total > 0:
            layer_p = layer_counts / layer_total
            total_dead += (layer_p < dead_threshold).sum().item()
            total_count += num_experts

    return LayerLoadMetrics(
        expert_load_cv=sum(layer_cvs) / len(layer_cvs),
        expert_util_min=sum(layer_util_mins) / len(layer_util_mins),
        expert_util_max=sum(layer_util_maxs) / len(layer_util_maxs),
        imbalance_ratio=sum(layer_imbalance) / len(layer_imbalance) if layer_imbalance else 0.0,
        dead_expert_ratio=total_dead / total_count if total_count > 0 else 0.0,
    )


def route_assignment_metrics(counts: torch.Tensor, *, valid_tokens: int, top_k: int) -> dict[str, float | int | None]:
    """Summarize one visit using the same valid-token and assignment denominator."""
    assignments = valid_tokens * top_k
    if counts.ndim != 1 or counts.numel() < 2 or valid_tokens < 0 or not 0 < top_k <= counts.numel():
        raise ValueError("invalid expert assignment dimensions")
    if int(counts.sum()) != assignments or (counts < 0).any():
        raise ValueError("expert assignment counts do not match valid_tokens * top_k")
    health = _compute_layer_load_metrics([counts.double()], counts.numel())
    probabilities = counts[counts > 0].double() / assignments if assignments else None
    return {
        "expert_load_cv": health.expert_load_cv if health is not None else None,
        "dead_expert_ratio": health.dead_expert_ratio if health is not None else None,
        "zero_assignment_experts": int((counts == 0).sum()) if assignments else None,
        "routing_entropy_nats": float(-(probabilities * probabilities.log()).sum())
        if probabilities is not None
        else None,
    }


def _find_moe_layers(model_parts: list[nn.Module]) -> list[nn.Module]:
    """Follow routed feed-forwards without registering a second hook on a shared router."""
    moe_layers: list[nn.Module] = []
    seen = set()
    for model_part in model_parts:
        for layers in (model_part.get_submodule("layers"), getattr(model_part, "mtp_layers", None)):
            if layers is None:
                continue
            for block in layers.children():
                moe = getattr(block, "feed_forward", None)
                if not hasattr(moe, "router") and getattr(block, "moe_enabled", False):
                    moe = block.moe
                router = getattr(moe, "router", None)
                if router is not None and id(router) not in seen:
                    seen.add(id(router))
                    moe_layers.append(moe)
    return moe_layers


def _try_wandb_histogram(values: torch.Tensor):
    """Return a wandb.Histogram, or None when WandB is unavailable."""
    try:
        import wandb

        return wandb.Histogram(values.cpu().numpy())
    except Exception:
        return None


@dataclass
class _CountWindow:
    first: int
    counts: torch.Tensor
    updates: int = 1

    def coverage(self, prefix, step, assignments):
        return {
            f"{prefix}/first_update": self.first,
            f"{prefix}/last_update": step,
            f"{prefix}/sampled_updates": self.updates,
            f"{prefix}/valid_assignments": assignments,
        }


class LocalRouteHealth(Protocol):
    """Model-owned hooks with additive, rank-local counts for each update."""

    enabled: bool

    def take_counts(self) -> torch.Tensor | None:
        """Drain device counters, transferring ownership to the update window."""
        ...

    def summarize(self, counts: torch.Tensor) -> dict[str, int | float]: ...
    def valid_assignments(self, counts: torch.Tensor) -> int: ...
    def collect(self) -> dict[str, int | float]: ...
    def remove_hooks(self) -> None: ...


@runtime_checkable
class SupportsLocalRouteHealth(Protocol):
    """Provide a local collector when the standard block router layout does not apply."""

    def build_local_route_health(self, *, parallel_dims: Any, loop_drift: bool) -> LocalRouteHealth: ...


class MoEHealthPlugin:
    """Monitor MoE load through router forward hooks.

    Observe the current dispatch. The optimizer may reset tokens_per_expert_E
    before collection, or leave counts from earlier updates in frozen layers.
    Dead experts use a sliding window to avoid false alarms from a single step.
    """

    def __init__(
        self,
        model_parts: list[nn.Module],
        has_ac: bool = False,
        dead_window_size: int = 100,
        ep_reduce_interval: int = 0,
        parallel_dims: Any = None,
        mode: str | None = None,
        loop_drift: bool = True,
    ) -> None:
        if mode not in (None, "sample", "window"):
            raise ValueError("invalid MoE health mode")
        self.mode = mode
        self._candidate = None
        self._active = mode is None
        self._windows: dict[str, _CountWindow] = {}
        self._local_routes: LocalRouteHealth | None = None
        if len(model_parts) == 1 and isinstance(model_parts[0], SupportsLocalRouteHealth):
            model = model_parts[0]
            self._local_routes = model.build_local_route_health(parallel_dims=parallel_dims, loop_drift=loop_drift)
            self._local_routes.enabled = mode is None
            if ep_reduce_interval > 0:
                logger.warning("%s route health is rank-local, ignoring ep_reduce_interval", type(model).__name__)
        self._moe_layers = [] if self._local_routes is not None else _find_moe_layers(model_parts)
        self._has_ac = has_ac
        self._counters: list[torch.Tensor] = []
        self._hooks: list[torch.utils.hooks.RemovableHook] = []

        # Keep recent load fractions per layer for dead-expert smoothing.
        self._dead_window_size = dead_window_size
        self._load_history: list[collections.deque] = []

        # Configure optional global reduction across expert-parallel ranks.
        self._ep_reduce_interval = ep_reduce_interval
        self._loss_pg = None
        self._rank = 0
        if self._local_routes is None and ep_reduce_interval > 0 and parallel_dims is not None:
            loss_mesh = parallel_dims.get_optional_mesh("loss")
            if loss_mesh is not None:
                self._loss_pg = loss_mesh.get_group()
                self._rank = dist.get_rank(self._loss_pg)

        for moe in self._moe_layers:
            tokens_buffer = _resolve_tokens_buffer(moe)
            num_experts = tokens_buffer.shape[0]
            counter = torch.zeros(
                num_experts, dtype=torch.float32 if mode is None else torch.int64, device=tokens_buffer.device
            )
            self._counters.append(counter)
            self._load_history.append(collections.deque(maxlen=dead_window_size))

            hook = moe.router.register_forward_hook(self._make_router_hook(counter), with_kwargs=True)
            self._hooks.append(hook)

        if self._moe_layers:
            ep_info = f", ep_reduce_interval={ep_reduce_interval}" if self._loss_pg else ""
            logger.info(
                f"MoEHealthPlugin: 监控 {len(self._moe_layers)} 个 MoE 层, dead_window={dead_window_size}{ep_info}"
            )

    @property
    def has_moe(self) -> bool:
        return self._local_routes is not None or bool(self._moe_layers)

    def _make_router_hook(self, counter: torch.Tensor):
        # Standalone eager probes can run without TorchTitan installed.
        if self.mode is not None or self._has_ac:
            import torch_remat as remat
        else:
            remat = None

        def observe(module, args, kwargs, output):
            if not self._active or not module.training or not torch.is_grad_enabled():
                return
            if remat is not None and remat.is_recomputing():
                return
            ids = output[1]
            mask = kwargs.get("padding_mask_T")
            if hasattr(ids, "to_local"):
                ids = ids.to_local()
            if hasattr(mask, "to_local"):
                mask = mask.to_local()
            if mask is not None and (mask.dtype != torch.bool or mask.shape != ids.shape[:-1]):
                raise ValueError("MoE router padding mask mismatch")
            if self.mode is not None:
                # Scheduled health counts every selected slot, including repeated IDs.
                self._count_routes(counter, ids, mask)
                return

            # Standalone health counts one dispatch per token/expert pair.
            # Native routers already return this boolean map. Earlier routers
            # returned full scores, so only those need to reconstruct the map.
            dispatch = output[2]
            if hasattr(dispatch, "to_local"):
                dispatch = dispatch.to_local()
            if dispatch.dtype != torch.bool:
                dispatch = torch.zeros_like(dispatch, dtype=torch.bool).scatter_(-1, ids, True)
            if mask is not None:
                dispatch = dispatch & ~mask.unsqueeze(-1)
            counter.add_(dispatch.sum(dim=tuple(range(dispatch.ndim - 1))))

        return observe

    @staticmethod
    @torch.no_grad()
    def _count_routes(counter, ids, mask):
        # Accumulate K assignments per valid token without building a token x expert matrix.
        if mask is None:
            weights = torch.ones_like(ids, dtype=torch.int64)
        else:
            weights = (~mask).to(torch.int64).unsqueeze(-1).expand_as(ids)
            ids = ids.masked_fill(mask.unsqueeze(-1), 0)
        counter.scatter_add_(0, ids.reshape(-1).long(), weights.reshape(-1))

    def begin_update(self, step: int, *, moe_health: bool, ep_reduce: bool) -> None:
        """Arm one candidate update, including all its microbatches."""
        if self.mode is None or self._candidate is not None:
            raise RuntimeError("expected an idle scheduled MoE health probe")
        if type(step) is not int or step < 1 or type(moe_health) is not bool or type(ep_reduce) is not bool:
            raise ValueError("expected a positive step and boolean MoE due flags")
        global_due = ep_reduce and self._loss_pg is not None
        self._candidate = step, moe_health, global_due
        self._active = self.has_moe and (self.mode == "window" or moe_health or global_due)
        if self._local_routes is not None:
            self._local_routes.enabled = self._active
        elif self._active:
            for counter in self._counters:
                counter.zero_()

    def finish_update(self, committed: bool) -> dict[str, int | float]:
        """Publish successful updates only. Each destination owns its own interval."""
        if self._candidate is None or type(committed) is not bool:
            raise RuntimeError("expected a pending MoE update and boolean commit status")
        step, local_due, global_due = self._candidate
        self._candidate = None
        active, self._active = self._active, False
        if self._local_routes is not None:
            self._local_routes.enabled = False
            counts = self._local_routes.take_counts() if active else None
        else:
            counts = torch.stack(self._counters) if active and committed else None
        if not committed or counts is None:
            return {}

        metrics = {}
        destinations = [("moe_local" if self._local_routes is not None else "moe", local_due)]
        if self._loss_pg is not None:
            # A failed reduction must not advance the local dead-expert history.
            destinations.insert(0, ("moe_global", global_due))
        for prefix, due in destinations:
            if not due:
                continue
            # Reduce and validate a private snapshot. The collective writes in
            # place, and a model-specific summary can reject inconsistent visits.
            previous = self._windows.get(prefix)
            if previous is None:
                window = _CountWindow(step, counts.clone() if prefix == "moe_global" else counts)
            else:
                window = _CountWindow(previous.first, previous.counts + counts, previous.updates + 1)
            if prefix == "moe_global" and not self._reduce_to_loss_owner(window.counts):
                continue
            snapshot = window.counts.cpu()
            if self._local_routes is not None:
                metrics.update(self._local_routes.summarize(snapshot))
                assignments = self._local_routes.valid_assignments(snapshot)
            else:
                assignments = int(snapshot.sum())
                metrics.update(self._load_metrics(list(snapshot.double()), prefix))
            metrics.update(window.coverage(prefix, step, assignments))

        if self.mode == "window":
            for prefix, due in destinations:
                if due:
                    self._windows.pop(prefix, None)
                elif prefix in self._windows:
                    window = self._windows[prefix]
                    window.counts.add_(counts)
                    window.updates += 1
                else:
                    self._windows[prefix] = _CountWindow(step, counts.clone() if prefix == "moe_global" else counts)
        return metrics

    def _reduce_to_loss_owner(self, counts: torch.Tensor) -> bool:
        # Loss groups need not contain world rank zero. Only the group's owner publishes.
        dist.reduce(counts, group_dst=0, group=self._loss_pg, op=dist.ReduceOp.SUM)
        return self._rank == 0

    def _maybe_reduce_global(self, step: int) -> dict[str, Any]:
        """Periodically reduce expert counts to each loss group's first rank."""
        if self._loss_pg is None or self._ep_reduce_interval <= 0:
            return {}
        if step % self._ep_reduce_interval != 0:
            return {}

        # stack owns its storage. Reduction cannot mutate the local counters.
        stacked = torch.stack(self._counters)

        if not self._reduce_to_loss_owner(stacked):
            return {}

        return self._load_metrics(list(stacked.cpu()), "moe_global")

    def _sliding_window_dead_ratio(self, num_experts: int) -> float | None:
        """Return the sliding-window dead-expert ratio when history exists."""
        dead_threshold = _DEAD_EXPERT_THRESHOLD_FACTOR / num_experts
        total_experts = 0
        dead_count = 0
        for history in self._load_history:
            if len(history) > 0:
                window_avg = torch.stack(list(history)).mean(dim=0)
                dead_count += (window_avg < dead_threshold).sum().item()
                total_experts += window_avg.shape[0]
        return dead_count / total_experts if total_experts > 0 else None

    def _load_metrics(self, rows: list[torch.Tensor], prefix: str) -> dict[str, Any]:
        """Summarize CPU counts. An empty dispatch carries no evidence of dead experts."""
        num_experts = rows[0].numel()
        health = _compute_layer_load_metrics(rows, num_experts)
        if health is None:
            return {}
        metrics = health.to_dict(prefix)
        if prefix == "moe_global":
            return metrics

        for i, row in enumerate(rows):
            total = row.sum()
            if total == 0:
                continue
            metrics[f"moe/layer_{i}/expert_load_cv"] = (row.std() / row.mean()).item()
            fractions = row / total
            self._load_history[i].append(fractions)
            if self.mode is None:
                hist = _try_wandb_histogram(fractions)
                if hist is not None:
                    metrics[f"moe/layer_{i}/expert_load_hist"] = hist
        if (dead_ratio := self._sliding_window_dead_ratio(num_experts)) is not None:
            metrics["moe/dead_expert_ratio"] = dead_ratio
        return metrics

    def collect(self, step: int, trainer: Any) -> dict[str, Any]:  # noqa: ARG002
        if self.mode is not None:
            raise RuntimeError("scheduled MoE health uses finish_update")
        if self._local_routes is not None:
            return self._local_routes.collect()
        if not self._moe_layers:
            return {}

        # An empty rank still participates before any optional local histogram work.
        metrics = self._maybe_reduce_global(step)
        metrics.update(self._load_metrics([counter.cpu() for counter in self._counters], "moe"))

        for counter in self._counters:
            counter.zero_()

        return metrics

    def remove_hooks(self) -> None:
        """Remove all registered forward hooks."""
        if self._local_routes is not None:
            self._local_routes.remove_hooks()
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
