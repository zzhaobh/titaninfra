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
    """Resolve tokens_per_expert_E with fallback to the older field name."""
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
    """Collect MoE submodules from moe_enabled transformer blocks."""
    moe_layers: list[nn.Module] = []
    for model_part in model_parts:
        layers = model_part.get_submodule("layers")
        for block in layers.values():
            if getattr(block, "moe_enabled", False):
                moe_layers.append(block.moe)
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

    Reconstruct token counts from top-k expert IDs rather than reusing the
    optimizer's tokens_per_expert_E buffer. Dead experts use a sliding window
    to avoid false alarms from a single step.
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
        self._active = False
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

            router = moe.router
            if mode is None:
                hook = router.register_forward_hook(self._make_router_hook(counter))
            else:
                hook = router.register_forward_hook(self._scheduled_hook(counter), with_kwargs=True)
            self._hooks.append(hook)

        if self._moe_layers:
            ep_info = f", ep_reduce_interval={ep_reduce_interval}" if self._loss_pg else ""
            logger.info(
                f"MoEHealthPlugin: 监控 {len(self._moe_layers)} 个 MoE 层, dead_window={dead_window_size}{ep_info}"
            )

    def _make_router_hook(self, counter: torch.Tensor):
        """Router forward hook: capture per-expert token counts."""

        def hook_fn(module: nn.Module, input_tuple, output):
            # Upstream routers return top-k scores, expert IDs, and full scores.
            # Derive the count histogram with a top-k one-hot sum rather than
            # relying on the optimizer-owned buffer.
            topk_expert_ids_BLK = output[1]
            scores_BLE = output[2]
            routing_map_BLE = torch.zeros_like(scores_BLE, dtype=torch.bool).scatter_(-1, topk_expert_ids_BLK, True)
            reduce_dims = tuple(range(routing_map_BLE.ndim - 1))
            num_tokens_per_expert = routing_map_BLE.sum(dim=reduce_dims).detach().float()
            if hasattr(num_tokens_per_expert, "to_local"):
                num_tokens_per_expert = num_tokens_per_expert.to_local()
            counter.add_(num_tokens_per_expert)

        return hook_fn

    @property
    def has_moe(self) -> bool:
        return self._local_routes is not None or bool(self._moe_layers)

    def _scheduled_hook(self, counter):
        import torch_remat as remat

        def observe(module, args, kwargs, output):
            if not self._active or not module.training or not torch.is_grad_enabled() or remat.is_recomputing():
                return
            ids = output[1]
            mask = kwargs.get("padding_mask_T")
            if hasattr(ids, "to_local"):
                ids = ids.to_local()
            if hasattr(mask, "to_local"):
                mask = mask.to_local()
            self._count_routes(counter, ids, mask)

        return observe

    @staticmethod
    @torch.no_grad()
    def _count_routes(counter, ids, mask):
        # Accumulate K assignments per valid token without building a token x expert matrix.
        if mask is None:
            weights = torch.ones_like(ids, dtype=torch.int64)
        else:
            if mask.dtype != torch.bool or mask.shape != ids.shape[:-1]:
                raise ValueError("MoE router padding mask mismatch")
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
            destinations.append(("moe_global", global_due))
        for prefix, due in destinations:
            if self.mode == "sample" and not due:
                continue
            if prefix in self._windows:
                window = self._windows[prefix]
                window.counts.add_(counts)
                window.updates += 1
            else:
                # An in-place global reduction must never mutate a partial local window.
                window = _CountWindow(step, counts.clone() if prefix == "moe_global" else counts)
                self._windows[prefix] = window
            if not due:
                continue
            del self._windows[prefix]
            if prefix == "moe_global" and not self._reduce_to_loss_owner(window.counts):
                continue
            snapshot = window.counts.cpu()
            if self._local_routes is not None:
                metrics.update(self._local_routes.summarize(snapshot))
                assignments = self._local_routes.valid_assignments(snapshot)
            else:
                assignments = int(snapshot.sum())
                values = snapshot.double()
                health = _compute_layer_load_metrics(list(values), values.shape[1])
                if health is not None:
                    metrics.update(health.to_dict(prefix))
                    if prefix == "moe":
                        for i, row in enumerate(values):
                            if row.sum() > 0:
                                metrics[f"moe/layer_{i}/expert_load_cv"] = (row.std() / row.mean()).item()
                                self._load_history[i].append(row / row.sum())
                        metrics["moe/dead_expert_ratio"] = self._sliding_window_dead_ratio(values.shape[1])
            metrics.update(window.coverage(prefix, step, assignments))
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

        stacked = torch.stack([c.clone() for c in self._counters])
        if self._has_ac:
            stacked = stacked / 2.0

        if not self._reduce_to_loss_owner(stacked):
            return {}

        metrics: dict[str, Any] = {}
        num_experts = stacked.shape[1]

        layer_metrics = _compute_layer_load_metrics(list(stacked), num_experts)
        if layer_metrics is not None:
            metrics.update(layer_metrics.to_dict("moe_global"))

        return metrics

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

    def _collect_per_layer_counts(self, metrics: dict[str, Any]) -> list[torch.Tensor]:
        """Emit per-layer metrics and return cloned per-layer counts."""
        all_counts: list[torch.Tensor] = []
        for i, counter in enumerate(self._counters):
            tpe = counter.clone()
            if self._has_ac:
                tpe = tpe / 2.0

            total = tpe.sum()
            p = tpe / total if total > 0 else tpe

            mean_val = tpe.mean()
            if mean_val > 0:
                cv = tpe.std() / mean_val
                metrics[f"moe/layer_{i}/expert_load_cv"] = cv.item()

            hist = _try_wandb_histogram(p)
            if hist is not None:
                metrics[f"moe/layer_{i}/expert_load_hist"] = hist

            self._load_history[i].append(p.cpu())
            all_counts.append(tpe)
        return all_counts

    def collect(self, step: int, trainer: Any) -> dict[str, Any]:  # noqa: ARG002
        if self.mode is not None:
            raise RuntimeError("scheduled MoE health uses finish_update")
        if self._local_routes is not None:
            return self._local_routes.collect()
        if not self._moe_layers:
            return {}

        metrics: dict[str, Any] = {}
        num_experts = self._counters[0].shape[0] if self._counters else 1

        all_counts = self._collect_per_layer_counts(metrics)

        # Aggregate metrics across layers.
        layer_metrics = _compute_layer_load_metrics(all_counts, num_experts)
        if layer_metrics is not None:
            # Use per-step CV/utilization/imbalance; dead ratio is computed
            # separately from the sliding window.
            step_dict = layer_metrics.to_dict("moe")
            del step_dict["moe/dead_expert_ratio"]
            metrics.update(step_dict)

        # Dead-expert ratio uses the sliding window, not a single step.
        dead_ratio = self._sliding_window_dead_ratio(num_experts)
        if dead_ratio is not None:
            metrics["moe/dead_expert_ratio"] = dead_ratio

        # Add optional periodic global metrics.
        global_metrics = self._maybe_reduce_global(step)
        metrics.update(global_metrics)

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
