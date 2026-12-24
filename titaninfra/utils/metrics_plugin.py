"""Low-intrusion metrics plugins for training observability.

MetricsPlugin defines the collection protocol. inject_metrics_plugins wraps
metrics_processor.log_async once and merges scalar plugin metrics into each
log call's extra_metrics; non-scalar objects are routed to wandb.log so
TensorBoard float conversion never sees rich objects.
"""

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


def _try_wandb_bar(stream_tokens: dict[str, float]):
    """Return a WandB bar chart, or None when unavailable."""
    try:
        import wandb

        table = wandb.Table(columns=["stream", "tokens"], data=[[s, t] for s, t in stream_tokens.items()])
        return wandb.plot.bar(table, label="stream", value="tokens", title="Stream Token Distribution")
    except Exception:
        return None


@runtime_checkable
class MetricsPlugin(Protocol):
    """Protocol implemented by metrics plugins through collect()."""

    def collect(self, step: int, trainer: Any) -> dict[str, Any]:
        """Return custom metrics for the current training step."""
        ...


class DataMetricsPlugin:
    """Track per-stream token and epoch-progress metrics by stream_id.

    Metrics are derived from the main-process step count rather than dataset
    internals, so they remain valid when iteration happens in workers.
    """

    def __init__(
        self,
        tokens_per_step: int,
        stream_total_tokens: dict[str, int] | None = None,
        stream_proportions: dict[str, float] | None = None,
        enable_wandb_chart: bool = True,
    ) -> None:
        """Configure tokens per step, stream totals, and stream proportions."""
        self._enable_wandb_chart = enable_wandb_chart
        self._tokens_per_step = tokens_per_step
        self._stream_total_tokens = stream_total_tokens or {}
        self._stream_proportions = stream_proportions or {}

    def collect(self, step: int, trainer: Any) -> dict[str, Any]:  # noqa: ARG002
        """Collect per-stream metrics without depending on dataset workers."""
        metrics: dict[str, Any] = {}
        global_tokens = step * self._tokens_per_step

        per_stream_tokens: dict[str, float] = {}
        for sid, prop in self._stream_proportions.items():
            stream_tokens = global_tokens * prop
            per_stream_tokens[sid] = stream_tokens
            metrics[f"data/{sid}/tokens"] = float(stream_tokens)

            total = self._stream_total_tokens.get(sid, 0)
            if total > 0:
                metrics[f"data/{sid}/epoch_progress"] = stream_tokens / total

        if per_stream_tokens and self._enable_wandb_chart:
            bar_chart = _try_wandb_bar(per_stream_tokens)
            if bar_chart is not None:
                metrics["data/stream_tokens_dist"] = bar_chart

        total_tokens = (
            sum(per_stream_tokens.values()) if per_stream_tokens
            else float(global_tokens)
        )
        metrics["data/total_tokens_seen"] = total_tokens

        if self._stream_total_tokens and per_stream_tokens:
            all_total = sum(self._stream_total_tokens.values())
            if all_total > 0:
                metrics["data/epoch_progress"] = total_tokens / all_total

        return metrics


class QKClipMetricsPlugin:
    """Report the number of heads clipped by QK-Clip at each step."""

    def __init__(self, optimizer: Any) -> None:
        self._optimizer = optimizer

    def bind(self, processor: Any) -> None:
        """Forward the trainer's actual scalar decision to the next optimizer hook."""
        state = getattr(self._optimizer, "_qk_clip_state", None)
        should_log = getattr(processor, "should_log", None)
        if state is None or not callable(should_log):
            return

        def request_count(step):
            due = should_log(step)
            state["requested"] = due
            return due

        processor.should_log = request_count

    def collect(self, step: int, trainer: Any) -> dict[str, Any]:  # noqa: ARG002
        state = getattr(self._optimizer, "_qk_clip_state", None)
        if state is None or state["n_clipped"] is None:
            return {}
        return {"optimizer/qk_clip_heads_clipped": state["n_clipped"]}


def inject_metrics_plugins(trainer: Any, plugins: list[MetricsPlugin]) -> None:
    """Wrap metrics_processor.log_async (or log fallback) once to merge plugin metrics."""
    if not plugins:
        return

    if not hasattr(trainer, "metrics_processor"):
        logger.warning("trainer 不支持 metrics_processor，跳过插件注入")
        return

    processor = trainer.metrics_processor
    target = (
        "log_async"
        if hasattr(processor, "log_async")
        else ("log" if hasattr(processor, "log") else None)
    )
    if target is None:
        logger.warning("trainer 不支持 metrics_processor.log_async/log，跳过插件注入")
        return

    original_log = getattr(processor, target)
    rich_enabled = all(p._enable_wandb_chart for p in plugins if isinstance(p, DataMetricsPlugin))

    def log_with_plugins(
        step: int,
        global_avg_loss: Any,
        global_max_loss: Any,
        grad_norm: Any,
        extra_metrics: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        merged_metrics: dict[str, Any] = dict(extra_metrics or {})

        for plugin in plugins:
            try:
                plugin_metrics = plugin.collect(step, trainer)
                merged_metrics.update(plugin_metrics)
            except Exception as e:
                logger.warning(f"Metrics 插件 {type(plugin).__name__} 失败：{e}")

        import torch

        scalar_metrics = {}
        rich_metrics = {}
        for k, v in merged_metrics.items():
            # Native distributed token and auxiliary-loss scalars are tensors.
            # Let TorchTitan stage them with the other pending device copies.
            if (isinstance(v, (int, float)) and not isinstance(v, bool)) or (
                target == "log_async" and isinstance(v, torch.Tensor) and v.numel() == 1
            ):
                scalar_metrics[k] = v
            else:
                rich_metrics[k] = v

        original_log(step, global_avg_loss, global_max_loss, grad_norm, scalar_metrics, **kwargs)

        if rich_metrics and rich_enabled:
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log(rich_metrics, step=step)
            except Exception as e:
                logger.warning("metrics 非标量插件指标写入 wandb 失败：%s", e)

    setattr(processor, target, log_with_plugins)

    plugin_names = ", ".join(type(p).__name__ for p in plugins)
    logger.info(f"已注入 {len(plugins)} 个 metrics 插件: {plugin_names}")
