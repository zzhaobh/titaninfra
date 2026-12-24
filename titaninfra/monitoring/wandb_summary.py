"""Compact W&B results for the metrics successfully sent on each history axis."""

from collections.abc import Mapping
from operator import gt, lt
from time import monotonic

from titaninfra.monitoring.experiment import finite_scalars

# Only these evaluation metrics have a defined optimization direction.
_BETTER = {
    ("trainer/step", "validation_metrics/loss"): lt,
    ("eval/policy_version", "eval/mean_reward"): gt,
}


class WandBSummary:
    """Retain the last observation per scalar and the first step attaining each best."""

    def __init__(self, run, tag: str | None) -> None:
        self.started = monotonic()
        self.run = run
        self.prefix = "" if tag is None else f"{tag}/"
        self.values: dict[str, float | int] = {}
        if run.resumed:
            # The SDK restores online summaries. Offline attempts have separate histories.
            previous = finite_scalars(dict(run.summary.items()))
            for _, name in _BETTER:
                key = f"best/{self.prefix}{name}"
                if key in previous and f"{key}_step" in previous:
                    self.values[key] = previous[key]
                    self.values[f"{key}_step"] = previous[f"{key}_step"]

    def observe(self, metrics: Mapping[str, object], axis: str, step: float | int) -> None:
        self.values[f"final/{axis}"] = step
        for name, value in finite_scalars(metrics).items():
            self.values[f"final/{self.prefix}{name}"] = value
            better = _BETTER.get((axis, name))
            if better is None:
                continue
            key = f"best/{self.prefix}{name}"
            if key not in self.values or better(value, self.values[key]):
                self.values[key] = value
                self.values[f"{key}_step"] = step

    def finish(self) -> None:
        """Publish results with elapsed wall time within this logger's attempt."""
        self.run.summary.update({**self.values, "elapsed_seconds": monotonic() - self.started})
