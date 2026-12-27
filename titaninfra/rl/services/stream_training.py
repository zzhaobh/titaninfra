"""Rank-local observations from the dispatches belonging to one update."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from titaninfra.rl.diagnostics.train_metrics import (
    PER_MICROBATCH_KEYS_METRIC,
    PRENORMALIZED_KEYS_METRIC,
)
from titaninfra.rl.services.policy_age import LOSS_TOKENS_BY_POLICY_AGE

_SUM_SUFFIXES = ("/mean", "_mean", "/frac", "_frac")


@dataclass
class StreamTrainingUpdate:
    provisional_denominator: int
    group_ids: list[str] = field(default_factory=list)
    batch_metrics: list[dict[str, Any]] = field(default_factory=list)
    loss_sums: list[float] = field(default_factory=list)
    loss_metrics: list[dict[str, Any]] = field(default_factory=list)
    samples: list[int | None] = field(default_factory=list)
    nonfinite_keys: set[str] = field(default_factory=set)
    busy: bool = False

    @property
    def loss_token_count(self) -> int:
        return sum(batch["batch/num_loss_tokens"] for batch in self.batch_metrics)

    def merge_metrics(self) -> dict[str, Any]:
        """Merge denominator-dependent shares and retain per-dispatch observations."""
        scale = self.provisional_denominator / self.loss_token_count
        keys = sorted(set().union(*(metrics.keys() for metrics in self.loss_metrics)))
        per_microbatch = []
        merged = {}
        for key in keys:
            values = [metrics[key] for metrics in self.loss_metrics if key in metrics]
            if key.endswith(_SUM_SUFFIXES):
                value = None if None in values else math.fsum(values) * scale
            elif key.endswith("/max"):
                value = None if None in values else max(values)
            else:
                per_microbatch.append(key)
                value = None if None in values else [item for items in values for item in items]
            merged[key] = value
        result = {
            **merged,
            "loss": math.fsum(self.loss_sums) * scale,
            "batch/num_groups": sum(batch["batch/num_groups"] for batch in self.batch_metrics),
            "batch/num_loss_tokens": self.loss_token_count,
            "batch/num_routing_tokens": sum(batch["batch/num_routing_tokens"] for batch in self.batch_metrics),
            "compute/forward_backward_s": sum(batch["compute/forward_backward_s"] for batch in self.batch_metrics),
            "stream/num_dispatches": len(self.batch_metrics),
            "stream/num_rollout_groups": len(self.group_ids),
            "stream/dispatches": self.batch_metrics,
            PRENORMALIZED_KEYS_METRIC: keys,
        }
        if all(LOSS_TOKENS_BY_POLICY_AGE in batch for batch in self.batch_metrics):
            counts: Counter[str] = Counter()
            for batch in self.batch_metrics:
                counts.update(batch[LOSS_TOKENS_BY_POLICY_AGE])
            if sum(counts.values()) != self.loss_token_count:
                raise ValueError("stream policy age loss tokens disagree with the global loss denominator")
            result[LOSS_TOKENS_BY_POLICY_AGE] = dict(counts)
        if per_microbatch:
            result[PER_MICROBATCH_KEYS_METRIC] = per_microbatch
        if all(count is not None for count in self.samples):
            result["train_batch/num_training_samples"] = sum(count for count in self.samples if count is not None)
        flops = [batch["compute/local_num_flops"] for batch in self.batch_metrics if "compute/local_num_flops" in batch]
        if flops:
            result["compute/local_num_flops"] = math.fsum(flops)
        return result
