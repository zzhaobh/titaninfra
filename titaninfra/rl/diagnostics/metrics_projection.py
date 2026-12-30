"""Pure scalar projection of RL run evidence onto the unified panel axes.

Maps recorded ``StepResult`` / evaluation evidence to the bounded scalar keys
of the unified RL monitor panels (the 2026-12-06 panel/export contract).
Pure stdlib over plain mappings and frozen domain records: the driver-side
exporter (``titaninfra.rl.metrics_export``) feeds the raw payloads and
forwards the projections to the sinks; this module never touches torch,
W&B, TensorBoard or the filesystem.

Documented mapping contract (stable metric keys, original names preserved
through the explicit tables below):

* ``train/*``, ``critic/*`` and ``mtp/loss`` (axis ``trainer/step``): the rank-combined
  training manifest's known keys via :data:`TRAIN_SCALAR_MAP`;
  ``lr/<opt>[/<group>]`` keys map to ``train/lr/<opt>[/<group>]``.
  Prenormalized loss keys keep the combiner's existing cross-rank reduction;
  every other mapped key arrives as a per-rank list and is aggregated by the
  documented max/mean rule (replicated quantities take the max, rank-local
  observations the mean) — never blindly summed. A mapped key missing from
  at least one rank (the combiner's ``rank_local_keys``) is not a complete
  metric: it is omitted and counted in :data:`MISSING_COUNT_KEY`. Non-finite
  values (``None``, inf/nan, poisoned or overflowing rank lists) are dropped
  by the finite gate and counted in :data:`NONFINITE_COUNT_KEY`. Reserved
  metadata keys (``nonfinite_keys`` / ``per_microbatch_keys`` /
  ``prenormalized_metric_keys`` / ``rank_local_keys`` / ``per_rank``) and
  unmapped keys are never projected — they stay in the JSONL journal
  verbatim, and the raw rank arrays are preserved there faithfully. The
  sampled trainer-minus-generator logprob difference keeps its original
  estimator semantics (``train/logprob_diff_*``); it is not a reference KL
  or a KL penalty. The draft loss uses the already reduced training value
  and requires observed draft supervision.
* Complete ``diagnostics/logprob_ulp`` rank lists use a separate bounded
  ``train/*`` projection: summed counts, token-weighted means (including
  rank-local Kish ESS), maxima of extrema and rank p99s, and a pooled
  rejection fraction only with full sequence coverage. Undefined fields
  are omitted individually. When ``loss/ratio_mean`` owns ``train/ratio_mean``,
  the diagnostic mean uses ``train/ulp_ratio_mean``.
* ``reward/*``, ``admission/*``, ``rollout/*`` (axis ``rl/step_serial``):
  reward mean/std/scored/missing/zero-variance, admission closure, rollout
  token/finish/truncation/policy-version evidence and explicit rollout signal
  denominators from the summary. Raw groups can also supply the per-status
  histogram for earlier summaries.
* ``eval/*`` (axis ``eval/policy_version``): evaluation summary, paired
  reward delta and bootstrap CI.

Missing values are omitted, never zero-filled: an undefined (``None``)
source produces no key.
"""

import math
from collections.abc import Mapping
from typing import Any

from titaninfra.rl.types import RolloutGroup, RolloutStatus

__all__ = [
    "step_receipts",
    "EVAL_AXIS",
    "MISSING_COUNT_KEY",
    "NAMESPACE_AXIS",
    "NONFINITE_COUNT_KEY",
    "STEP_AXIS",
    "SYSTEM_AXIS",
    "TRAINER_AXIS",
    "TRAIN_SCALAR_MAP",
    "admission_scalars",
    "axis_for_metrics",
    "eval_scalars",
    "logprob_ulp_scalars",
    "reward_scalars",
    "rollout_block_scalars",
    "rollout_scalars",
    "status_counts",
    "train_scalars",
]

STEP_AXIS = "rl/step_serial"
"""Axis of every executed step (the manifest step index, resume-continued)."""

TRAINER_AXIS = "trainer/step"
"""Axis of durable optimizer commits: the committed policy version."""

EVAL_AXIS = "eval/policy_version"
"""Axis of fixed-sample evaluations: the actually evaluated version."""

SYSTEM_AXIS = "system/sample_time"
"""Axis of measured wall-clock resource, serving, environment and timing events."""

NAMESPACE_AXIS = {
    "train/": TRAINER_AXIS,
    "critic/": TRAINER_AXIS,
    "mtp/": TRAINER_AXIS,
    "rl_block_tokens/": TRAINER_AXIS,
    "tools/": STEP_AXIS,
    "thinking/": STEP_AXIS,
    "agent/": STEP_AXIS,
    "reward/": STEP_AXIS,
    "admission/": STEP_AXIS,
    "rollout/": STEP_AXIS,
    "eval/": EVAL_AXIS,
    "env/": SYSTEM_AXIS,
    "tool/": SYSTEM_AXIS,
    "resources/": SYSTEM_AXIS,
    "serving/": SYSTEM_AXIS,
    "timing/": SYSTEM_AXIS,
}
"""Panel namespace prefix -> step axis (the contract's panel table).

Environment/tool collectors measure real service wall time and share the
system axis with resource/serving/timing events; they do not invent a durable
optimizer step for in-flight or failed work.
"""

TRAIN_SCALAR_MAP = {
    "loss": "train/loss",
    "loss/mean": "train/loss_mean",
    "loss/ratio_mean": "train/ratio_mean",
    "loss/ratio_clipped_frac": "train/ratio_clipped_frac",
    # Sampled trainer-minus-generator log-ratio: the k1 Monte-Carlo estimate
    # of -KL(q || p) over sampled tokens, never relabeled as reference KL.
    "bit_wise/logprob_diff/mean": "train/logprob_diff_mean",
    "bit_wise/logprob_diff/max": "train/logprob_diff_max",
    "bit_wise/ratio_tokens_different/mean": "train/ratio_tokens_different_mean",
    "trainer/entropy/mean": "train/entropy_mean",
    "grad_norm": "train/grad_norm",
    "batch/num_groups": "train/num_groups",
    "batch/num_loss_tokens": "train/num_loss_tokens",
    "batch/num_routing_tokens": "train/num_routing_tokens",
    "train_batch/num_rollout_groups": "train/num_rollout_groups",
    "train_batch/num_training_samples": "train/num_training_samples",
    "value_loss/mean": "critic/value_loss_mean",
    "value_loss/clip_frac": "critic/value_loss_clip_frac",
    "critic/explained_variance": "critic/explained_variance",
    "correction/tis_clip_fraction": "train/tis_clip_fraction",
    "correction/tis_mean_weight": "train/tis_mean_weight",
    "correction/ess_fraction": "train/ess_fraction",
    "correction/seq_rejected_fraction": "train/tis_seq_rejected_fraction",
    "correction/old_policy_logprob_abs_diff_mean": "train/old_policy_logprob_abs_diff_mean",
    "async/dropped_stale_batches": "train/async_dropped_stale_batches",
    "async/dropped_stale_rollouts": "train/async_dropped_stale_rollouts",
}
"""Training-manifest key -> exported scalar key (the documented mapping)."""

_LR_PREFIX = "lr/"
_LR_EXPORT_PREFIX = "train/lr/"

NONFINITE_COUNT_KEY = "train/nonfinite_count"
"""Bounded counter of mapped training keys dropped for non-finite values."""

MISSING_COUNT_KEY = "train/missing_count"
"""Bounded counter of mapped training keys omitted for incomplete rank coverage."""

# Rank-list aggregation for the non-prenormalized mapped keys. The real
# ``combine_rank_metrics`` reduces prenormalized loss keys to scalars but
# hands every other key as a per-rank list; those lists are summarized by a
# documented rule, never blindly summed:
# * max — the quantity is replicated across ranks by construction (the
#   all-reduced global grad norm, the shared scheduler LRs, the global batch
#   shape/token counts), so the max equals the common value and stays
#   deterministic under tiny per-rank numerical drift;
# * mean — genuinely rank-local observations (the rank's loss contribution,
#   the rank-local explained variance), summarized by the cross-rank mean.
_TRAIN_RANK_LIST_MEAN_KEYS = frozenset(
    {
        "loss",
        "critic/explained_variance",
        "correction/tis_clip_fraction",
        "correction/tis_mean_weight",
        "correction/ess_fraction",
        "correction/seq_rejected_fraction",
        "correction/old_policy_logprob_abs_diff_mean",
    }
)


def step_receipts(result: Any) -> dict[str, int | bool]:
    """Share the observed transaction outcomes between the journal and manifest.

    A skipped save is False. A missing reply stays absent, including on
    legacy runtimes that acknowledge completion without reporting storage.
    """
    receipts = {}
    for key in ("trained_version", "published_version", "checkpoint_saved"):
        value = getattr(result, key, None)
        if value is not None:
            receipts[key] = value
    return receipts


def _aggregate_rank_value(value, key):
    """One finite scalar from a mapped training value, or ``None``.

    Scalars pass through the finite gate. Per-rank lists are aggregated by
    the documented rule (``lr/`` scheduler keys and the replicated batch/norm
    keys take the max, rank-local keys the mean); any non-finite element
    poisons the key, and an aggregation overflow is gated — the key is
    dropped, never exported as inf/nan. ``None`` (the manifest's non-finite
    marker) and non-numeric values are likewise dropped.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        numbers = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                return None
            if not math.isfinite(item):
                return None
            numbers.append(float(item))
        if not numbers:
            return None
        if key in _TRAIN_RANK_LIST_MEAN_KEYS:
            try:
                aggregated = math.fsum(numbers) / len(numbers)
            except OverflowError:
                return None
        else:
            # Replicated keys (and any lr/ scheduler key) take the max.
            aggregated = max(numbers)
        return aggregated if math.isfinite(aggregated) else None
    return None


def axis_for_metrics(metrics: Mapping[str, Any]) -> str:
    """The single axis of one scalar projection, loud on mixed/unknown keys.

    Every projected key must carry a known panel namespace and all keys of
    one log call must share one axis; a metric that cannot be attributed is
    a contract error, never silently mislabeled.
    """
    if not metrics:
        raise ValueError("no metrics to assign an axis")
    axes = set()
    for key in metrics:
        for prefix, axis in NAMESPACE_AXIS.items():
            if key.startswith(prefix):
                axes.add(axis)
                break
        else:
            raise ValueError(f"metric key {key!r} has no RL namespace/axis mapping")
    if len(axes) != 1:
        raise ValueError(f"one log call must map to exactly one axis, got {sorted(axes)}")
    return next(iter(axes))


def _observation_count(rank: Mapping[str, Any]) -> int:
    count = rank.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("logprob diagnostics count must be a nonnegative integer")
    return count


def _pooled_ess_fraction(active, total):
    """Combine rank weight moments without gathering actions or averaging local ESS.

    For each rank S = count * mean(r), Q = S**2 / ESS. Rescale all
    S by a common factor before squaring. Reject incomplete observations.
    """
    moments = []
    for rank in active:
        ratio = rank.get("importance_ratio") or {}
        local = rank.get("ess") or {}
        mean = _finite_or_none(ratio.get("mean"))
        ess = _finite_or_none(local.get("ess"))
        if (
            ratio.get("nonfinite_count") != 0 or local.get("finite_only")
            or mean is None or mean <= 0 or ess is None or not 1 <= ess <= rank["count"]
        ):
            return None
        moments.append((rank["count"], mean, ess))
    if not moments:
        return None
    scale = max(mean for _, mean, _ in moments)
    masses = [(n * (mean / scale), ess) for n, mean, ess in moments]
    weight = math.fsum(mass for mass, _ in masses)
    squares = math.fsum(mass * mass / ess for mass, ess in masses)
    return min(1.0, weight * weight / (total * squares))


def _logprob_excess_scalars(active: list[Mapping[str, Any]], total: int) -> dict[str, float | int]:
    """Pool valid action gaps over 0.1, keeping older manifests readable."""
    if not total:
        return {}
    hits = 0
    contributing_ranks = 0
    sums: list[float] = []
    maxima: list[float] = []
    for rank in active:
        diff = rank.get("abs_diff") or {}
        count = diff.get("over_0_1_count")
        if type(count) is not int or not 0 <= count <= rank["count"]:
            return {}
        if not count:
            continue
        hits += count
        contributing_ranks += 1
        excess = _finite_or_none(diff.get("over_0_1_excess_sum"))
        maximum = _finite_or_none(diff.get("max"))
        if excess is not None and excess > 0:
            sums.append(excess)
        if maximum is not None and maximum > 0.1:
            maxima.append(maximum - 0.1)

    result = {"train/logprob_over_0_1_count": hits, "train/logprob_over_0_1_fraction": hits / total}
    if len(sums) == contributing_ranks:
        result["train/logprob_over_0_1_excess_mean"] = math.fsum(value / hits for value in sums) if hits else 0.0
    if len(maxima) == contributing_ranks:
        result["train/logprob_over_0_1_excess_max"] = max(maxima, default=0.0)
    return result


def logprob_ulp_scalars(ulp_manifests: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Project complete rank lists, ignoring empty ranks in means and tails.

    ``ess_mean`` is the legacy token-weighted mean of rank-local ESS.
    Use ``logprob_ess_fraction`` for the pooled raw importance ratios.
    ``p99_max`` is the largest rank p99, never a pooled quantile.

    Absolute logprob differences around 1e-2 are normal across BF16 kernel graphs
    (vLLM PagedAttention/fused sampler vs TorchTitan chunked logprob). Use fp32
    ULPs primarily for bitwise determinism checks on identical kernel graphs.
    For cross-engine comparisons prefer ``abs_diff``, ``importance_ratio`` tails,
    ``kl_k3_mean``, ``ess_fraction`` and ``geometric_mask_shadow``.
    """
    if not ulp_manifests:
        return {}
    total = sum(_observation_count(rank) for rank in ulp_manifests)
    out: dict[str, Any] = {"train/ulp_tokens": total}
    active = [rank for rank in ulp_manifests if rank["count"]]

    def project(rows, name, section, field, reduction):
        sources = rows if section is None else (row.get(section) or {} for row in rows)
        values = [_finite_or_none(source.get(field)) for source in sources]
        if None in values:
            return
        if reduction == "sum":
            if any(not isinstance(v, int) or v < 0 for v in values):
                return
            value = sum(values)
        elif not values:
            return
        elif reduction == "mean":
            try:
                value = math.fsum(v * (row["count"] / total) for row, v in zip(rows, values, strict=True))
            except OverflowError:
                return
        else:
            value = max(values)
        if _finite_or_none(value) is not None:
            out[f"train/{name}"] = value

    project(active, "ratio_nonfinite_count", "importance_ratio", "nonfinite_count", "sum")
    project(active, "ulp_mean", "ulp", "mean", "mean")
    project(active, "ulp_near_zero_fraction", None, "near_zero_reference_fraction", "mean")
    project(active, "kl_k3_mean", "kl", "mean", "mean")
    project(active, "kl_k3_max", "kl", "max", "max")
    project(active, "logprob_abs_diff_mean", "abs_diff", "mean", "mean")
    project(active, "logprob_abs_diff_max", "abs_diff", "max", "max")
    project(active, "logprob_abs_diff_p99_max", "abs_diff", "p99", "max")
    out.update(_logprob_excess_scalars(active, total))
    pooled = _pooled_ess_fraction(active, total)
    if pooled is not None:
        out["train/logprob_ess_fraction"] = pooled
    project(active, "ratio_mean", "importance_ratio", "mean", "mean")
    project(active, "ess_mean", "ess", "ess", "mean")
    project(active, "tis_shadow_mean_weight", "tis_shadow", "mean_weight", "mean")
    project(active, "tis_shadow_clip_fraction", "tis_shadow", "clip_fraction", "mean")
    project(active, "ulp_max", "ulp", "max", "max")
    project(active, "ulp_p99_max", "ulp", "p99", "max")
    project(active, "ratio_max", "importance_ratio", "max", "max")
    project(active, "ratio_p99_max", "importance_ratio", "p99", "max")

    sequence_ranks = active or ulp_manifests
    if any("sequence_skip_reason" in rank or not isinstance(rank.get("sequence"), Mapping) for rank in sequence_ranks):
        return out
    sequences = [rank["sequence"] for rank in sequence_ranks]
    n = sum(_observation_count(seq) for seq in sequences)
    out["train/seq_count"] = n
    project(sequences, "seq_geometric_rejected_count", "geometric_mask_shadow", "rejected_count", "sum")
    rejected = out.get("train/seq_geometric_rejected_count")
    if n and rejected is not None:
        out["train/seq_geometric_reject_fraction"] = rejected / n
    populated = [seq for seq in sequences if seq["count"]]
    project(populated, "seq_geo_mean_abs_max", "geo_mean_log_ratio", "max_abs", "max")
    project(populated, "seq_max_abs_log_ratio", "max_abs_log_ratio", "max", "max")
    return out


def train_scalars(
    training_metrics: Mapping[str, Any],
    *,
    metrics: bool = True,
    block_metrics: bool = True,
    logprob_ulp: bool = True,
) -> dict[str, Any]:
    """Project rank-combined training, critic and supervised draft metrics.

    Nested ULP diagnostics use :func:`logprob_ulp_scalars`; flat keys use
    the documented scalar and scheduler mappings.
    Prenormalized loss keys arrive as scalars (the existing cross-rank
    reduction, kept as-is); every other mapped key arrives as a per-rank list
    and is aggregated by the documented max/mean rule — never blindly summed.
    The raw rank arrays stay in the JSONL journal verbatim.

    Coverage is read from the combiner's ``rank_local_keys``: a mapped key
    missing from at least one rank is NOT a complete metric — it is omitted
    and counted in the bounded :data:`MISSING_COUNT_KEY` counter (never
    aggregated as if every rank had reported it). A hard finite gate then
    drops any remaining value that is non-finite (``None``, inf/nan, a
    poisoned or overflowing rank list), counted in the bounded
    :data:`NONFINITE_COUNT_KEY` counter. Both counters accompany ordinary
    reports. Independent block and ULP probes can run between reports.
    """
    scalars: dict[str, Any] = {}
    rank_local = set(training_metrics.get("rank_local_keys") or ())
    missing = 0
    nonfinite = 0
    for key, value in training_metrics.items():
        if key == "diagnostics/logprob_ulp":
            if not logprob_ulp:
                continue
            if key in rank_local:
                missing += 1
                continue
            diagnostics = logprob_ulp_scalars(value)
            if "loss/ratio_mean" in training_metrics and "train/ratio_mean" in diagnostics:
                diagnostics["train/ulp_ratio_mean"] = diagnostics.pop("train/ratio_mean")
            scalars.update(diagnostics)
            continue
        if key.startswith("rl_block_tokens/"):
            if not block_metrics:
                continue
            if key in rank_local:
                missing += 1
            else:
                values = value if isinstance(value, list) else [value]
                if values and all(_finite_or_none(v) is not None for v in values):
                    ranks = training_metrics.get("block_dp_rank")
                    if isinstance(ranks, list):
                        if len(ranks) != len(values) or "block_dp_rank" in rank_local:
                            missing += 1
                            continue
                        by_dp = dict(zip(ranks, values, strict=True))
                        if any(by_dp[r] != v for r, v in zip(ranks, values, strict=True)):
                            missing += 1
                            continue
                        values = by_dp.values()
                    scalars[key] = sum(values)
                else:
                    nonfinite += 1
            continue
        if not metrics:
            continue
        exported = TRAIN_SCALAR_MAP.get(key)
        if exported is None and key.startswith(_LR_PREFIX):
            exported = _LR_EXPORT_PREFIX + key[len(_LR_PREFIX) :]
        if exported is None:
            continue
        if key in rank_local:
            missing += 1
            continue
        aggregated = _aggregate_rank_value(value, key)
        if aggregated is None:
            nonfinite += 1
            continue
        scalars[exported] = aggregated
    if metrics and "mtp/loss" in training_metrics:
        from titaninfra.monitoring.mtp_loss import draft_loss_scalar

        draft_loss = draft_loss_scalar(training_metrics)
        if draft_loss is not None:
            scalars["mtp/loss"] = draft_loss
    if metrics:
        scalars[MISSING_COUNT_KEY] = missing
        scalars[NONFINITE_COUNT_KEY] = nonfinite
    return scalars


def _finite_or_none(value):
    """The value if it is a finite number, else ``None`` (scalar exit gate)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def reward_scalars(rollout_metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Reward mean/std/scored/missing/zero-variance from the rollout summary.

    ``scored``/``missing`` are explicit counts (a real 0 is reported);
    ``mean``/``std`` are omitted when no rollout was scored (undefined, not
    zero). Eligible populations exclude truncated trajectories and groups
    with no remaining siblings. Earlier summaries use their original counts.
    Every float passes the finite exit gate.
    """
    rewards = rollout_metrics.get("rewards") or {}
    scalars: dict[str, Any] = {}
    length = rollout_metrics.get("length_penalty") or {}
    for name in (
        "eligible_groups", "eligible_responses", "length_only_groups", "penalized_responses",
        "raw_reward_mean", "training_reward_mean", "penalty_mean",
    ):
        if _finite_or_none(length.get(name)) is not None:
            scalars[f"reward/length_penalty/{name}"] = length[name]
    if _finite_or_none(rewards.get("mean")) is not None:
        scalars["reward/mean"] = rewards["mean"]
    if _finite_or_none(rewards.get("std")) is not None:
        scalars["reward/std"] = rewards["std"]
    if rewards.get("zero_variance_groups") is not None:
        scalars["reward/zero_variance_groups"] = rewards["zero_variance_groups"]
    group_evidence = rewards.get("per_group")
    per_group = group_evidence or []
    if group_evidence is not None:
        scored = sum(group.get("num_rewards", 0) for group in per_group)
        scalars["reward/scored"] = scored
        num_rollouts = rollout_metrics.get("eligible_rollouts", rollout_metrics.get("num_rollouts"))
        if num_rollouts is not None:
            scalars["reward/missing"] = num_rollouts - scored
            if num_rollouts:
                scalars["reward/missing_ratio"] = (num_rollouts - scored) / num_rollouts
    num_groups = rollout_metrics.get("eligible_groups", rollout_metrics.get("num_groups"))
    zero_variance_groups = rewards.get("zero_variance_groups")
    if zero_variance_groups is not None and num_groups:
        scalars["reward/zero_variance_ratio"] = zero_variance_groups / num_groups
    # Keep genuine zero rewards among the scored siblings.
    stuck = [
        group["mean"]
        for group in per_group
        if group.get("num_rewards") and group.get("std") == 0.0
        and _finite_or_none(group.get("mean")) is not None
    ]
    if stuck:
        scalars["reward/zero_variance_mean_reward"] = sum(stuck) / len(stuck)
    zero_reward_groups = sum(
        1
        for group in per_group
        if group.get("num_rewards")
        and group.get("rewards")
        and all(value == 0.0 for value in group["rewards"])
    )
    if group_evidence is not None and num_groups:
        scalars["reward/zero_reward_group_ratio"] = zero_reward_groups / num_groups
    values = [value for group in per_group for value in (group.get("rewards") or [])]
    if values:
        scalars["reward/pass_rate"] = sum(1 for value in values if value > 0.0) / len(values)
    success = rollout_metrics.get("success") or {}
    if success.get("known") is not None:
        scalars["reward/success_known"] = success["known"]
    if success.get("unknown") is not None:
        scalars["reward/success_unknown"] = success["unknown"]
    if _finite_or_none(success.get("coverage")) is not None:
        scalars["reward/success_coverage"] = success["coverage"]
    if _finite_or_none(success.get("rate")) is not None:
        scalars["reward/success_rate"] = success["rate"]
    signals = rollout_metrics.get("signals")
    if signals is not None:
        for field in (
            "positive",
            "score_eligible",
            "scored_eligible",
            "positive_eligible",
            "multi_scored_groups",
            "multi_scored_zero_variance_groups",
            "answer_extraction_observed",
            "answer_extracted",
        ):
            scalars[f"reward/{field}"] = signals[field]
        # Older journals did not record admission. Missing is distinct from zero.
        if "accepted_trajectories" in signals:
            scalars["reward/accepted_trajectories"] = signals["accepted_trajectories"]
        scalars["reward/missing_eligible"] = signals["score_eligible"] - signals["scored_eligible"]
        for numerator, denominator, ratio in (
            ("scored_eligible", "score_eligible", "scored_eligible_ratio"),
            ("positive_eligible", "scored_eligible", "positive_eligible_ratio"),
            ("multi_scored_zero_variance_groups", "multi_scored_groups", "multi_scored_zero_variance_ratio"),
            ("answer_extracted", "answer_extraction_observed", "answer_extracted_ratio"),
        ):
            if population := signals[denominator]:
                scalars[f"reward/{ratio}"] = signals[numerator] / population
    return scalars


def admission_scalars(*, accepted: int, excluded: int, pending: int) -> dict[str, int | float]:
    """The step's admission closure (accepted/excluded/pending) and ratios."""
    scalars: dict[str, int | float] = {
        "admission/accepted": accepted,
        "admission/excluded": excluded,
        "admission/pending": pending,
    }
    total = accepted + excluded + pending
    if total:
        scalars["admission/accepted_ratio"] = accepted / total
        scalars["admission/excluded_ratio"] = excluded / total
    return scalars


def rollout_block_scalars(rollout_metrics: Mapping[str, Any]) -> dict[str, int | float]:
    """Project the independently enabled rollout probe without traversing token summaries."""
    return {
        key: value
        for key, value in (rollout_metrics.get("block_metrics") or {}).items()
        if _finite_or_none(value) is not None
    }


def rollout_scalars(
    rollout_metrics: Mapping[str, Any],
    *,
    status_counts: Mapping[str, int] | None,
    block_metrics: bool = True,
    optimizer_updated: bool | None = None,
    phase_seconds: Mapping[str, float] | None = None,
    policy_age: int | None = None,
) -> dict[str, int | float]:
    """Rollout token/finish/truncation/policy-version evidence.

    Statuses come from the summary when raw groups were not attached.
    Earlier summaries may lack that histogram. Empty token statistics are
    omitted. Turn lengths and trajectory lengths use their respective
    observation counts.
    """
    scalars = rollout_block_scalars(rollout_metrics) if block_metrics else {}
    num_rollouts = rollout_metrics.get("num_rollouts")
    for reason, count in rollout_metrics.get("excluded_by_reason", {}).items():
        scalars[f"admission/excluded_{reason}"] = count
    for field in ("num_groups", "num_rollouts", "eligible_groups", "eligible_rollouts"):
        value = rollout_metrics.get(field)
        if value is not None:
            scalars[f"rollout/{field}"] = value
    tokens = rollout_metrics.get("response_tokens") or {}
    for source, exported in (
        ("min", "rollout/response_tokens_min"),
        ("max", "rollout/response_tokens_max"),
        ("mean", "rollout/response_tokens_mean"),
        ("p50", "rollout/response_tokens_p50"),
        ("p90", "rollout/response_tokens_p90"),
        ("p99", "rollout/response_tokens_p99"),
    ):
        value = tokens.get(source)
        if value is not None:
            scalars[exported] = value
    duplicates = rollout_metrics.get("duplicate_rollouts") or {}
    if duplicates.get("count") is not None:
        scalars["rollout/duplicate_rollouts_count"] = duplicates["count"]
    if duplicates.get("ratio") is not None:
        scalars["rollout/duplicate_rollouts_ratio"] = duplicates["ratio"]
    for k, value in (rollout_metrics.get("pass_at_k") or {}).items():
        if _finite_or_none(value) is not None:
            scalars[f"rollout/pass_at_{k}"] = value
    for section, count_key, ratio_key in (
        ("truncated", "rollout/truncated_count", "rollout/truncated_ratio"),
        ("empty_text", "rollout/empty_text_count", "rollout/empty_text_ratio"),
    ):
        block = rollout_metrics.get(section) or {}
        if block.get("count") is not None:
            scalars[count_key] = block["count"]
        if block.get("ratio") is not None:
            scalars[ratio_key] = block["ratio"]
    finish_reasons = rollout_metrics.get("finish_reasons") or {}
    turns = sum(finish_reasons.values())
    for reason, count in finish_reasons.items():
        scalars[f"rollout/finish_{reason}"] = count
        if turns:
            scalars[f"rollout/finish_{reason}_ratio"] = count / turns
    versions = rollout_metrics.get("policy_versions") or {}
    for source, exported in (("min", "rollout/policy_version_min"), ("max", "rollout/policy_version_max")):
        value = versions.get(source)
        if value is not None:
            scalars[exported] = value
    signals = rollout_metrics.get("signals")
    if signals is not None:
        for field in (
            "num_turns",
            "sampled_trajectories",
            "length_excluded",
            "completed_eligible",
            "duplicate_sampled_trajectories",
        ):
            scalars[f"rollout/{field}"] = signals[field]
        for percentile, value in signals["trajectory_tokens"].items():
            if value is not None:
                scalars[f"rollout/trajectory_tokens_{percentile}"] = value
        for k, count in signals["pass_at_k_groups"].items():
            scalars[f"rollout/pass_at_{k}_groups"] = count
        if signals["score_eligible"]:
            scalars["rollout/completed_eligible_ratio"] = signals["completed_eligible"] / signals["score_eligible"]
        if signals["sampled_trajectories"]:
            scalars["rollout/duplicate_sampled_trajectory_ratio"] = (
                signals["duplicate_sampled_trajectories"] / signals["sampled_trajectories"]
            )
        if status_counts is None:
            status_counts = signals["statuses"]
    if status_counts is not None:
        for status, count in status_counts.items():
            scalars[f"rollout/status_{status}"] = count
            if num_rollouts:
                scalars[f"rollout/status_{status}_ratio"] = count / num_rollouts
    if optimizer_updated is not None:
        # 0 is an empty step; the controller keeps the streak.
        scalars["rollout/optimizer_updated"] = 1.0 if optimizer_updated else 0.0
    if policy_age is not None:
        scalars["rollout/policy_age"] = policy_age
    for phase, seconds in (phase_seconds or {}).items():
        if _finite_or_none(seconds) is not None:
            scalars[f"rollout/phase_{phase}_seconds"] = seconds
    return scalars


def status_counts(groups: Any) -> dict[str, int]:
    """Per-``RolloutStatus`` rollout histogram over the raw resolved groups."""
    counts: dict[str, int] = {}
    for group in groups:
        if not isinstance(group, RolloutGroup):
            raise TypeError(f"status_counts expects RolloutGroup records, got {type(group).__name__}")
        for rollout in group.rollouts:
            status = rollout.status
            value = status.value if isinstance(status, RolloutStatus) else str(status)
            counts[value] = counts.get(value, 0) + 1
    return counts


def eval_scalars(record: Mapping[str, Any]) -> dict[str, Any]:
    """Project one fixed-evaluation record to ``eval/*`` scalars.

    Covers the summary (mean/std/scored/expected/zero-variance) and, when a
    comparison exists, the paired reward delta and bootstrap CI. Undefined
    (``None``) values — e.g. a delta over zero paired samples — are omitted,
    and every float passes the finite exit gate.
    """
    scalars: dict[str, Any] = {}
    if _finite_or_none(record.get("mean_reward")) is not None:
        scalars["eval/mean_reward"] = record["mean_reward"]
    sample_ids = record.get("sample_ids")
    if sample_ids is not None:
        scalars["eval/num_samples"] = len(sample_ids)
    for source, exported in (("scored_rewards", "eval/scored_rewards"), ("expected_rewards", "eval/expected_rewards")):
        value = record.get(source)
        if value is not None:
            scalars[exported] = value
    summary = record.get("summary") or {}
    # Historical panels did not emit truncation or paired counts. Replaying
    # their original summaries must not require extra scalar series.
    if summary.get("eligible_rollouts") is not None:
        truncated = summary.get("truncated") or {}
        for name, value in (
            ("eligible_rollouts", summary["eligible_rollouts"]),
            ("eligible_groups", summary.get("eligible_groups")),
            ("truncated_count", truncated.get("count")),
            ("truncated_ratio", truncated.get("ratio")),
            ("num_reward_samples", (record.get("comparison") or {}).get("num_reward_samples")),
        ):
            if _finite_or_none(value) is not None:
                scalars[f"eval/{name}"] = value
    rewards = summary.get("rewards") or {}
    if _finite_or_none(rewards.get("std")) is not None:
        scalars["eval/reward_std"] = rewards["std"]
    if rewards.get("zero_variance_groups") is not None:
        scalars["eval/zero_variance_groups"] = rewards["zero_variance_groups"]
    comparison = record.get("comparison")
    if comparison:
        if comparison.get("baseline_policy_version") is not None:
            scalars["eval/baseline_policy_version"] = comparison["baseline_policy_version"]
        reward_mean = comparison.get("reward_mean") or {}
        if _finite_or_none(reward_mean.get("mean_delta")) is not None:
            scalars["eval/delta_mean"] = reward_mean["mean_delta"]
        ci = comparison.get("bootstrap_ci") or {}
        if _finite_or_none(ci.get("lower")) is not None:
            scalars["eval/delta_ci_low"] = ci["lower"]
        if _finite_or_none(ci.get("upper")) is not None:
            scalars["eval/delta_ci_high"] = ci["upper"]
    return scalars
