"""Offline, same-policy Mini GRPO precision from native RLTrainer receipts.

Use --manifest for a run manifest, or --metrics for one attempt's metrics.jsonl.
For compatible linear archives, --attempt-dir also replays Lance admission and
shifted masks. Native R3 rollouts cannot be serialized to Lance in this format.
No prompt, request ID, action text or per-token vector enters the output.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from titaninfra.config import RolloutParityConfig
from titaninfra.diagnostics.score_drift import routine_verdict
from titaninfra.rl.diagnostics.metrics_projection import logprob_ulp_scalars
from titaninfra.rl.diagnostics.train_metrics import combine_rank_metrics

if TYPE_CHECKING:
    from titaninfra.rl.diagnostics.lance_records import LanceDraw

_ULP = "diagnostics/logprob_ulp"
_COUNT = "batch/num_loss_tokens"
_AGES = "batch/loss_tokens_by_policy_age"
_CLIP = "loss/ratio_clipped_frac"
_STRICT = RolloutParityConfig(mode="native")
_FIELDS = {
    "count": "ulp_tokens",
    "mae": "logprob_abs_diff_mean",
    "max_abs": "logprob_abs_diff_max",
    "over_0_1": "logprob_over_0_1_count",
    "over_0_1_fraction": "logprob_over_0_1_fraction",
    "mean_excess": "logprob_over_0_1_excess_mean",
    "max_excess": "logprob_over_0_1_excess_max",
    "kl_k3_mean": "kl_k3_mean",
    "pooled_ess_fraction": "logprob_ess_fraction",
}


def _count(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer count")
    return value


def _finite(value: float) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Missing, negative or nonfinite precision observation")
    return value


def _rank_reference(rank: Mapping, version: int) -> list[str]:
    """Reconstruct default native limits without making them a global verdict."""
    n = _count(rank["count"])
    if not n:
        return []
    parity = rank["parity"]
    origins = parity["numeric_drift_by_behavior_version"]
    if (
        parity["mode"] not in ("native", "report")
        or set(origins) != {str(version)}
        or _count(origins[str(version)]["count"]) != n
    ):
        raise ValueError("Missing native same-policy origin coverage")
    ages = parity["policy_age_by_behavior_version"]
    if (
        set(ages) != {str(version)}
        or set(ages[str(version)]) - {"unknown", "0"}
        or sum(map(_count, ages[str(version)].values())) != n
    ):
        raise ValueError("Inconsistent packed origin ages")
    if any(_count(rank[key]["nonfinite_count"]) for key in ("kl", "importance_ratio")):
        raise ValueError("Nonfinite ratio or K3 observation")
    diff = rank["abs_diff"]
    hits = _count(diff["over_0_1_count"])
    maximum = _finite(diff["max"])
    mae = _finite(diff["mean"])
    excess = _finite(diff["over_0_1_excess_sum"])
    if hits > n or bool(hits) != (maximum > 0.1) or bool(hits) != (excess > 0) or mae > maximum:
        raise ValueError("Invalid action tail counts or magnitude")
    observed = {
        "max_ulp": _finite(rank["ulp"]["max"]),
        "max_mean_abs_diff": mae,
        "max_exceed_fraction": hits / n,
    }
    if parity["mode"] == "report":
        failed = parity.get("native_limit_failures")
        if not isinstance(failed, list) or set(failed) - observed.keys() or len(set(failed)) != len(failed):
            raise ValueError("Invalid or missing reported native limits")
    return [key for key, value in observed.items() if value > getattr(_STRICT, key)]


def _update(metrics: Mapping, version: int, trainer_ranks: int) -> tuple[list, float | None, dict]:
    records = metrics["per_rank"]
    if len(records) != trainer_ranks:
        raise ValueError("Incomplete trainer rank coverage")
    combined = combine_rank_metrics(records)
    if combined["nonfinite_keys"] or metrics.get("nonfinite_keys"):
        raise ValueError("Nonfinite native trainer metric")
    for key in (_ULP, _COUNT, _AGES, _CLIP):
        if key in combined["rank_local_keys"] or metrics.get(key) != combined.get(key):
            raise ValueError(f"Inconsistent rank coverage or aggregation for {key}")
    if not {_ULP, _COUNT, _AGES}.issubset(combined):
        raise ValueError("Missing packed parity or policy-age evidence")
    ranks = combined[_ULP]
    total = sum(_count(rank["count"]) for rank in ranks)
    if not total or any(_count(n) != total for n in combined[_COUNT]):
        raise ValueError("Packed loss denominator disagrees with observed tokens")
    if any(age != {"0": total} for age in combined[_AGES]):
        raise ValueError("Policy age must be zero for all observed tokens")
    failures = {}
    recorded = {}
    modes = set()
    for index, rank in enumerate(ranks):
        if trainer_ranks > 1 and _count(rank["global_count"]) != total:
            raise ValueError("Distributed parity token count mismatch")
        reasons = _rank_reference(rank, version)
        if reasons:
            failures[str(index)] = reasons
        if rank["count"]:
            modes.add(rank["parity"]["mode"])
            if failed := rank["parity"].get("native_limit_failures"):
                recorded[str(index)] = failed
    if len(modes) != 1:
        raise ValueError("Inconsistent parity modes across trainer ranks")

    # The trainer already normalized each local clip contribution by global D.
    # This is ratio clipping, not TIS or the binding branch of the objective.
    clip = None
    if _CLIP in combined:
        if any(_CLIP not in r.get("prenormalized_metric_keys", ()) for r in records):
            raise ValueError("Missing ratio clip normalization")
        clip = _finite(combined[_CLIP])
        if clip > 1 + 1e-6 or any(_finite(r[_CLIP]) > r[_ULP]["count"] / total + 1e-6 for r in records):
            raise ValueError("Invalid ratio clip fraction")
    return (
        ranks,
        clip,
        dict(
            parity_mode=modes.pop(),
            strict_native_rank_failures=failures,
            recorded_limit_failures=recorded,
        ),
    )


def _pool(ranks: list, clip: float | None) -> dict:
    scalars = logprob_ulp_scalars(ranks)
    summary = {key: _finite(scalars.get(f"train/{value}")) for key, value in _FIELDS.items()}
    summary["routine_reference"] = routine_verdict(
        summary["mae"], summary["max_excess"], over=summary["over_0_1"], count=summary["count"]
    )
    summary["ratio_clipped_fraction"] = clip
    return summary


def mini_image_precision(
    records: Iterable[Mapping], *, trainer_ranks: int, draws: Iterable[LanceDraw] | None = None
) -> dict:
    """Pool each active token once, including updates separated by empty draws.

    Supply ordered step_results or rl_step records from a single attempt.
    Only the latter carry the attempt identity needed for a Lance cross-check.
    A failed optimizer or publication is outside the committed population.
    """
    rows = list(records)
    if not rows or not _count(trainer_ranks):
        raise ValueError("A nonempty attempt and trainer ranks are required")
    journal = "event" in rows[0]
    if draws is not None and not journal:
        raise ValueError("Lance requires the matching rl_step journal")
    by_step = []
    pooled = []
    clipped = []
    attempts = cuts = generated = updates = 0
    last_serial = last_version = None
    for row in rows:
        if journal and (row["event"] != "rl_step" or any(row[key] != rows[0][key] for key in ("run_id", "attempt"))):
            raise ValueError("Mixed journal attempts")
        serial = _count(row["rl/step_serial" if journal else "index"])
        version = _count(row["committed_version"])
        updated = row["optimizer_updated"]
        admission = row["admission"] if journal else row
        accepted = _count(admission["accepted"])
        if (
            row["state"] != "committed"
            or row["error"] is not None
            or _count(admission["pending"])
            or updated is not bool(accepted)
            or version < int(updated)
            or (last_serial is not None and (serial != last_serial + 1 or version != last_version + int(updated)))
        ):
            raise ValueError("Expected consecutive committed draws and policy versions")
        last_serial, last_version = serial, version
        rollout = row["rollout_metrics"]
        count = _count(rollout["num_rollouts"])
        cut = _count(rollout["truncated"]["count"])
        if (
            _count(admission["excluded"]) + accepted != count
            or _count(rollout["eligible_rollouts"]) != count - cut
            or accepted > count - cut
            or (count and _count(rollout["signals"]["accepted_trajectories"]) != accepted)
        ):
            raise ValueError("Invalid admission or whole-trajectory truncation accounting")
        attempts += count
        cuts += cut
        generated += _count(rollout["generated_tokens"])
        step = dict(serial=serial, committed_version=version, accepted=accepted, truncated=cut, precision=None)
        by_step.append(step)
        if not updated:
            if row["training_metrics"]:
                raise ValueError("Unexpected training metrics on an empty draw")
            continue
        if row.get("policy_age", 0) != 0:
            raise ValueError("Stale policy update")
        ranks, clip, limits = _update(row["training_metrics"], version - 1, trainer_ranks)
        precision = _pool(ranks, clip)
        if clip is not None:
            clipped.append(clip * precision["count"])
        pooled.extend(ranks)
        updates += 1
        step.update(
            precision=precision,
            rank_tokens=[r["count"] for r in ranks],
            **limits,
        )

    tokens = sum(rank["count"] for rank in pooled)
    clip = math.fsum(clipped) / tokens if tokens and len(clipped) == updates else None
    truncated_tokens = None
    if draws is not None:
        from titaninfra.diagnostics.source_acceptance import source_acceptance

        draws = list(draws)
        check = source_acceptance(draws, source_by_sample={}, metrics=rows)["total"]
        if check["effective_tokens"] != tokens or check["truncated_trajectories"] != cuts:
            raise ValueError("Lance shifted masks or truncation differ from native receipts")
        truncated_tokens = check["truncated_generated_tokens"]
        for draw, step in zip(draws, by_step, strict=True):
            if draw.optimizer_updated and draw.columns is not None:
                if draw.rank_loss_tokens != dict(enumerate(step["rank_tokens"])):
                    raise ValueError("Lance packed columns disagree with observed rank counts")
    return {
        "draws": len(rows),
        "updates": updates,
        "attempted_trajectories": attempts,
        "truncated_trajectories": cuts,
        "truncation_rate": cuts / attempts if attempts else None,
        "generated_tokens": generated,
        "truncated_generated_tokens": truncated_tokens,
        "mask_evidence": "lance_replay" if draws is not None else "native_summary",
        "precision": _pool(pooled, clip) if pooled else None,
        "steps": by_step,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    files = parser.add_mutually_exclusive_group(required=True)
    files.add_argument("--manifest", type=Path)
    files.add_argument("--metrics", type=Path)
    parser.add_argument("--trainer-ranks", type=int, required=True)
    parser.add_argument("--attempt-dir", type=Path)
    args = parser.parse_args()
    draws = None
    if args.manifest:
        if args.attempt_dir:
            parser.error("--attempt-dir requires --metrics")
        rows = json.loads(args.manifest.read_bytes())["step_results"]
    else:
        with args.metrics.open() as fp:
            rows = [r for r in map(json.loads, fp) if r.get("event") == "rl_step"]
        if args.attempt_dir:
            from titaninfra.rl.diagnostics.lance import read_rollout_lance

            draws = read_rollout_lance(args.attempt_dir, expected_steps=[r["rl/step_serial"] + 1 for r in rows])
    report = mini_image_precision(rows, trainer_ranks=args.trainer_ranks, draws=draws)
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
