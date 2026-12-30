"""Gate packed behavior vs. trainer FP32 logprobs before the optimizer step."""

from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist

from titaninfra.config import RolloutParityConfig
from titaninfra.rl.diagnostics.logprob_ulp import logprob_ulp_metrics
from titaninfra.rl.diagnostics.response_origin import PackedResponseSpan


class _EmptyParityMask(ValueError):
    """A fully observed padding column is eligible only for distributed count reconciliation."""

    def __init__(self, metrics: dict[str, Any]) -> None:
        super().__init__("empty parity mask: no behavior tokens to verify")
        self.metrics = metrics


def check_parity(
    config: RolloutParityConfig,
    trainer: torch.Tensor,
    behavior: torch.Tensor,
    mask: torch.Tensor,
    *,
    sequence_ids: torch.Tensor | None = None,
    response_spans: Sequence[PackedResponseSpan] = (),
) -> dict[str, Any]:
    if config.mode == "off":
        return {}
    result = logprob_ulp_metrics(trainer, behavior, mask, sequence_ids=sequence_ids)
    if not result["count"]:
        raise _EmptyParityMask(result)
    mismatch = mask & (trainer.view(torch.int32) != behavior.view(torch.int32))
    delta = trainer.detach()[mask].double() - behavior.detach()[mask].double()
    diff = delta.abs()
    quantiles = torch.quantile(diff, diff.new_tensor([0.5, 0.95, 0.99])).tolist()
    result["abs_diff"].update(zip(("p50", "p95", "p99"), quantiles, strict=True))
    valid_positions = mask.nonzero().flatten()
    above = diff > config.abs_tolerance
    first_above = above.nonzero().flatten()
    drift_by_version: dict[int, list[float]] = {}
    ages_by_version: dict[int, dict[int | None, int]] = {}

    def point(effective_index: int) -> dict[str, Any]:
        packed_index = int(valid_positions[effective_index])
        signed = float(delta[effective_index])
        sequence_index = int(sequence_ids[packed_index]) if sequence_ids is not None else None
        origin = next((span for span in response_spans if span.start <= packed_index < span.stop), None)
        result = {
            "packed_index": packed_index,
            "sequence_index": sequence_index,
            "abs_diff": abs(signed),
            "signed_diff": signed,
            "request_id": origin.request_id if origin is not None else None,
            "response_offset": packed_index - origin.start if origin is not None else None,
        }
        if origin is not None:
            result.update(
                turn_index=origin.turn_index,
                segment_index=origin.segment_index,
                token_offset=packed_index - origin.start,
                behavior_version=origin.behavior_version,
                policy_age=origin.policy_age,
            )
        return result

    # Keep numeric disagreement and staleness as distinct summaries. Both are
    # keyed by the behavior version that produced the response token.
    for packed_index, signed in zip(valid_positions.tolist(), delta.tolist(), strict=True):
        origin = next((span for span in response_spans if span.start <= packed_index < span.stop), None)
        if origin is None or origin.behavior_version is None:
            continue
        drift_by_version.setdefault(origin.behavior_version, []).append(abs(signed))
        ages = ages_by_version.setdefault(origin.behavior_version, {})
        ages[origin.policy_age] = ages.get(origin.policy_age, 0) + 1

    report = {
        "mode": config.mode,
        "mismatches": int(mismatch.sum()),
        "first_positions": mismatch.nonzero().flatten()[:8].tolist(),
        "exceed_fraction": float(above.double().mean()),
        # Indices refer to the rank-local concatenated packed vector.
        "first_above_tolerance": point(int(first_above[0])) if first_above.numel() else None,
        "max_abs_difference": point(int(diff.argmax())),
        "numeric_drift_by_behavior_version": {
            str(version): {
                "count": len(values),
                "mean_abs_diff": sum(values) / len(values),
                "max_abs_diff": max(values),
                "exceed_fraction": sum(value > config.abs_tolerance for value in values) / len(values),
            }
            for version, values in sorted(drift_by_version.items())
        },
        "policy_age_by_behavior_version": {
            str(version): {
                "unknown" if age is None else str(age): count
                for age, count in sorted(ages.items(), key=lambda item: -1 if item[0] is None else item[0])
            }
            for version, ages in sorted(ages_by_version.items())
        },
    }
    result["parity"] = report
    if config.mode == "bitwise":
        failed = ["mismatches"] if report["mismatches"] else []
    else:
        observed = {
            "max_ulp": result["ulp"]["max"],
            "max_mean_abs_diff": result["abs_diff"]["mean"],
            "max_exceed_fraction": report["exceed_fraction"],
        }
        failed = [key for key, value in observed.items() if value > getattr(config, key)]
    if config.mode == "report":
        # Keep raw counts for token-weighted comparison across uneven ranks.
        # Invalid inputs and response provenance still fail before commit.
        report["native_limit_failures"] = failed
    elif failed:
        raise ValueError(f"parity failed {failed}: {report}, count={result['count']}, "
                         f"ulp={result['ulp']}, abs_diff={result['abs_diff']}, limits={config}")
    return result


def drain_checked(observer: Any, *, expected_tokens: int | None = None) -> dict[str, Any]:
    """Agree on parity and the full packed token count before entering optimizer collectives."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return observer.drain()
    error = None
    result = None
    try:
        result = observer.drain()
    except _EmptyParityMask as exc:
        result = exc.metrics
    except Exception as exc:
        error = f"rank {dist.get_rank()}: {exc}"
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, (result["count"] if result else 0, expected_tokens, error))
    errors = [error for _, _, error in reports if error]
    if errors:
        raise ValueError(f"distributed logprob parity failed: {errors}")
    total = sum(count for count, _, _ in reports)
    if total == 0:
        raise ValueError("empty parity mask across all ranks")
    if any(expected != expected_tokens for _, expected, _ in reports) or (
        expected_tokens is not None and total != expected_tokens
    ):
        raise ValueError(f"distributed logprob parity token count mismatch: {reports}")
    return {**result, "global_count": total}
