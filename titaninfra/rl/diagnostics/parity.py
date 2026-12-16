"""Gate packed behavior vs. trainer FP32 logprobs before the optimizer step."""

from typing import Any

import torch
import torch.distributed as dist

from titaninfra.rl.config import RolloutParityConfig
from titaninfra.rl.diagnostics.logprob_ulp import logprob_ulp_metrics


def check_parity(
    config: RolloutParityConfig,
    trainer: torch.Tensor,
    behavior: torch.Tensor,
    mask: torch.Tensor,
    *,
    sequence_ids: torch.Tensor | None = None,
) -> dict[str, Any]:
    if config.mode == "off":
        return {}
    result = logprob_ulp_metrics(trainer, behavior, mask, sequence_ids=sequence_ids)
    if not result["count"]:
        raise ValueError("empty parity mask: no behavior tokens to verify")
    mismatch = mask & (trainer.view(torch.int32) != behavior.view(torch.int32))
    diff = (trainer.detach()[mask].double() - behavior.detach()[mask].double()).abs()
    quantiles = torch.quantile(diff, diff.new_tensor([0.5, 0.95, 0.99])).tolist()
    result["abs_diff"].update(zip(("p50", "p95", "p99"), quantiles, strict=True))
    report = {
        "mode": config.mode,
        "mismatches": int(mismatch.sum()),
        "first_positions": mismatch.nonzero().flatten()[:8].tolist(),
        "exceed_fraction": float((diff > config.abs_tolerance).double().mean()),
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
    if failed:
        raise ValueError(f"parity failed {failed}: {report}, count={result['count']}, "
                         f"ulp={result['ulp']}, abs_diff={result['abs_diff']}, limits={config}")
    return result


def drain_checked(observer: Any) -> dict[str, Any]:
    """Keep all trainer ranks out of optimizer collectives if any rank fails."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return observer.drain()
    error = None
    try:
        result = observer.drain()
    except Exception as exc:
        error = f"rank {dist.get_rank()}: {exc}"
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise ValueError(f"distributed logprob parity failed: {errors}")
    return result
