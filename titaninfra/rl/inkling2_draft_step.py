"""Independent DSpark optimizer step for detached Inkling policy features."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
import torch.distributed as dist

from titaninfra.rl.draft_supervision import build_draft_targets, draft_depth_loss_sums
from titaninfra.rl.inkling2_dspark import INKLING2_TARGET_TAPS, packed_draft_batch


@dataclass(frozen=True, slots=True)
class DraftRows:
    """One packed microbatch with already admitted actions and causal target taps."""

    labels: torch.Tensor
    action_mask: torch.Tensor
    document_ids: torch.Tensor
    turn_ids: torch.Tensor
    positions: torch.Tensor
    taps: torch.Tensor


def _select_anchors(rows, *, device, hidden, block_size, limit, per_document=None):
    integer_rows = (rows.labels, rows.document_ids, rows.turn_ids, rows.positions)
    if (
        rows.labels.ndim != 1
        or any(t.shape != rows.labels.shape or t.dtype != torch.long for t in integer_rows)
        or rows.action_mask.shape != rows.labels.shape
        or rows.action_mask.dtype != torch.bool
        or rows.taps.shape != (rows.labels.numel(), len(INKLING2_TARGET_TAPS), hidden)
        or not rows.taps.is_floating_point()
        or any(t.device != device for t in (*integer_rows, rows.action_mask, rows.taps))
    ):
        raise ValueError("invalid aligned packed rows for the draft step")
    if ((rows.labels < 0) & rows.action_mask).any():
        raise ValueError("admitted draft actions must have nonnegative labels")

    targets = build_draft_targets(
        rows.labels, rows.action_mask, rows.document_ids, rows.turn_ids, block_size=block_size
    )
    eligible = targets.valid_mask[:, 0].nonzero().flatten()
    if per_document is not None:
        if type(per_document) is not int or not 1 <= per_document <= 32:
            raise ValueError("anchors_per_document must be an integer in [1, 32]")

        # Packed document IDs are contiguous. Evaluate the same endpoint or
        # midpoint rule as the microbatch selector within each document.
        _, sizes = rows.document_ids[eligible].unique_consecutive(return_counts=True)
        starts = sizes.cumsum(0) - sizes
        sizes = sizes[:, None]
        quotas = sizes.clamp_max(per_document)
        slots = torch.arange(per_document, device=device)
        offsets = slots * (sizes - 1) // (quotas - 1).clamp_min(1)
        offsets = torch.where(quotas == 1, (sizes - 1) // 2, offsets)
        selected = (starts[:, None] + offsets)[slots < quotas]
        if selected.numel() > limit:
            raise ValueError(
                f"per-document draft selection needs {selected.numel()} anchors, "
                f"exceeding anchors_per_microbatch={limit}"
            )
        return eligible[selected], targets

    count = min(limit, eligible.numel())
    if count == 1:
        midpoint = (eligible.numel() - 1) // 2
        anchors = eligible[midpoint : midpoint + 1]
    elif count > 1:
        offsets = torch.arange(count, device=device) * (eligible.numel() - 1) // (count - 1)
        anchors = eligible[offsets]
    else:
        anchors = eligible
    return anchors, targets


def _check_peer_failure(error, *, device, dp_degree, group):
    if dp_degree > 1:
        failed = torch.tensor(int(error is not None), device=device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
        if failed.item() and error is None:
            raise RuntimeError("DSpark step failed on another draft rank")
    if error is not None:
        raise error


# Strict replay checks one small collective and one large collective. The
# synchronous host reads are deliberately absent from throughput runs.
DRAFT_GRADIENT_PROBES = ("fuse_weight", "layers.0.mlp.down_proj.weight")


def _gradient_digest(grad):
    data = grad.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data).hexdigest()


@torch.enable_grad()
def train_draft_step(
    decoder,
    optimizer,
    rows: list[DraftRows],
    *,
    embed_weight,
    embed_norm_weight,
    lm_head_weight,
    config,
    group=None,
    gradient_probes: tuple[str, ...] = (),
    audit_post_clip_norm: bool = False,
    loss_reference=None,
) -> dict[str, float | int | str]:
    """Train a replicated draft once over the selected anchors in the DP group.

    Each configured depth receives an equal share of mtp_scale, including
    depths with zero supervision. Only the draft optimizer owns this step.
    Each depth's count and eligible_count are DP-global. Anchor coverage is
    their ratio, or zero when that depth has no eligible anchors.
    """
    degree = 1
    if dist.is_initialized():
        degree = dist.get_world_size(group)
    elif group is not None:
        raise ValueError("a draft group requires initialized torch.distributed")
    if degree < 1:
        raise ValueError("current rank must belong to the draft group")

    parameters = tuple(p for p in decoder.parameters() if p.requires_grad)
    if not parameters:
        raise ValueError("drafter has no trainable parameters")
    device = parameters[0].device
    block_size = decoder.block_size
    depths = block_size - 1
    limit, chunk_size = config.anchors_per_microbatch, config.anchor_chunk_size
    per_document = getattr(config, "anchors_per_document", None)
    scale, max_norm = config.mtp_scale, config.max_grad_norm
    shared_weights = (embed_weight, embed_norm_weight, lm_head_weight)
    loss_args = dict(
        embed_weight=embed_weight.detach(),
        embed_norm_weight=embed_norm_weight.detach(),
        lm_head_weight=lm_head_weight.detach(),
    )

    anchor_counts = torch.zeros((2, depths), dtype=torch.long, device=device)
    counts, eligible_counts = anchor_counts.unbind()
    selected = []
    error = None
    try:
        if (
            depths < 1
            or type(limit) is not int
            or not 1 <= limit <= 64
            or type(chunk_size) is not int
            or not 1 <= chunk_size <= min(limit, 32)
            or any(isinstance(x, bool) or not math.isfinite(x) or x <= 0 for x in (scale, max_norm))
        ):
            raise ValueError("invalid DSpark step configuration")
        watched = {}
        if gradient_probes:
            watched = {p: name for name, p in decoder.named_parameters() if name in gradient_probes and p.requires_grad}
            if len(watched) != len(gradient_probes):
                raise ValueError("expected all requested draft gradient probes to be present and trainable")
        owned = [p for param_group in optimizer.param_groups for p in param_group["params"]]
        if len(owned) != len(parameters) or {id(p) for p in owned} != {id(p) for p in parameters}:
            raise ValueError("draft optimizer must own exactly the draft trainable parameters")
        if any(t.device != device or t.layout != torch.strided for t in (*parameters, *shared_weights)):
            raise ValueError("draft parameters and target weights must be dense tensors on the same device")
        shared_storage = {t.untyped_storage().data_ptr() for t in shared_weights}
        if any(p.untyped_storage().data_ptr() in shared_storage for p in parameters):
            raise ValueError("draft parameters must not share storage with target-policy weights")
        for microbatch in rows:
            anchors, targets = _select_anchors(
                microbatch,
                device=device,
                hidden=decoder.hidden,
                block_size=block_size,
                limit=limit,
                per_document=per_document,
            )
            eligible_counts += targets.counts
            if anchors.numel():
                counts += targets.valid_mask[anchors].sum(0)
                selected.append((microbatch, anchors, targets))
    except Exception as exc:
        error = exc
    _check_peer_failure(error, device=device, dp_degree=degree, group=group)
    if degree > 1:
        dist.all_reduce(anchor_counts, op=dist.ReduceOp.SUM, group=group)

    global_counts, global_eligible_counts = anchor_counts.tolist()
    metrics = {
        "mtp/loss": 0.0,
        "mtp/grad_norm": 0.0,
        "mtp/max_grad_norm": max_norm,
        "mtp/clip_coefficient": 1.0,
        "mtp/updated": 0,
    }
    for depth, (count, eligible) in enumerate(zip(global_counts, global_eligible_counts, strict=True), start=1):
        metrics[f"mtp/depth-{depth}/count"] = count
        metrics[f"mtp/depth-{depth}/eligible_count"] = eligible
        metrics[f"mtp/depth-{depth}/anchor_coverage"] = count / eligible if eligible else 0.0
        metrics[f"mtp/depth-{depth}/loss/mean"] = 0.0
    if not any(global_counts):
        return metrics

    # Compensate for the gradient average using TorchTitan's fixed depth scale.
    contribution_scale = scale * degree / depths
    denominators = counts.clamp_min(1)
    depth_sums = torch.zeros(depths, dtype=torch.float32, device=device)
    error = None
    try:
        optimizer.zero_grad(set_to_none=True)
        for microbatch, anchors, targets in selected:
            for chunk in anchors.split(chunk_size):
                batch = packed_draft_batch(
                    microbatch.labels,
                    microbatch.action_mask,
                    microbatch.document_ids,
                    microbatch.turn_ids,
                    microbatch.positions,
                    microbatch.taps,
                    chunk,
                    block_size=block_size,
                    prepared_targets=targets,
                )
                logits = decoder(batch, **loss_args)
                sums = draft_depth_loss_sums(logits, batch.targets)
                if loss_reference is not None:
                    loss_reference.observe(logits, batch.targets)
                depth_sums += sums.detach()
                ((sums / denominators).sum() * contribution_scale).backward()
                del batch, logits, sums
    except Exception as exc:
        error = exc
    _check_peer_failure(error, device=device, dp_degree=degree, group=group)

    if degree > 1:
        dist.all_reduce(depth_sums, op=dist.ReduceOp.SUM, group=group)
    if degree > 1 or watched:
        for parameter in parameters:
            if parameter.grad is None:
                if degree == 1:
                    if parameter in watched:
                        raise ValueError("missing local draft gradient for strict replay")
                    continue
                parameter.grad = torch.zeros_like(parameter)
            if parameter in watched:
                metrics[f"mtp/gradient/{watched[parameter]}/local_sha256"] = _gradient_digest(parameter.grad)
            if degree > 1:
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM, group=group)
            if parameter in watched:
                metrics[f"mtp/gradient/{watched[parameter]}/sum_sha256"] = _gradient_digest(parameter.grad)
            if degree > 1:
                parameter.grad.div_(degree)
    depth_means = (depth_sums / denominators).tolist()
    if not all(math.isfinite(mean) for mean in depth_means):
        raise FloatingPointError("non-finite DSpark loss")
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
    if audit_post_clip_norm:
        with torch.no_grad():
            norms = [torch.linalg.vector_norm(parameter.grad, dtype=torch.float64) for parameter in parameters]
            metrics["mtp/post_clip_grad_norm"] = torch.linalg.vector_norm(torch.stack(norms)).item()
            metrics["mtp/post_clip_grad_tensors"] = len(norms)
    for parameter, name in watched.items():
        metrics[f"mtp/gradient/{name}/clipped_sha256"] = _gradient_digest(parameter.grad)
    optimizer.step()
    # Mirror clip_grad_norm_'s clamped multiplier without rescanning the gradients.
    metrics["mtp/clip_coefficient"] = torch.clamp(max_norm / (grad_norm + 1e-6), max=1.0).item()
    for depth, mean in enumerate(depth_means, start=1):
        metrics[f"mtp/depth-{depth}/loss/mean"] = mean
    metrics.update({"mtp/loss": scale * sum(depth_means) / depths, "mtp/grad_norm": grad_norm.item(), "mtp/updated": 1})
    return metrics
