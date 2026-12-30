"""Detached Mini draft supervision, private optimizer and committed version pairs."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from titaninfra.config import AdamWConfig, DistMuonConfig, DSparkConfig, MTPConfig
from titaninfra.config.mtp import resolve_mtp_optimizer
from titaninfra.speculative.anchors import _select_anchors
from titaninfra.speculative.checkpoint import (
    MINI_CONFIG_SHA256,
    MINI_DRAFT_SHA256,
    draft_recipe_sha256,
    draft_state_dict,
    initialize_draft_state,
    load_draft_state_dict,
)
from titaninfra.speculative.dspark import Inkling2DSparkDecoder, packed_draft_batch
from titaninfra.speculative.objective import depth_scale, draft_depth_loss_sums, weighted_draft_depth_loss_sums
from titaninfra.utils.distributed import materialize_full

if TYPE_CHECKING:
    from titaninfra.models.inkling2_loop.draft_taps import DraftTaps
    from titaninfra.optimizers.dist_muon_container import MatrixDistMuonContainer
    from titaninfra.speculative.targets import DraftTargets


class _LossReference(Protocol):
    """Optional caller-owned observer of a single draft update."""

    def observe(self, logits: torch.Tensor, targets: DraftTargets) -> None: ...

    def finish(self, *, depths: int, scale: float, device: torch.device) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class DraftRows:
    """One native microbatch with shifted labels, admitted targets and causal taps."""

    labels: torch.Tensor
    action_mask: torch.Tensor
    document_ids: torch.Tensor
    turn_ids: torch.Tensor
    positions: torch.Tensor
    taps: torch.Tensor
    loss_weights: torch.Tensor | None = None


_IGNORE_INDEX = -100
_HIDDEN_SIZE = 2304
_INTEGER_DTYPES = (torch.int32, torch.int64)


def supervised_draft_rows(
    *,
    labels: torch.Tensor,
    positions: torch.Tensor,
    padding_mask: torch.Tensor,
    taps: DraftTaps,
    loss_weights: torch.Tensor | None = None,
    mtp_target_mask: torch.Tensor | None = None,
) -> DraftRows:
    """Use the loader's shifted labels. Mask gaps split contiguous supervision.

    Input positions refer to x[i], whereas labels and weights refer to
    x[i+1]. The loader sees both positions before shifting. Its mask can
    distinguish a final label from a one-token fragment of a new document
    and preserve complete labels on independently shifted rows.
    """
    if labels.ndim != 1 or positions.shape != labels.shape or padding_mask.shape != labels.shape:
        raise ValueError("expected one aligned local Mini training row")
    if padding_mask.dtype != torch.bool:
        raise ValueError("expected a boolean padding mask")
    active = labels >= 0
    weights = None
    if loss_weights is not None:
        if loss_weights.shape != labels.shape or loss_weights.is_complex() or loss_weights.requires_grad:
            raise ValueError("expected aligned real token weights without gradients")
        weights = loss_weights.to(device=labels.device, dtype=torch.float32)
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("draft weights must be finite and nonnegative")
        active &= weights > 0
    if mtp_target_mask is None:
        # Legacy callers have only the resets visible in the shifted input.
        active[:-1] &= ~((positions[1:] == 0) & ~padding_mask[1:]).to(labels.device)
    else:
        if (
            not isinstance(mtp_target_mask, torch.Tensor)
            or isinstance(mtp_target_mask, DTensor)
            or mtp_target_mask.shape != labels.shape
            or mtp_target_mask.dtype != torch.bool
        ):
            raise ValueError("mtp_target_mask must be a local boolean tensor aligned with shifted labels")
        active &= mtp_target_mask.to(labels.device)
    spans = (~active).long().cumsum(0).masked_fill(~active, -1)
    rows = sft_draft_rows(
        labels=labels,
        positions=positions,
        padding_mask=padding_mask,
        taps=taps,
        turn_ids=spans,
        loss_weights=active,
    )
    if weights is None:
        return rows
    return replace(rows, loss_weights=weights.masked_fill(~active, 0).to(rows.labels.device))


def sft_draft_rows(
    *,
    labels: torch.Tensor,
    positions: torch.Tensor,
    padding_mask: torch.Tensor,
    taps: DraftTaps,
    loss_weights: torch.Tensor | None = None,
    turn_ids: torch.Tensor | None = None,
    single_turn: bool = False,
) -> DraftRows:
    """Adapt one local Grain microbatch in its original shifted-label order.

    Turn IDs align with labels, including the label after each input position.
    A caller may explicitly attest that every document contains one turn.
    Otherwise turn IDs are required. Use -1 for padding or unsupervised
    positions without a turn assignment. Weight zero masks a nonnegative
    label if Grain retains it, and -100 is the only supported ignore label.
    """
    from titaninfra.models.inkling2_loop.draft_taps import TARGET_LAYER_IDS, DraftTaps

    if not isinstance(taps, DraftTaps) or type(single_turn) is not bool or (single_turn and turn_ids is not None):
        raise ValueError("expected detached DraftTaps and one unambiguous turn-evidence mode")
    if turn_ids is None and not single_turn:
        raise ValueError("provide aligned turn IDs or explicitly attest single_turn")
    if (
        labels.ndim != 1
        or labels.dtype not in _INTEGER_DTYPES
        or positions.dtype not in _INTEGER_DTYPES
        or padding_mask.dtype != torch.bool
        or (turn_ids is not None and turn_ids.dtype not in _INTEGER_DTYPES)
    ):
        raise ValueError(
            "expected a local one-dimensional Grain label row, integer positions/turn IDs and bool padding"
        )
    aligned = (labels, positions, padding_mask, taps.positions, taps.padding_mask)
    aligned += tuple(value for value in (loss_weights, turn_ids) if value is not None)
    if any(value.shape != labels.shape or isinstance(value, DTensor) for value in aligned):
        raise ValueError("Grain supervision tensors must share one local packed layout")

    features = taps.features
    device = features.device
    if (
        isinstance(features, DTensor)
        or features.dtype != torch.bfloat16
        or features.shape != (labels.numel(), len(TARGET_LAYER_IDS), _HIDDEN_SIZE)
        or features.requires_grad
        or taps.positions.dtype != torch.long
        or taps.padding_mask.dtype != torch.bool
        or taps.positions.device != device
        or taps.padding_mask.device != device
    ):
        raise ValueError("expected detached local BF16 Mini taps with native position and padding metadata")

    labels = labels.to(device=device, dtype=torch.long)
    positions = positions.to(device=device, dtype=torch.long)
    padding = padding_mask.to(device=device)
    if not torch.equal(positions, taps.positions) or not torch.equal(padding, taps.padding_mask):
        raise ValueError("Grain positions or padding differ from the captured Mini taps")
    real = ~padding
    if ((labels < 0) & (labels != _IGNORE_INDEX)).any() or (padding & (labels != _IGNORE_INDEX)).any():
        raise ValueError("Grain labels must be nonnegative or ignored; all padding labels must be ignored")
    if loss_weights is None:
        active = labels >= 0
    else:
        weights = loss_weights.to(device=device)
        if weights.is_complex() or ((weights != 0) & (weights != 1)).any():
            raise ValueError("detached draft requires binary SFT loss weights")
        active = weights == 1
        if (active & ((labels == _IGNORE_INDEX) | padding)).any():
            raise ValueError("positive SFT weight on an ignored or padded label")

    # Grain resets position for each document. A nonpadding slot following
    # padding must start another document rather than continuing across it.
    starts = real & (positions == 0)
    prior_document = real[:-1] & (positions[1:] == positions[:-1] + 1)
    if (
        (real & (positions < 0)).any()
        or (real[:1] & ~starts[:1]).any()
        or (real[1:] & ~starts[1:] & ~prior_document).any()
    ):
        raise ValueError("broken Grain document position boundary")
    documents = starts.long().cumsum(0).masked_fill(padding, -1)

    if turn_ids is None:
        turns = documents
    else:
        turns = turn_ids.to(device=device, dtype=torch.long)
        if ((turns < -1) | (padding & (turns != -1)) | (active & (turns < 0))).any():
            raise ValueError("invalid Grain turn ID on a supervised or padded slot")
    return DraftRows(labels, active, documents, turns, positions, features)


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
    loss_reference: _LossReference | None = None,
) -> dict[str, float | int | str]:
    """Train a replicated draft once over the selected anchors in the DP group.

    Each configured depth receives an equal share of mtp_scale, including
    depths with zero supervision. Only the draft optimizer owns this step.
    Each depth's count and eligible_count are DP-global. Anchor coverage is
    their ratio, or zero when that depth has no eligible anchors. Supervised
    weights scale the numerator. The denominator counts positive-weight targets.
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
        # A container's aggregate group can differ from the leaves that step.
        leaves = getattr(optimizer, "optimizers", (optimizer,))
        owned = [p for leaf in leaves for param_group in leaf.param_groups for p in param_group["params"]]
        if len(owned) != len(parameters) or {id(p) for p in owned} != {id(p) for p in parameters}:
            raise ValueError("draft optimizer must own exactly the draft trainable parameters")
        if any(t.device != device or t.layout != torch.strided for t in (*parameters, *shared_weights)):
            raise ValueError("draft parameters and target weights must be dense tensors on the same device")
        shared_storage = {t.untyped_storage().data_ptr() for t in shared_weights}
        if any(p.untyped_storage().data_ptr() in shared_storage for p in parameters):
            raise ValueError("draft parameters must not share storage with target-policy weights")
        for microbatch in rows:
            weights = microbatch.loss_weights
            if weights is not None and (
                loss_reference is not None
                or weights.shape != microbatch.labels.shape
                or weights.device != device
                or weights.dtype != torch.float32
                or weights.requires_grad
                or not torch.isfinite(weights).all()
                or (weights < 0).any()
                or not torch.equal(weights > 0, microbatch.action_mask)
            ):
                raise ValueError("draft loss weights must match the active shifted labels")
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
    contribution_scale = depth_scale(scale, depths, dp_degree=degree)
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
                if microbatch.loss_weights is None:
                    sums = draft_depth_loss_sums(logits, batch.targets)
                else:
                    sums = weighted_draft_depth_loss_sums(logits, batch.targets, microbatch.loss_weights, chunk)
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


def _shared_weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    # All ranks gather the same current policy projections, including ranks
    # with no selected anchors. Never retain an initial HF copy across steps.
    with torch.no_grad():
        return {
            key: materialize_full(module.weight.detach()).detach()
            for key, module in (
                ("embed_weight", model.tok_embeddings),
                ("embed_norm_weight", model.embed_norm),
                ("lm_head_weight", model.lm_head),
            )
        }


def _optimizer_metrics(optimizer: torch.optim.AdamW | MatrixDistMuonContainer) -> dict[str, float]:
    """Read the private leaves. The aggregate container has no update rate."""
    metrics = {}
    prefix = "mtp/optimizer"
    if isinstance(optimizer, torch.optim.AdamW):
        # Preserve the schema-1 metric names for historical AdamW receipts.
        adamw = optimizer
    else:
        from torchtitan.distributed.flex_shard.dist_muon import _adjust_muon_learning_rate

        # The replicated builder binds one whole-matrix leaf and one AdamW
        # leaf. The physical trailing axes are the local NS compute axes.
        muon, adamw = optimizer.optimizers
        (matrix,) = muon.param_groups
        rate = float(matrix["lr"])
        metrics[f"{prefix}/muon/base_lr"] = rate
        metrics[f"{prefix}/muon/weight_decay"] = matrix["weight_decay"]
        metrics[f"{prefix}/muon/momentum"] = matrix["momentum"]
        for rows, cols in sorted({p.shape[-2:] for p in matrix["params"]}):
            adjusted = _adjust_muon_learning_rate(rate, matrix["adjust_lr_fn"], (rows, cols))
            metrics[f"{prefix}/muon/effective_lr/{rows}x{cols}"] = adjusted
            metrics[f"{prefix}/muon/scale/{rows}x{cols}"] = adjusted / rate
        prefix += "/adamw"

    (group,) = adamw.param_groups
    metrics[f"{prefix}/lr"] = float(group["lr"])
    metrics[f"{prefix}/beta1"], metrics[f"{prefix}/beta2"] = group["betas"]
    metrics[f"{prefix}/eps"] = group["eps"]
    metrics[f"{prefix}/weight_decay"] = group["weight_decay"]
    return metrics


class DetachedDraft:
    """Replicated FP32 draft and its private optimizer, checkpointed alongside the target.

    A failed update blocks further updates and snapshots. A joint step
    commits after the target. An offline draft keeps the target at version
    zero and counts only successful private optimizer steps.
    """

    def __init__(
        self,
        config: MTPConfig,
        *,
        optimizer: AdamWConfig | DistMuonConfig | None = None,
        gradient_probes: tuple[str, ...] = (),
    ) -> None:
        if optimizer is not None and not isinstance(optimizer, (AdamWConfig, DistMuonConfig)):
            raise TypeError("expected a resolved private optimizer config")
        # Legacy direct callers omitted the optimizer and always used AdamW.
        # Reject an unresolved target recipe, especially under the old digest
        # which binds the private rates and moments through MTPConfig alone.
        self.optimizer_config = resolve_mtp_optimizer(config, optimizer)
        if optimizer is not None and self.optimizer_config != optimizer:
            raise ValueError("expected a resolved private optimizer matching MTPConfig")
        self.gradient_probes = gradient_probes
        self.config = config
        self.decoder = None
        self.optimizer = None
        self.version = 0
        self.policy_version = 0
        self.pending: bool | None = None
        self.failed = False
        self.identity = draft_recipe_sha256(config, self.optimizer_config)

    @property
    def draft_only(self) -> bool:
        return isinstance(self.config, DSparkConfig) and self.config.draft_only

    def initialize(self, device: torch.device) -> None:
        from titaninfra.optimizers._matrix_update import build_draft_optimizer

        if self.decoder is not None:
            raise RuntimeError("draft is already initialized")
        self.failed = True
        # Constructing randomly initialized layers must not advance policy RNG.
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.decoder = Inkling2DSparkDecoder.from_raw(
                Path(self.config.raw_model_path),
                expected_sha256=MINI_DRAFT_SHA256,
                expected_config_sha256=MINI_CONFIG_SHA256,
                device=device,
            )
            # The target projections are gathered and checked against the
            # private parameters at each step. They never enter this builder.
            self.optimizer = build_draft_optimizer(self.decoder, self.optimizer_config, group=None)
            initialize_draft_state(self)
        self.failed = False

    def receipt(self, policy_version: int) -> dict[str, int | str]:
        if (
            self.failed
            or self.pending is not None
            or self.policy_version != policy_version
            or (self.draft_only and (type(policy_version) is not int or policy_version != 0))
        ):
            raise RuntimeError("draft does not have a committed state for this policy version")
        return {
            "policy_version": self.policy_version,
            "draft_version": self.version,
            "asset_sha256": MINI_DRAFT_SHA256,
            "recipe_sha256": self.identity,
        }

    def state_dict(self) -> dict[str, Any]:
        self.receipt(self.policy_version)
        return draft_state_dict(self)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.pending is not None or self.failed:
            raise RuntimeError("cannot restore an uncommitted draft instance")
        self.failed = True
        self.policy_version, self.version = load_draft_state_dict(self, state)
        self.failed = False

    def update_rows(
        self,
        model: torch.nn.Module,
        prepare: Callable[[], list[DraftRows]],
        expected_version: int,
        *,
        loss_reference: _LossReference | None = None,
        step: Callable[..., dict[str, float | int | str]] | None = None,
    ) -> dict[str, float | int | str]:
        """Check local supervision on all ranks before any projection gather."""
        self.receipt(expected_version)
        self.failed = True
        error = None
        rows = []
        rates = {}
        try:
            if self.draft_only and any(p.requires_grad or p.grad is not None for p in model.parameters()):
                raise ValueError("draft_only requires a fully frozen target without gradients")
            rates = _optimizer_metrics(self.optimizer)
            rows = prepare()
        except Exception as exc:
            error = exc
        degree = dist.get_world_size() if dist.is_initialized() else 1
        _check_peer_failure(error, device=next(self.decoder.parameters()).device, dp_degree=degree, group=None)

        if step is None:
            step = train_draft_step
        metrics = step(
            self.decoder,
            self.optimizer,
            rows,
            **_shared_weights(model),
            config=self.config,
            gradient_probes=self.gradient_probes,
            **({"loss_reference": loss_reference} if loss_reference is not None else {}),
        )
        if loss_reference is not None:
            witness = loss_reference.finish(
                depths=self.decoder.block_size - 1,
                scale=self.config.mtp_scale,
                device=next(self.decoder.parameters()).device,
            )
            metrics["diagnostics/mtp_loss_reference"] = json.dumps(witness, sort_keys=True, allow_nan=False)
        metrics.update(rates)
        self.pending = bool(metrics["mtp/updated"])
        self.optimizer.zero_grad(set_to_none=True)
        self.failed = False
        return metrics

    def validate_commit(self, policy_version: int) -> bool:
        """Check the prospective version and return whether the draft advanced."""
        if self.draft_only:
            if (
                self.failed
                or self.pending is None
                or type(policy_version) is not int
                or policy_version != 0
                or self.policy_version != 0
            ):
                raise RuntimeError("draft_only must commit exactly one pending draft step at policy version zero")
        elif self.failed or self.pending is None or policy_version != self.policy_version + 1:
            raise RuntimeError("draft commit must follow exactly one policy update")
        return self.pending

    def commit(self, policy_version: int) -> int:
        updated = self.validate_commit(policy_version)
        self.version += int(updated)
        self.policy_version = policy_version
        self.pending = None
        return self.version
