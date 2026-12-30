"""Online Mini DSpark training on the same action rows as the GRPO policy."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

from titaninfra.config import AdamWConfig, DistMuonConfig, MTPConfig
from titaninfra.speculative.checkpoint import INKLING2_TARGET_TAPS
from titaninfra.speculative.checkpoint import MINI_CONFIG_SHA256 as MINI_CONFIG_SHA256
from titaninfra.speculative.checkpoint import MINI_DRAFT_SHA256 as MINI_DRAFT_SHA256
from titaninfra.speculative.draft import (
    DRAFT_GRADIENT_PROBES,
    DetachedDraft,
    DraftRows,
    _check_peer_failure,
    train_draft_step,
)
from titaninfra.speculative.draft import _shared_weights as _shared_weights
from titaninfra.speculative.dspark import Inkling2DSparkDecoder as Inkling2DSparkDecoder

_PACKED_FIELDS = ("input", "labels", "positions", "padding_mask", "loss_mask", "advantages", "generator_logprobs")
DRAFT_FORWARD_KEYS = (
    *(f"mtp/input/{field}_sha256" for field in _PACKED_FIELDS),
    *(f"mtp/tap/{visit}_sha256" for visit in INKLING2_TARGET_TAPS),
)


def _forward_digests(batches, taps):
    """Strict runs only. Retain hashes of the original local rows and detached target visits."""
    digests = {key: hashlib.sha256() for key in DRAFT_FORWARD_KEYS}

    def add(key, tensor):
        # Bind dtype, shape and microbatch boundaries. Copy a single visit
        # at a time and keep the observed BF16 bits, including signed zeros.
        value = tensor.detach().cpu().contiguous()
        digests[key].update(f"{value.dtype}:{tuple(value.shape)}\n".encode("ascii"))
        digests[key].update(value.reshape(-1).view(torch.uint8).numpy())

    for batch, tap in zip(batches, taps, strict=True):
        for field in _PACKED_FIELDS:
            add(f"mtp/input/{field}_sha256", getattr(batch, field))
        for index, visit in enumerate(INKLING2_TARGET_TAPS):
            add(f"mtp/tap/{visit}_sha256", tap.features[:, index])
    return {key: digest.hexdigest() for key, digest in digests.items()}


def _draft_rows(microbatch, tap) -> DraftRows:
    """Use original shifted labels, native positions and the finite action mask."""
    device = tap.features.device
    positions = microbatch.positions.to(device=device, dtype=torch.long)
    padding = microbatch.padding_mask.to(device=device)
    labels = microbatch.labels.to(device=device, dtype=torch.long)
    mask = microbatch.loss_mask.to(device=device)
    behavior = microbatch.generator_logprobs.to(device=device)
    if (
        labels.ndim != 1
        or any(t.shape != labels.shape for t in (positions, padding, mask, behavior))
        or padding.dtype != torch.bool
        or mask.dtype != torch.bool
        or not torch.equal(tap.positions, positions)
        or not torch.equal(tap.padding_mask, padding)
        or tap.features.requires_grad
        or tap.features.shape[0] != labels.numel()
        or getattr(microbatch, "loss_weight", None) is not None
    ):
        raise ValueError("DSpark taps must align with unweighted shifted GRPO microbatches")
    active = mask & torch.isfinite(behavior) & ~padding
    # The recipe admits only single-turn documents. A new position zero
    # starts a new document even when two adjacent actions are supervised.
    documents = ((positions == 0) & ~padding).long().cumsum(0).masked_fill(padding, -1)
    if (mask & padding).any() or ((documents == 0) & ~padding).any():
        raise ValueError("draft labels cross padding or lack the initial document position")
    return DraftRows(labels, active, documents, documents, positions, tap.features)


class OnlineDraft(DetachedDraft):
    """Bind the replicated draft to admitted GRPO actions and committed policy versions."""

    def __init__(
        self,
        config: MTPConfig,
        *,
        optimizer: AdamWConfig | DistMuonConfig | None = None,
        audit_gradients=False,
        probe_forward=False,
        probe_router=False,
        probe_mix=False,
        probe_loss=False,
    ):
        self.probe_loss = probe_loss
        if probe_mix and not probe_router:
            raise ValueError("Block-mix capture requires inkling2_router_probe")
        self.probe_mix = probe_mix
        if probe_router and not probe_forward:
            raise ValueError("Router capture requires inkling2_forward_probe")
        self.probe_router = probe_router
        self.forward_probe = {} if probe_forward else None
        super().__init__(config, optimizer=optimizer, gradient_probes=DRAFT_GRADIENT_PROBES if audit_gradients else ())
        self.sft_warm_start_receipt = None
        self.sft_warm_start_readback = None

    def maybe_warm_start(
        self,
        engine,
        *,
        loaded,
        hf_path,
        checkpoint_step,
        restored_state,
        resume_from,
        monitoring_output=None,
        base_image: bool = False,
    ):
        """Import weights into a fresh RL draft. A resumed DCP owns both weights and moments."""
        if self.config.warm_start_path is None:
            return
        if engine.num_completed_steps > 0:
            # Normal DCP load and the committed sidecar check the recipe
            # digest, which includes the pinned manifest but no mount path.
            if self.policy_version != engine.num_completed_steps:
                raise ValueError("SFT warm-started draft was not restored with the policy")
            return
        from titaninfra.speculative.checkpoint import warm_start_sft_draft, write_warm_start_readback

        distributed = dist.is_initialized()
        world = dist.get_world_size() if distributed else 1
        rank = dist.get_rank() if distributed else 0
        device = next(self.decoder.parameters()).device
        target: list[str | None] = [None]
        local_target = None
        error = None
        try:
            loader = engine.checkpointer
            path = Path(hf_path).resolve(strict=True)
            if (
                loaded is not True
                or engine.num_completed_steps != 0
                or checkpoint_step not in (None, 0)
                or resume_from is not None
                or restored_state is not None
                or not loader.initial_load_in_hf
                or not loader.initial_load_model_only
                or not loader.initial_load_path
                or Path(loader.initial_load_path).resolve() != path
            ):
                raise ValueError("SFT warm start requires a verified fresh HF policy load")
            if base_image:
                # The controller already hashed the Base export. Recheck the
                # pinned worker inventory and local stamps before consuming
                # those digests. The draft's raw assets are not the target.
                from titaninfra.speculative.checkpoint import _verified_target_snapshot
                from titaninfra.rl.weights.inkling_base import verified_export

                plan, inventory = verified_export(path)
                local_target = _verified_target_snapshot(
                    path, verified_files=inventory["files"], verified_stamps=plan["stamps"]
                )
                target[0] = local_target
            elif rank == 0:
                from titaninfra.rl.inkling2_draft_export import hash_target_snapshot

                target[0] = hash_target_snapshot(path)
        except Exception as exc:
            error = exc
        _check_peer_failure(error, device=device, dp_degree=world, group=None)
        if world > 1:
            dist.broadcast_object_list(target, src=0)
            if base_image:
                if target[0] != local_target:
                    error = ValueError("Mini Base draft handoff requires the same verified target on every rank")
                _check_peer_failure(error, device=device, dp_degree=world, group=None)
        try:
            self.sft_warm_start_receipt = warm_start_sft_draft(
                Path(self.config.warm_start_path),
                self,
                manifest_sha256=self.config.warm_start_manifest_sha256,
                target_snapshot_sha256=target[0],
                audit_readback=self.probe_loss,
            )
            if self.probe_loss and monitoring_output is not None:
                write_warm_start_readback(self.sft_warm_start_readback, monitoring_output, rank=rank)
        except Exception as exc:
            error = exc
        _check_peer_failure(error, device=device, dp_degree=world, group=None)

    @contextmanager
    def capture(self, model, groups, expected_version):
        from titaninfra.models.inkling2_loop.draft_taps import capture_draft_taps

        self.receipt(expected_version)
        if any(len(group.rollouts[i].turns) != 1 for group in groups for i in group.candidate_indices):
            raise ValueError("DSpark requires exactly one turn per admitted response")
        probe = nullcontext()
        if self.forward_probe is not None:
            from titaninfra.rl.diagnostics.inkling2_forward import first_forward_probe

            self.forward_probe.clear()
            probe = first_forward_probe(
                model, self.forward_probe, router_probe=self.probe_router, mix_probe=self.probe_mix
            )
        with capture_draft_taps(model) as taps, probe:
            yield taps

    def update(self, model, microbatch_groups, taps, expected_version):
        forward = {}

        def prepare() -> list[DraftRows]:
            batches = [batch for group in microbatch_groups for batch in group]
            rows = [_draft_rows(mb, tap) for mb, tap in zip(batches, taps, strict=True)]
            if self.gradient_probes:
                forward.update(_forward_digests(batches, taps))
            if self.forward_probe is not None:
                from titaninfra.rl.diagnostics.inkling2_forward import forward_digests

                forward.update(forward_digests(self.forward_probe))
            return rows

        try:
            reference = None
            if self.probe_loss:
                from titaninfra.rl.diagnostics.draft_loss import DraftLossReference

                reference = DraftLossReference()
            # Replay audits instrument this service's step without changing supervised training.
            metrics = self.update_rows(
                model, prepare, expected_version, step=train_draft_step, loss_reference=reference
            )
            metrics.update(forward)
            return metrics
        finally:
            taps.clear()
