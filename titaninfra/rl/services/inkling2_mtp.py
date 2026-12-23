"""Online Mini DSpark training on the same action rows as the GRPO policy."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

from titaninfra.rl.inkling2_draft import MINI_CONFIG_SHA256, MINI_DRAFT_SHA256, draft_recipe_sha256
from titaninfra.rl.inkling2_draft_step import DRAFT_GRADIENT_PROBES, DraftRows, _check_peer_failure, train_draft_step
from titaninfra.rl.inkling2_dspark import INKLING2_TARGET_TAPS, Inkling2DSparkDecoder
from titaninfra.rl.weights.hf_source import _materialize_full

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


def _draft_rows(microbatch, tap):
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


def _shared_weights(model):
    # All ranks gather the same current policy projections, including ranks
    # with no selected anchors. Never retain an initial HF copy across steps.
    with torch.no_grad():
        return {
            key: _materialize_full(module.weight.detach()).detach()
            for key, module in (
                ("embed_weight", model.tok_embeddings),
                ("embed_norm_weight", model.embed_norm),
                ("lm_head_weight", model.lm_head),
            )
        }


class OnlineDraft:
    """Replicated FP32 draft state registered separately in the policy DCP.

    The optimizer updates before the policy step. If either update fails,
    no later update or checkpoint may use this instance. Only a successful
    target step seals the version pair. Rollout can use target-only or
    factory decoding independently. Online mode requires a verified pair.
    """

    def __init__(
        self,
        config,
        *,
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
        self.gradient_probes = DRAFT_GRADIENT_PROBES if audit_gradients else ()
        self.config = config
        self.decoder = None
        self.optimizer = None
        self.version = 0
        self.policy_version = 0
        self.pending = None
        self.failed = False
        self.identity = draft_recipe_sha256(config)
        self.sft_warm_start_receipt = None
        self.sft_warm_start_readback = None

    def initialize(self, device):
        if self.decoder is not None:
            raise RuntimeError("draft is already initialized")
        # Constructing randomly initialized layers must not advance policy RNG.
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.decoder = Inkling2DSparkDecoder.from_raw(
                Path(self.config.raw_model_path),
                expected_sha256=MINI_DRAFT_SHA256,
                expected_config_sha256=MINI_CONFIG_SHA256,
                device=device,
            )
        self.optimizer = torch.optim.AdamW(
            self.decoder.parameters(),
            lr=self.config.lr,
            betas=(self.config.beta1, self.config.beta2),
            eps=self.config.eps,
            weight_decay=self.config.weight_decay,
            foreach=False,
            fused=False,
        )
        # Preserve the constructed recipe and ordered slot IDs. AdamW can
        # normalize loaded options, so compare the serialized groups first.
        self._optimizer_groups = self.optimizer.state_dict()["param_groups"]
        # DCP loads into an allocated tensor skeleton. Materialize Adam's
        # exact initial state without stepping, changing weights or consuming a batch.
        for parameter in self.decoder.parameters():
            self.optimizer.state[parameter] = {
                "step": torch.zeros((), dtype=torch.float32, device="cpu"),
                "exp_avg": torch.zeros_like(parameter),
                "exp_avg_sq": torch.zeros_like(parameter),
            }

    def maybe_warm_start(
        self, engine, *, loaded, hf_path, checkpoint_step, restored_state, resume_from, monitoring_output=None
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
        from titaninfra.rl.inkling2_draft_export import hash_target_snapshot
        from titaninfra.rl.inkling2_sft_draft_artifact import warm_start_sft_draft, write_warm_start_readback

        distributed = dist.is_initialized()
        world = dist.get_world_size() if distributed else 1
        rank = dist.get_rank() if distributed else 0
        device = next(self.decoder.parameters()).device
        target = [None]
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
            if rank == 0:
                target[0] = hash_target_snapshot(path)
        except Exception as exc:
            error = exc
        _check_peer_failure(error, device=device, dp_degree=world, group=None)
        if world > 1:
            dist.broadcast_object_list(target, src=0)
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

    def receipt(self, policy_version):
        if self.failed or self.pending is not None or self.policy_version != policy_version:
            raise RuntimeError("draft does not have a committed state for this policy version")
        return {
            "policy_version": self.policy_version,
            "draft_version": self.version,
            "asset_sha256": MINI_DRAFT_SHA256,
            "recipe_sha256": self.identity,
        }

    def state_dict(self):
        self.receipt(self.policy_version)
        return {
            "identity": torch.tensor(list(bytes.fromhex(self.identity)), dtype=torch.uint8, device="cpu"),
            "versions": torch.tensor([self.policy_version, self.version], dtype=torch.int64, device="cpu"),
            "decoder": self.decoder.state_dict(),
            "adamw": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state):
        if self.pending is not None or self.failed:
            raise RuntimeError("cannot restore an uncommitted draft instance")
        self.failed = True
        if bytes(state["identity"].tolist()).hex() != self.identity:
            raise ValueError("draft checkpoint recipe or original asset digest differs")
        policy, draft = state["versions"].tolist()
        if type(policy) is not int or type(draft) is not int or not 0 <= draft <= policy:
            raise ValueError("invalid draft checkpoint versions")
        if state["adamw"]["param_groups"] != self._optimizer_groups:
            raise ValueError("draft optimizer options or parameter order differ from the recipe")
        self.decoder.load_state_dict(state["decoder"], strict=True)
        self.optimizer.load_state_dict(state["adamw"])
        if self.optimizer.state_dict()["param_groups"] != self._optimizer_groups:
            raise ValueError("restored draft optimizer options differ from the recipe")
        for parameter in self.decoder.parameters():
            slot = self.optimizer.state[parameter]
            if slot["step"].item() != draft or any(
                slot[key].shape != parameter.shape for key in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError("draft optimizer does not match the committed version")
        self.policy_version, self.version = policy, draft
        self.failed = False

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
        self.receipt(expected_version)
        self.failed = True
        try:
            error = None
            try:
                batches = [batch for group in microbatch_groups for batch in group]
                rows = [_draft_rows(mb, tap) for mb, tap in zip(batches, taps, strict=True)]
                forward = _forward_digests(batches, taps) if self.gradient_probes else {}
                if self.forward_probe is not None:
                    from titaninfra.rl.diagnostics.inkling2_forward import forward_digests

                    # Errors join the existing peer check before any draft collective.
                    forward.update(forward_digests(self.forward_probe))
            except Exception as exc:
                error = exc
            # Every DP rank must reach the projection gathers or none may enter.
            degree = dist.get_world_size() if dist.is_initialized() else 1
            _check_peer_failure(error, device=next(self.decoder.parameters()).device, dp_degree=degree, group=None)
            reference = None
            if self.probe_loss:
                from titaninfra.rl.diagnostics.draft_loss import DraftLossReference

                reference = DraftLossReference()
            metrics = train_draft_step(
                self.decoder,
                self.optimizer,
                rows,
                **_shared_weights(model),
                config=self.config,
                gradient_probes=self.gradient_probes,
                **({"loss_reference": reference} if reference is not None else {}),
            )
            if reference is not None:
                witness = reference.finish(
                    depths=self.decoder.block_size - 1,
                    scale=self.config.mtp_scale,
                    device=next(self.decoder.parameters()).device,
                )
                metrics["diagnostics/mtp_loss_reference"] = json.dumps(witness, sort_keys=True, allow_nan=False)
            metrics.update(forward)
            group = self.optimizer.param_groups[0]
            metrics.update(
                {
                    "mtp/optimizer/lr": group["lr"],
                    "mtp/optimizer/beta1": group["betas"][0],
                    "mtp/optimizer/beta2": group["betas"][1],
                    "mtp/optimizer/eps": group["eps"],
                    "mtp/optimizer/weight_decay": group["weight_decay"],
                }
            )
            self.pending = bool(metrics["mtp/updated"])
            self.optimizer.zero_grad(set_to_none=True)
            self.failed = False
            return metrics
        finally:
            taps.clear()

    def commit(self, policy_version):
        if self.failed or self.pending is None or policy_version != self.policy_version + 1:
            raise RuntimeError("draft commit must follow exactly one policy update")
        self.version += int(self.pending)
        self.policy_version = policy_version
        self.pending = None
        return self.version
