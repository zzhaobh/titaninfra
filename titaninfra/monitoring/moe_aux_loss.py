"""Compute a differentiable per-document router loss alongside ordinary CE.

The private global-scope extension uses detached counts from the previous step.
The built-in sequence scope uses current, document-local assignments only.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.distributed as dist
import torch_remat as remat
from torch import nn
from torchtitan.models.common import Softmax

from titaninfra.monitoring._moe_aux_compute import (
    DocumentGroups,
    compute_load_balancing_loss,
    compute_sequence_load_balancing_loss,
    normalize_counts,
)

logger = logging.getLogger(__name__)


class MoEAuxLossPlugin:
    def __init__(
        self,
        model_parts: list[nn.Module],
        coeff: float,
        parallel_dims: Any = None,
        aux_scope: str = "global",
        *,
        collect_metrics: bool = True,
    ) -> None:
        self._routers = [
            layer.feed_forward.router
            for part in model_parts
            for layer in getattr(part, "layers", {}).values()
            if hasattr(getattr(layer, "feed_forward", None), "router")
        ]
        for router in self._routers:
            if getattr(router, "aux_loss", None) is not None:
                raise ValueError("model.moe_aux_loss_coeff would duplicate the native router auxiliary loss")
            if not isinstance(getattr(router, "gate", None), nn.Module) or not callable(
                getattr(router, "score_func", None)
            ):
                raise ValueError("model.moe_aux_loss_coeff requires a router gate and callable score_func")
        self._coeff = coeff
        self._aux_scope = aux_scope
        self._cur_positions: torch.Tensor | None = None

        self._hooks: list[Any] = []
        self._f_global: list[torch.Tensor] = []
        self._step_count_accum: list[torch.Tensor] = []
        self._captures: list[tuple[torch.Tensor, torch.Tensor] | None] = []

        self._step_scale: float | torch.Tensor = 0.0
        self._step_aux: list[torch.Tensor] | None = [] if collect_metrics else None

        self._dp_size = 1
        self._loss_pg = None
        if parallel_dims is not None:
            self._dp_size = parallel_dims.dp_replicate * parallel_dims.dp_shard
            loss_mesh = parallel_dims.get_optional_mesh("loss") if aux_scope == "global" else None
            if loss_mesh is not None:
                self._loss_pg = loss_mesh.get_group()

        for idx, router in enumerate(self._routers):
            n = router.num_experts
            device = router.tokens_per_expert_E.device
            self._f_global.append(torch.full((n,), 1.0 / n, dtype=torch.float32, device=device))
            self._captures.append(None)
            self._step_count_accum.append(torch.zeros(n, dtype=torch.float32, device=device))
            gate_hook, router_hook = self._make_hooks(idx)
            self._hooks.append(router.gate.register_forward_hook(gate_hook))
            self._hooks.append(router.register_forward_hook(router_hook))

        if self._routers:
            logger.info("MoE auxiliary loss on %s routers, scope=%s, coeff=%s", len(self._routers), aux_scope, coeff)

    @property
    def has_moe(self) -> bool:
        return len(self._routers) > 0

    def set_step_scale(self, gvt: float | torch.Tensor, gas: int) -> None:
        """Per-step scale so the aux term survives loss_fn's ÷global_valid_tokens.

        FSDP sums gradients across DP ranks. Average the per-microbatch
        document means over both accumulation and data parallelism.
        """
        # Collection can skip steps. Drop the previous diagnostic even when
        # the current step has no routing observations.
        if self._step_aux is not None:
            self._step_aux.clear()
        gas = max(int(gas), 1)
        self._step_scale = self._coeff * gvt / (gas * self._dp_size)

    def set_positions(self, positions: torch.Tensor | None, padding_mask: torch.Tensor | None = None) -> None:
        """Set positions before forward for sequence-scoped auxiliary loss.

        positions==0 marks document boundaries; padding is excluded from
        per-sequence statistics.
        """
        if positions is None:
            raise ValueError("model.moe_aux_loss_coeff requires document positions")
        self._cur_positions = positions if padding_mask is None else positions.masked_fill(padding_mask, -1)

    def _build_seq_ids(self) -> torch.Tensor | None:
        """Convert positions to flattened sequence IDs, or None if absent.

        positions==0 starts a document and cumsum assigns IDs; positions==-1
        remains padding with ID -1 and is excluded from statistics.
        """
        pos = self._cur_positions
        if pos is None:
            return None
        flat = pos.reshape(-1)
        # A window may begin partway into a document. Count that first
        # fragment even when its rotary position is already positive.
        # Independent batch rows may both start in the middle of a document.
        previous = torch.nn.functional.pad(pos, (1, 0), value=-1)[..., :-1].reshape(-1)
        is_start = (flat == 0) | ((flat > 0) & (previous < 0))
        seq_ids = torch.cumsum(is_start, dim=0) - 1  # Zero-based sequence IDs
        seq_ids = seq_ids.masked_fill(flat < 0, -1)  # Exclude padding from statistics
        return seq_ids

    def _make_hooks(self, idx: int):
        # The third router output is a boolean routing map. Retain the FP32
        # projection to reapply only the activation, using the original top-k
        # indices so that hash routing and expert bias are respected.
        logits = None

        def capture_gate(module: nn.Module, _inputs, output):
            nonlocal logits
            if module.training and torch.is_grad_enabled() and not remat.is_recomputing():
                logits = output

        def capture_router(module: nn.Module, _inputs, output):
            nonlocal logits
            if not module.training or not torch.is_grad_enabled() or remat.is_recomputing():
                return
            if logits is None:
                raise RuntimeError("MoE router did not execute its gate")
            # No extra differentiable operations in the checkpointed region.
            # Recompute omits the hook, so an extra activation here would
            # change the order of tensors saved for backward.
            self._captures[idx] = (logits, output[1].detach())
            logits = None
            if self._aux_scope == "global":
                self._step_count_accum[idx] += output[2].sum(dim=0)

        return capture_gate, capture_router

    def compute_microbatch_aux_loss(self):
        """Called by loss_fn (same microbatch graph). Returns scaled, grad-carrying scalar."""
        if not self._routers:
            return 0.0
        seq_ids = self._build_seq_ids() if self._aux_scope == "sequence" else None
        groups = DocumentGroups.from_ids(seq_ids) if seq_ids is not None else None
        layer_losses = []
        for idx, router in enumerate(self._routers):
            capture, self._captures[idx] = self._captures[idx], None
            if capture is None:
                if self._aux_scope == "sequence":
                    raise RuntimeError("Missing per-document MoE routing state for the current microbatch")
                continue
            logits, selected = capture
            n = router.num_experts
            probs = router.score_func(logits).reshape(-1, n)
            if not isinstance(router.score_func, (Softmax, nn.Softmax)):
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            if self._aux_scope == "sequence":
                if groups is None:
                    raise RuntimeError("Missing per-document MoE routing state for the current microbatch")
                if groups.index.numel() != probs.shape[0]:
                    raise ValueError("MoE router and document positions must cover the same tokens")
                topk = selected.reshape(probs.shape[0], router.top_k)
                layer_losses.append(compute_sequence_load_balancing_loss(probs, topk, groups, n))
            else:
                layer_losses.append(
                    compute_load_balancing_loss(
                        probs.sum(dim=0),
                        token_count=probs.shape[0],
                        f_global=self._f_global[idx],
                        n_experts=n,
                    )
                )
        if not layer_losses:
            return 0.0
        l_aux = torch.stack(layer_losses).mean()
        if self._step_aux is not None:
            self._step_aux.append(l_aux.detach())
        return l_aux * self._step_scale

    def reduce_and_cache_counts(self, loss_pg=None) -> None:
        """Step boundary, OFF-GRAPH: all-reduce integer counts → refresh f_global."""
        if not self._routers or self._aux_scope == "sequence":
            return
        pg = loss_pg if loss_pg is not None else self._loss_pg
        for idx in range(len(self._routers)):
            counts = self._step_count_accum[idx]
            if pg is not None:
                dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=pg)
            self._f_global[idx] = normalize_counts(counts)
            counts.zero_()

    def collect(self, step: int, trainer: Any) -> dict[str, Any]:  # noqa: ARG002
        """Report this rank's unscaled mean across the current step's microbatches."""
        if not self._step_aux:
            return {}
        values, self._step_aux = self._step_aux, []
        mean = values[0] if len(values) == 1 else torch.stack(values).mean()
        # TorchTitan stages scalar tensors with the other pending host copies.
        if hasattr(getattr(trainer, "metrics_processor", None), "log_async"):
            return {"moe/aux_loss": mean}
        return {"moe/aux_loss": float(mean)}

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
