"""DeepEP token dispatcher that keeps the per-rank layout stride group-uniform.

Upstream ``DeepEPTokenDispatcher`` passes the *local* token count
(``x_TD.shape[0]``) to DeepEP as ``num_tokens_per_rank``. DeepEP v2 uses that
value as the per-rank layout stride (global token id = ``rank * C + local id``)
and as the buffer geometry, so every rank in the EP group must pass the same
``C``. Upstream relies on the data side: each microbatch is collated to a fixed
``num_tokens_per_microbatch`` so the local counts happen to match.

That invariant breaks when a microbatch carries different content per rank --
for example a multimodal stream mixed with a plain-text stream, where the
packer produces different token counts. Each rank then sends a different ``C``
to DeepEP, the per-rank geometry diverges, and the failure surfaces as an
opaque ``DeepEP NVLink barrier timeout`` plus a CUDA launch failure (DeepEP
issue #807, Megatron-LM issue #9341).

DeepEP v2 treats ``num_max_tokens_per_rank`` as an upper bound: the dispatch
assertion is ``num_tokens <= num_max_tokens_per_rank`` and no tensor padding is
required. Passing the group-uniform configured bound therefore keeps the
geometry consistent without adding dummy tokens -- the same remedy Megatron-LM
adopted in PR #9342 (fixed bound) and PR #10525 (per-forward bound).

The configured bound is already threaded into the dispatcher config
(``local_batch_size * seq_len`` divided by the CP/TP degrees), so it is
identical on every rank by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torchtitan.models.common.moe.token_dispatcher import (
    DeepEPTokenDispatcher,
    EPDispatchMetadata,
)


class GroupUniformDeepEPTokenDispatcher(DeepEPTokenDispatcher):
    """DeepEP dispatcher that passes a group-uniform layout stride.

    The dispatch uses the configured ``num_max_tokens_per_rank`` (identical on
    every rank of the EP group) instead of the local token count, so DeepEP's
    per-rank layout stride and buffer geometry stay consistent even when ranks
    hold different numbers of tokens. The actual token count is unchanged, so
    no dummy tokens are dispatched and no gradient is affected.
    """

    # TorchTitan binds build() only for a Config declared on this class.
    # Inheriting Config unchanged would silently construct the upstream dispatcher.
    @dataclass(kw_only=True, slots=True)
    class Config(DeepEPTokenDispatcher.Config):
        """Build the dispatcher that keeps the layout stride constant across ranks."""

    def dispatch(
        self,
        x_TD: Any,
        topk_scores_TK: Any,
        topk_expert_ids_TK: Any,
        routing_map_TE: Any,
    ) -> tuple[Any, Any, EPDispatchMetadata]:
        """Dispatch with the group-uniform bound as DeepEP's layout stride."""
        # Ignore input routing_map_TE. DeepEP returns the number
        # of global routed tokens for every local expert using other inputs.
        del routing_map_TE
        from torchtitan.distributed.deepep.deepep import dispatch_tokens
        from torchtitan.models.common.moe.token_dispatcher import _ep_process_group

        bound = self.num_max_tokens_per_rank
        local_tokens = x_TD.shape[0]
        if local_tokens > bound:
            raise ValueError(
                f"local token count {local_tokens} exceeds the DeepEP per-rank "
                f"bound {bound}. The bound must cover every rank's tokens in a "
                "microbatch; check the (local_batch_size * seq_len) // (cp * tp) "
                "computation that feeds num_max_tokens_per_rank."
            )

        ep_group = _ep_process_group()
        assert ep_group is not None, (
            "the EP process group must be set before dispatch. "
            "ExpertParallel._partition_fn() should set it."
        )
        num_local_experts = self.num_experts // ep_group.size()

        (
            hidden_states_RD,
            num_global_tokens_per_local_expert_e,
            scores_R,
            state,
        ) = dispatch_tokens(
            x_TD,
            topk_expert_ids_TK,
            topk_scores_TK,
            num_local_experts,
            self.num_experts,
            num_tokens_per_rank=bound,
            remat_region_name=self.remat_region_name("ep_communication.dispatch"),
            recompute=self._replays_communication(),
            cuda_graph_compatible=self.cuda_graph_compatible,
        )

        metadata = EPDispatchMetadata(state=state, scores_R=scores_R)
        return hidden_states_RD, num_global_tokens_per_local_expert_e, metadata
