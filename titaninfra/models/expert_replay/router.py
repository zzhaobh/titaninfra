# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Config-owned router that replays recorded rollout expert IDs per visit (R3).

Only the discrete expert selection is substituted. Real token rows return the
recorded IDs from the active microbatch ``ReplayState`` verbatim — including
repeated IDs and all-expert-0 rows, which are legal rollout data and must
never be treated as padding or as a capture failure; rows whose recorded
top-k is all ``-1`` or that ``padding_mask_T`` marks as padding keep the
router's own current top-k. The upstream ``TokenChoiceTopKRouter.forward`` then gathers the
CURRENT gate scores at those IDs and applies the existing score function,
route normalization, route scaling and bias semantics, so gate gradients
stay on the live parameters and no upstream source is modified.

For looped models (e.g. ``inkling2_loop``) the same physical router executes
once per loop pass with different inputs and therefore different experts.
``replay_visit_slots`` maps each successive visit of this physical layer to
its own route column slot, matching vLLM's per-visit capture layout, so loop
pass 0, pass 1 and pass 2 each replay their own recorded expert IDs instead of
collapsing onto one physical layer column.

Shape suffix legend (upstream convention):
  T = num tokens, E = num experts, K = top-k.
"""

from dataclasses import dataclass

import torch

from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router
from titaninfra.rl.expert_replay.state import current_replay_state

__all__ = ["ExpertReplayRouter"]


class ExpertReplayRouter(DeepSeekV3Router):
    """Router replaying recorded expert IDs for real token rows at each visit.

    Requires an active replay state on every forward: outside
    ``activate_replay`` (or on any recorded-data inconsistency) it fails
    loudly instead of falling back to native routing for real rows. An
    untransformed router is unaffected — there is no global switch, only this
    config-owned subclass consults the replay context.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV3Router.Config):
        replay_layer_index: int
        """Physical hidden-layer index of this router (identity for diagnostics)."""
        replay_visit_slots: tuple[int, ...] = ()
        """Route column slots for successive visits of this physical layer.

        Empty (default) resolves to ``(replay_layer_index,)`` — exact legacy
        behavior for non-loop models. For a looped core layer the transform
        fills the slots of loop pass 0, 1, ..., ``passes - 1`` in execution
        order, matching vLLM's `layer_visit_ids` for that layer.
        """

    def __init__(self, config: Config):
        super().__init__(config)
        if isinstance(config.replay_layer_index, bool) or config.replay_layer_index < 0:
            raise ValueError(f"replay_layer_index must be non-negative, got {config.replay_layer_index}.")
        slots = tuple(config.replay_visit_slots) if config.replay_visit_slots else (config.replay_layer_index,)
        if (
            any(isinstance(slot, bool) or not isinstance(slot, int) or slot < 0 for slot in slots)
            or tuple(sorted(set(slots))) != slots
        ):
            raise ValueError(
                f"replay_visit_slots must be strictly increasing non-negative ints, got {config.replay_visit_slots!r}."
            )
        self.replay_layer_index = config.replay_layer_index
        self._replay_visit_slots = slots

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        state = current_replay_state()
        if state is None:
            raise RuntimeError(
                "ExpertReplayRouter requires an active expert replay state; "
                "replay is only valid inside "
                "titaninfra.rl.expert_replay.state.activate_replay()."
            )
        num_tokens = scores_TE.shape[0]
        routes_TLK = state.routes
        if routes_TLK.shape[0] != num_tokens:
            raise ValueError(
                f"recorded routes hold {routes_TLK.shape[0]} token rows but the router received {num_tokens} tokens."
            )
        if routes_TLK.shape[2] != self.top_k:
            raise ValueError(
                f"recorded routes carry top-k {routes_TLK.shape[2]} but this router selects top-k {self.top_k}."
            )
        if routes_TLK.device != scores_TE.device:
            raise ValueError(
                f"recorded routes live on {routes_TLK.device} but the router scores live on {scores_TE.device}."
            )
        padding_mask_T = router_kwargs.get("padding_mask_T")
        if padding_mask_T is not None:
            if not isinstance(padding_mask_T, torch.Tensor) or padding_mask_T.dtype != torch.bool:
                raise ValueError("padding_mask_T must be a boolean tensor when provided.")
            if tuple(padding_mask_T.shape) != (num_tokens,):
                raise ValueError(
                    f"padding_mask_T must have shape ({num_tokens},), got {tuple(padding_mask_T.shape)}."
                )
        slot = state.peek_visit_slot(self.replay_layer_index, self._replay_visit_slots)
        replay_ids_TK = routes_TLK[:, slot, :]
        recorded_padding_row_T = (replay_ids_TK == -1).all(dim=-1)
        padding_row_T = (
            recorded_padding_row_T | padding_mask_T
            if padding_mask_T is not None
            else recorded_padding_row_T
        )
        real_ids_RK = replay_ids_TK[~recorded_padding_row_T]
        if real_ids_RK.numel() > 0 and bool((real_ids_RK < 0).any()):
            raise ValueError(
                "recorded expert ids must be all -1 (padding row) or all "
                "non-negative; found a row mixing -1 with real expert ids."
            )
        if real_ids_RK.numel() > 0 and bool((real_ids_RK >= self.num_experts).any()):
            raise ValueError(f"recorded expert ids must be < num_experts ({self.num_experts}); found out-of-range ids.")
        # Recorded IDs replay verbatim once shape and range validate:
        # repeated IDs and all-expert-0 rows are legal data, not errors.
        # Validate-then-mark: an unexpected slot or a repeated consumption
        # raises here before any upstream gather runs on bad IDs.
        state.mark_visit_consumed(self.replay_layer_index, slot)
        native_ids_TK = super()._select_experts(
            scores_TE,
            expert_bias_E,
            **router_kwargs,
        )
        if state.compare_native_routes:
            replay_ids_for_stats = (
                replay_ids_TK.masked_fill(padding_mask_T.unsqueeze(-1), -1)
                if padding_mask_T is not None
                else replay_ids_TK
            )
            state.note_native_route_rows(slot, native_ids_TK, replay_ids_for_stats)
        elif (
            not isinstance(native_ids_TK, torch.Tensor)
            or native_ids_TK.shape != replay_ids_TK.shape
            or native_ids_TK.device != replay_ids_TK.device
        ):
            # torch.where would silently broadcast a malformed native selection.
            raise ValueError("native/replay id shape or device mismatch")
        # Real rows replay the recorded IDs; padding rows (per recorded -1
        # rows or upstream padding_mask_T) keep the current native top-k.
        # Upstream then gathers CURRENT scores at these IDs, so the existing
        # score_func/route_norm/route_scale/gradient semantics are preserved.
        return torch.where(
            padding_row_T.unsqueeze(-1),
            native_ids_TK,
            replay_ids_TK.to(torch.int64),
        )
