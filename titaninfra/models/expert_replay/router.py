# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Config-owned DeepSeekV3 router that replays recorded rollout expert IDs (R3).

Only the discrete expert selection is substituted. Real token rows return the
recorded IDs from the active microbatch ``ReplayState`` verbatim — including
repeated IDs and all-expert-0 rows, which are legal rollout data and must
never be treated as padding or as a capture failure; rows whose recorded
top-k is all ``-1`` (mechanical padding) keep the router's own current
top-k. The upstream ``TokenChoiceTopKRouter.forward`` then gathers the
CURRENT gate scores at those IDs and applies the existing route
normalization and scaling, so gate gradients stay on the live parameters
and no upstream source is modified.

Shape suffix legend (upstream convention):
  T = num tokens, E = num experts, K = top-k.
"""

from dataclasses import dataclass

import torch

from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router
from titaninfra.rl.expert_replay.state import current_replay_state

__all__ = ["ExpertReplayRouter"]


class ExpertReplayRouter(DeepSeekV3Router):
    """DeepSeekV3 router replaying recorded expert IDs for real token rows.

    Requires an active replay state on every forward: outside
    ``activate_replay`` (or on any recorded-data inconsistency) it fails
    loudly instead of falling back to native routing for real rows. An
    untransformed ``DeepSeekV3Router`` is unaffected — there is no global
    switch, only this config-owned subclass consults the replay context.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV3Router.Config):
        replay_layer_index: int
        """Global hidden-layer index this router consumes in ``ReplayState.routes``.

        Cloned from either verified router config type (see
        ``apply_expert_replay_transform``): a ``DeepSeekV3Router.Config``
        keeps its group-limit fields, while a plain upstream
        ``TokenChoiceTopKRouter.Config`` leaves ``num_expert_groups`` /
        ``num_limited_groups`` at their ``None`` defaults — the DeepSeek
        native path then degenerates to the exact upstream base top-k, so
        both production paths select native IDs identically to their
        original router.
        """

    def __init__(self, config: Config):
        super().__init__(config)
        if config.replay_layer_index < 0:
            raise ValueError(f"replay_layer_index must be non-negative, got {config.replay_layer_index}.")
        self.replay_layer_index = config.replay_layer_index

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
        replay_ids_TK = routes_TLK[:, self.replay_layer_index, :]
        padding_row_T = (replay_ids_TK == -1).all(dim=-1)
        real_ids_RK = replay_ids_TK[~padding_row_T]
        if real_ids_RK.numel() > 0 and bool((real_ids_RK < 0).any()):
            raise ValueError(
                "recorded expert ids must be all -1 (padding row) or all "
                "non-negative; found a row mixing -1 with real expert ids."
            )
        if real_ids_RK.numel() > 0 and bool((real_ids_RK >= self.num_experts).any()):
            raise ValueError(f"recorded expert ids must be < num_experts ({self.num_experts}); found out-of-range ids.")
        # Recorded IDs replay verbatim once shape and range validate:
        # repeated IDs and all-expert-0 rows are legal data, not errors.
        # Validate-then-mark: an unexpected layer or a repeated consumption
        # raises here before any upstream gather runs on bad IDs.
        state.mark_consumed(self.replay_layer_index)
        native_ids_TK = super()._select_experts(
            scores_TE,
            expert_bias_E,
            **router_kwargs,
        )
        # Bounded native-vs-replay route observability, counted only after the
        # native top-k actually exists: set-semantic per-row comparison over
        # REAL tokens only (padding rows excluded), counts retained on the
        # state — the raw ID rows never leave the replay context.
        state.note_native_route_rows(self.replay_layer_index, native_ids_TK, replay_ids_TK)
        # Real rows replay the recorded IDs; padding rows keep the current
        # native top-k. Upstream then gathers CURRENT scores at these IDs, so
        # the existing route_norm/route_scale/gradient semantics are preserved.
        return torch.where(
            padding_row_T.unsqueeze(-1),
            native_ids_TK,
            replay_ids_TK.to(torch.int64),
        )
