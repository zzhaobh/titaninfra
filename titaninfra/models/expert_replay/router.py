# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Config-owned router that replays recorded rollout expert IDs per visit (R3).

Only the discrete expert selection is substituted. Real token rows return the
recorded IDs from the active microbatch ``ReplayState`` verbatim — including
repeated IDs and all-expert-0 rows on the original Kimi and Mini paths.
Both keep native choices for rows marked by the padding mask or all -1 IDs.
Fixed-action V4 requires agreement between the two padding signals and
checks every captured hash route against the frozen per-token table.
The upstream forward gathers current gate scores at the selected IDs and
applies the existing normalization and scaling. Bias affects selection only.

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
from titaninfra.models.deepseek_v4.moe import DeepSeekV4Router
from titaninfra.rl.expert_replay.state import ReplayState, current_replay_state

__all__ = ["ExpertReplayRouter"]


def _require_rows(condition: torch.Tensor, message: str) -> None:
    """Keep device checks on stream, avoiding a D2H or dynamic gather per visit."""
    valid = condition.all()
    if valid.is_cuda:
        torch._assert_async(valid, message)
    elif not bool(valid):
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class _ReplayVisit:
    state: ReplayState
    layer: int
    slot: int
    recorded: torch.Tensor
    padding: torch.Tensor

    def consume(self, native: torch.Tensor) -> torch.Tensor:
        if (
            not isinstance(native, torch.Tensor)
            or native.shape != self.recorded.shape
            or native.device != self.recorded.device
        ):
            raise ValueError("native/replay id shape or device mismatch")
        self.state.mark_visit_consumed(self.layer, self.slot)
        if self.state.compare_native_routes:
            self.state.note_native_route_rows(self.slot, native, self.recorded.masked_fill(self.padding[:, None], -1))
        # Only IDs cross this boundary. The original forward gathers live,
        # unbiased scores and applies the router's normalization and scale.
        return torch.where(self.padding[:, None], native, self.recorded)


def _recorded_visit(
    scores: torch.Tensor,
    layer: int,
    slots: tuple[int, ...],
    top_k: int,
    num_experts: int,
    padding: torch.Tensor | None,
    *,
    fixed_layers: int | None = None,
) -> _ReplayVisit:
    state = current_replay_state()
    if state is None:
        raise RuntimeError(
            "ExpertReplayRouter requires an active expert replay state; "
            "replay is only valid inside titaninfra.rl.expert_replay.state.activate_replay()."
        )
    tokens = scores.shape[0]
    routes = state.routes
    if routes.shape[0] != tokens:
        raise ValueError(f"recorded routes hold {routes.shape[0]} token rows but the router received {tokens} tokens.")
    if routes.shape[2] != top_k:
        raise ValueError(f"recorded routes carry top-k {routes.shape[2]} but this router selects top-k {top_k}.")
    if routes.device != scores.device:
        raise ValueError(f"recorded routes live on {routes.device} but the router scores live on {scores.device}.")
    if padding is not None:
        if not isinstance(padding, torch.Tensor) or padding.dtype != torch.bool:
            raise ValueError("padding_mask_T must be a boolean tensor when provided.")
        if padding.shape != (tokens,) or padding.device != scores.device:
            raise ValueError(
                f"padding_mask_T must have shape ({tokens},) on {scores.device}, got {tuple(padding.shape)}."
            )
    slot = state.peek_visit_slot(layer, slots)
    ids = routes[:, slot, :].long()
    missing = (ids == -1).all(dim=-1)
    _require_rows(
        missing | (ids >= 0).all(dim=-1),
        "recorded expert ids must be all -1 (padding row) or all non-negative.",
    )
    _require_rows(
        ids < num_experts, f"recorded expert ids must be < num_experts ({num_experts}); found out-of-range ids."
    )
    if fixed_layers is not None:
        if routes.shape[1] != fixed_layers or state.expected_layer_indices != tuple(range(fixed_layers)):
            raise ValueError("fixed replay requires one route column per physical layer")
        if state.consumed_layer_indices != tuple(range(layer)):
            raise ValueError("fixed replay requires consumption in absolute layer order")
        # A missing capture must never turn into a native choice on a real
        # token. The V4 wire has distinct top-k IDs on every such row.
        aligned = ~missing if padding is None else missing == padding
        _require_rows(aligned, "fixed replay capture/padding mismatch")
        distinct = ids.sort(dim=-1).values.diff(dim=-1).ne(0).all(dim=-1)
        _require_rows(missing | distinct, "fixed replay requires distinct expert IDs on real rows")
    return _ReplayVisit(state, layer, slot, ids, missing if padding is None else missing | padding)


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
        visit = _recorded_visit(
            scores_TE,
            self.replay_layer_index,
            self._replay_visit_slots,
            self.top_k,
            self.num_experts,
            router_kwargs.get("padding_mask_T"),
        )
        native = super()._select_experts(scores_TE, expert_bias_E, **router_kwargs)
        return visit.consume(native)


class DeepSeekV4ReplayRouter(DeepSeekV4Router):
    """Fixed-action receiver for released V4 routers, independent of managed RL.

    A learned route may differ from current top-k. A hash route cannot differ
    from the frozen table at the actual input token, even in slot order.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV4Router.Config):
        replay_layers: int

    def __init__(self, config: Config):
        super().__init__(config)
        self.replay_layers = config.replay_layers

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        *,
        input_ids_T: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        visit = _recorded_visit(
            scores_TE,
            self.layer_id,
            (self.layer_id,),
            self.top_k,
            self.num_experts,
            router_kwargs.get("padding_mask_T"),
            fixed_layers=self.replay_layers,
        )
        if self.hash:
            if self.tid2eid.dtype != torch.int64 or self.tid2eid.shape != (self.vocab_size, self.top_k):
                raise ValueError("DeepSeek V4 replay requires the original integer tid2eid table")
            if (
                not isinstance(input_ids_T, torch.Tensor)
                or input_ids_T.dtype not in (torch.int32, torch.int64)
                or input_ids_T.device != scores_TE.device
                or input_ids_T.shape != (scores_TE.shape[0],)
            ):
                raise ValueError("DeepSeek V4 hash replay requires aligned integer input_ids_T")
            _require_rows((input_ids_T >= 0) & (input_ids_T < self.vocab_size), "invalid token ID for V4 hash replay")
        native = super()._select_experts(scores_TE, expert_bias_E, input_ids_T=input_ids_T, **router_kwargs)
        if self.hash:
            _require_rows(
                visit.padding | (native == visit.recorded).all(dim=-1),
                f"DeepSeek V4 hash capture disagrees with tid2eid at layer {self.layer_id}",
            )
        return visit.consume(native)
