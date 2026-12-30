# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model-config transformation swapping MoE routers for replay routers (R3).

Managed RL uses only apply_expert_replay_transform. A separate private V4
entry exercises fixed actions without advertising a managed worker.

Applied to the resolved model config BEFORE model construction: every router
config of one of the two verified exact types found at
``layers.N.feed_forward.router`` is cloned field-by-field into an
``ExpertReplayRouter.Config`` carrying the physical hidden-layer index ``N``
and the ordered route slots for its visits:

* Non-loop models: ``replay_visit_slots=(N,)`` and the returned expectation is
  the tuple of MoE global layer indices ``N`` — identical to legacy R3.
* Looped models (``model_config.loop`` with ``start``/``end``/``passes``):
  ``replay_visit_slots`` lists the visit slot columns for each loop stage of
  physical layer ``N`` (matching vLLM's per-visit capture order), and the
  returned expectation is the sorted tuple of route slots of all transformed
  MoE visits. A physical router called once per loop pass resolves successive
  entries of its ``replay_visit_slots`` on each visit.

Upstream router code and every other config field stay untouched — no
TorchTitan source is modified. Any other router config type (subclasses
included) is rejected.

Misconfigured models fail loudly at transform time, before any GPU model is
built: router configs outside the expected FQN, unknown router subclasses,
auxiliary-loss routers, duplicate or missing (noncontiguous) MoE layers,
loop metadata disagreeing with ``ExpertReplayConfig``, and architectures that
disagree with the ``ExpertReplayConfig`` spec. Reapplying the transform to an
already transformed config is rejected the same way.
"""

from __future__ import annotations

import dataclasses
import re

from torchtitan.models.common.moe import TokenChoiceTopKRouter

from titaninfra.config import ExpertReplayConfig
from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router
from titaninfra.models.expert_replay.router import DeepSeekV4ReplayRouter, ExpertReplayRouter
from titaninfra.rl.expert_replay.visits import layer_visit_schedule, layer_visit_slots_by_layer

__all__ = ["apply_expert_replay_transform"]

_ROUTER_FQN = re.compile(r"^layers\.(\d+)\.feed_forward\.router$")

# Exact-type whitelist: the two verified production router configs. Anything
# else — QuantileBalancedTopKRouter.Config, a bare subclass such as the
# test OddRouter, or an already-transformed ExpertReplayRouter.Config — is
# rejected loudly. Do NOT widen to isinstance: unknown router semantics must
# never be silently replayed.
_SUPPORTED_ROUTER_CONFIG_TYPES = (
    TokenChoiceTopKRouter.Config,
    DeepSeekV3Router.Config,
)


def _router_fields(cfg: TokenChoiceTopKRouter.Config) -> dict:
    return {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg) if f.init}


def apply_expert_replay_transform(
    model_config,
    spec: ExpertReplayConfig,
) -> tuple[int, ...]:
    """Replace every supported MoE router config with an ``ExpertReplayRouter.Config``.

    ``model_config`` is the resolved model config, mutated in place. Returns
    the sorted route-column slots expected to be consumed once per forward —
    for non-loop models these are the MoE global layer indices (e.g.
    ``(1, ..., 26)`` for Kimi-VL), and for looped models they are the per-visit
    slot indices covering every MoE execution stage.
    """
    if not isinstance(spec, ExpertReplayConfig):
        raise ValueError(f"spec must be an ExpertReplayConfig, got {type(spec).__name__}.")

    loop = getattr(model_config, "loop", None)
    visit_slots_map: dict[int, tuple[int, ...]] | None = None
    if loop is not None:
        loop_start = getattr(loop, "start", None)
        loop_end = getattr(loop, "end", None)
        loop_passes = getattr(loop, "passes", None)
        if (spec.loop_start, spec.loop_end, spec.loop_passes) != (loop_start, loop_end, loop_passes):
            raise ValueError(
                "expert replay loop topology disagrees with model loop: "
                f"spec=({spec.loop_start}, {spec.loop_end}, {spec.loop_passes}), "
                f"model=({loop_start}, {loop_end}, {loop_passes})."
            )
        layers = getattr(model_config, "layers", None)
        if layers is not None and len(layers) != spec.num_hidden_layers:
            raise ValueError(
                f"expert replay spec num_hidden_layers={spec.num_hidden_layers} disagrees with "
                f"physical model layers={len(layers)} for loop model."
            )
        schedule = layer_visit_schedule(
            spec.num_hidden_layers,
            loop_start=spec.loop_start,
            loop_end=spec.loop_end,
            loop_passes=spec.loop_passes,
        )
        visit_slots_map = layer_visit_slots_by_layer(schedule)
        effective = getattr(model_config, "effective_layers", None)
        if effective is not None and effective != spec.num_route_layers:
            raise ValueError(
                f"expert replay num_route_layers={spec.num_route_layers} disagrees with "
                f"model effective_layers={effective}."
            )
    elif spec.loop_start is not None:
        raise ValueError("expert replay spec declares loop bounds but model_config has no 'loop' attribute.")

    # Materialize before mutating: traverse walks the live config tree.
    entries = list(model_config.traverse(TokenChoiceTopKRouter.Config))
    if not entries:
        raise ValueError(
            f"no {TokenChoiceTopKRouter.Config.__qualname__} found in the "
            "model config; expert replay requires a MoE model."
        )
    replacements: list[tuple[int, object, object, TokenChoiceTopKRouter.Config, tuple[int, ...]]] = []
    seen: set[int] = set()
    for fqn, cfg, parent, attr in entries:
        match = _ROUTER_FQN.match(fqn)
        if match is None or parent is None or attr is None:
            raise ValueError(
                f"expert replay only supports router configs at 'layers.N.feed_forward.router', found '{fqn}'."
            )
        layer_index = int(match.group(1))
        if layer_index in seen:
            raise ValueError(
                f"duplicate MoE layer index {layer_index} at '{fqn}'; each hidden layer may own at most one router."
            )
        seen.add(layer_index)
        if type(cfg) not in _SUPPORTED_ROUTER_CONFIG_TYPES:
            raise ValueError(
                f"unsupported router config subclass {type(cfg).__name__} at "
                f"'{fqn}'; expert replay only supports the exact "
                f"{TokenChoiceTopKRouter.Config.__qualname__} (production "
                f"Kimi path) or {DeepSeekV3Router.Config.__qualname__} "
                f"(DeepSeek compatible path)."
            )
        if cfg.aux_loss is not None:
            raise ValueError(f"auxiliary-loss routers are not supported by expert replay, found aux_loss at '{fqn}'.")
        if cfg.top_k != spec.top_k or cfg.num_experts != spec.num_experts:
            raise ValueError(
                f"router at '{fqn}' (top_k={cfg.top_k}, "
                f"num_experts={cfg.num_experts}) disagrees with the expert "
                f"replay spec (top_k={spec.top_k}, "
                f"num_experts={spec.num_experts})."
            )
        if layer_index >= spec.num_hidden_layers:
            raise ValueError(
                f"MoE layer index {layer_index} exceeds the spec's num_hidden_layers={spec.num_hidden_layers}."
            )
        if visit_slots_map is None:
            visit_slots = (layer_index,)
        else:
            visit_slots = visit_slots_map.get(layer_index, ())
            if not visit_slots:
                raise ValueError(
                    f"MoE layer {layer_index} has no visits in the loop schedule; check model loop bounds."
                )
        replacements.append((layer_index, parent, attr, cfg, visit_slots))

    layer_indices = sorted(layer_index for layer_index, _, _, _, _ in replacements)
    first, count = layer_indices[0], len(layer_indices)
    if layer_indices != list(range(first, first + count)):
        raise ValueError(
            "MoE layers must form one contiguous global index range, got "
            f"{tuple(layer_indices)} (a missing MoE layer leaves a gap)."
        )

    expected_slots: set[int] = set()
    for layer_index, parent, attr, cfg, visit_slots in replacements:
        setattr(
            parent,
            attr,
            ExpertReplayRouter.Config(
                replay_layer_index=layer_index,
                replay_visit_slots=visit_slots,
                **_router_fields(cfg),
            ),
        )
        expected_slots.update(visit_slots)
    return tuple(sorted(expected_slots))


def _apply_v4_fixed_replay_transform(model_config, spec: ExpertReplayConfig) -> tuple[int, ...]:
    """Bind a complete, auxiliary-free V4 trunk to explicitly supplied fixed actions.

    Keep this out of the managed transform until worker capture, publication
    and restart have been verified. The ordinary replay_microbatch boundary
    requires actual packed data and enforces consumption of every column.
    """
    from torchtitan.models.common import MoE, SqrtSoftplus

    from titaninfra.config._decoder import v4_routes_match
    from titaninfra.models.deepseek_v4.attention import DeepSeekV4Attention
    from titaninfra.models.deepseek_v4.model import DeepSeekV4Model
    from titaninfra.models.deepseek_v4.moe import DeepSeekV4Router

    if type(model_config) is not DeepSeekV4Model.Config or not model_config.released_layout:
        raise ValueError("fixed V4 replay requires a released layout")
    if not isinstance(spec, ExpertReplayConfig) or not spec.enabled:
        raise ValueError("fixed V4 replay requires an enabled ExpertReplayConfig")
    if model_config.mtp_layers or spec.loop_start is not None or getattr(model_config, "loop", None) is not None:
        raise ValueError("fixed V4 replay does not support MTP or loop visits")
    depth = len(model_config.layers)
    if spec.num_hidden_layers != depth or spec.num_route_layers != depth:
        raise ValueError("fixed V4 replay requires one route slot per physical layer")
    entries = list(model_config.traverse(TokenChoiceTopKRouter.Config))
    if len(entries) != depth or {fqn for fqn, *_ in entries} != {
        f"layers.{i}.feed_forward.router" for i in range(depth)
    }:
        raise ValueError("fixed V4 replay requires a routed MoE at every physical layer")

    # Validate and construct all replacements before mutating any component.
    replacements = []
    for index, layer in enumerate(model_config.layers):
        attn = layer.attention
        ffn = layer.feed_forward
        if type(attn) is not DeepSeekV4Attention.Config or attn.layer_id != index or attn.n_layers != depth:
            raise ValueError(f"fixed V4 replay requires the original layer topology at layer {index}")
        if type(ffn) is not MoE.Config or type(ffn.router) is not DeepSeekV4Router.Config:
            raise ValueError(f"fixed V4 replay requires the native DeepSeekV4Router at layer {index}")
        cfg = ffn.router
        if cfg.aux_loss is not None or attn.inner_attention.aux_loss is not None:
            raise ValueError(f"fixed V4 replay excludes auxiliary losses at layer {index}")
        dispatcher = ffn.routed_experts.token_dispatcher
        if (
            type(cfg.layer_id) is not int
            or cfg.layer_id != index
            or cfg.ordered_topk is not True
            or type(cfg.score_func) is not SqrtSoftplus.Config
            or cfg.num_experts != spec.num_experts
            or cfg.top_k != spec.top_k
            or cfg.vocab_size != model_config.vocab_size
            or cfg.gate.in_features != model_config.dim
            or cfg.gate.out_features != spec.num_experts
            or ffn.num_experts != spec.num_experts
            or dispatcher.num_experts != spec.num_experts
            or dispatcher.top_k != spec.top_k
            or not v4_routes_match(
                {"layers": cfg.n_hash_layers, "vocab": cfg.vocab_size, "experts": cfg.num_experts, "top_k": cfg.top_k}
            )
        ):
            raise ValueError(f"fixed V4 replay requires the original ordered router topology at layer {index}")
        replacements.append(DeepSeekV4ReplayRouter.Config(replay_layers=depth, **_router_fields(cfg)))

    for layer, router in zip(model_config.layers, replacements, strict=True):
        layer.feed_forward.router = router
    return tuple(range(depth))
