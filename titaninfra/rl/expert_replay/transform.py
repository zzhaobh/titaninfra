# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model-config transformation swapping Kimi MoE routers for replay routers (R3).

Applied to the resolved model config BEFORE model construction: every router
config of one of the two verified exact types found at
``layers.N.feed_forward.router`` is cloned field-by-field into an
``ExpertReplayRouter.Config`` carrying the global hidden-layer index ``N``:

* ``torchtitan TokenChoiceTopKRouter.Config`` — the production Kimi path:
  the RL trainer resolves ``kimi_k2_7/Kimi-VL-A3B`` through
  ``titaninfra.engine.pretrain._load_model_spec`` to a
  ``KimiK25Model.Config`` whose routers are the exact upstream base type.
* ``titaninfra DeepSeekV3Router.Config`` — the DeepSeek-compatible path
  (e.g. the ``kimi_vl_a3b``/Moonlight flavors with group-limited routing).

Upstream router code and every other config field stay untouched — no
TorchTitan source is modified. Any other router config type (subclasses
included) is rejected.

Misconfigured models fail loudly at transform time, before any GPU model is
built: router configs outside the expected FQN, unknown router subclasses,
auxiliary-loss routers, duplicate or missing (noncontiguous) MoE layers, and
architectures that disagree with the ``ExpertReplayConfig`` spec. Reapplying
the transform to an already transformed config is rejected the same way.
"""

from __future__ import annotations

import dataclasses
import re

from torchtitan.models.common.moe import TokenChoiceTopKRouter

from titaninfra.models.deepseek_v3.moe import DeepSeekV3Router
from titaninfra.models.expert_replay.router import ExpertReplayRouter
from titaninfra.rl.expert_replay import ExpertReplayConfig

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


def apply_expert_replay_transform(
    model_config,
    spec: ExpertReplayConfig,
) -> tuple[int, ...]:
    """Replace every supported Kimi MoE router config with an ``ExpertReplayRouter.Config``.

    ``model_config`` is the resolved model config (production Kimi K2 or
    DeepSeek-compatible), mutated in place. Returns the sorted MoE global
    layer indices — ``(1, ..., 26)`` for the pinned 27-hidden-layer topology
    (dense layer 0, MoE layers 1 through 26).
    """
    if not isinstance(spec, ExpertReplayConfig):
        raise ValueError(f"spec must be an ExpertReplayConfig, got {type(spec).__name__}.")
    # Materialize before mutating: traverse walks the live config tree.
    entries = list(model_config.traverse(TokenChoiceTopKRouter.Config))
    if not entries:
        raise ValueError(
            f"no {TokenChoiceTopKRouter.Config.__qualname__} found in the "
            "model config; expert replay requires a MoE model."
        )
    replacements: list[tuple[int, object, object, TokenChoiceTopKRouter.Config]] = []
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
        replacements.append((layer_index, parent, attr, cfg))

    layer_indices = sorted(layer_index for layer_index, _, _, _ in replacements)
    first, count = layer_indices[0], len(layer_indices)
    if layer_indices != list(range(first, first + count)):
        raise ValueError(
            "MoE layers must form one contiguous global index range, got "
            f"{tuple(layer_indices)} (a missing MoE layer leaves a gap)."
        )

    for layer_index, parent, attr, cfg in replacements:
        cloned = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg) if f.init}
        setattr(
            parent,
            attr,
            ExpertReplayRouter.Config(
                replay_layer_index=layer_index,
                **cloned,
            ),
        )
    return tuple(layer_indices)
