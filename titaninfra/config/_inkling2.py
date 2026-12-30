# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mini architecture shared by offline planning, recipe validation and the decoder."""

from dataclasses import dataclass

from titaninfra.config._pipeline import MINI_NUM_EXPERTS

MINI_MAX_CONTEXT = 1_048_576


@dataclass(kw_only=True, frozen=True)
class Inkling2Loop:
    """Visit the same layers in [start, end) on each pass."""

    start: int
    end: int
    passes: int


@dataclass(kw_only=True, frozen=True)
class _Shape:
    dim: int
    num_layers: int
    num_heads: int
    num_experts: int
    expert_hidden_dim: int
    num_kv_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window: int = 1024
    full_attention_every: int = 6
    log_scaling_n_floor: int = 8192
    block_size: int = 6
    top_k: int = 8
    vocab_size: int = 201024
    output_vocab_size: int = 200058
    loop: Inkling2Loop
    message_gate_rank: int
    reference_revision: str | None = None


_DEBUG = _Shape(
    dim=64,
    num_layers=8,
    loop=Inkling2Loop(start=2, end=6, passes=3),
    message_gate_rank=4,
    num_heads=4,
    num_kv_heads=2,
    head_dim=16,
    d_rel=4,
    rel_extent=8,
    sliding_window=4,
    full_attention_every=2,
    block_size=2,
    num_experts=4,
    expert_hidden_dim=32,
    top_k=2,
    vocab_size=2020,
    output_vocab_size=2020,
)
MODEL_FLAVORS = {
    "Mini": _Shape(
        dim=2304,
        num_layers=24,
        num_heads=24,
        num_experts=MINI_NUM_EXPERTS,
        expert_hidden_dim=1152,
        loop=Inkling2Loop(start=6, end=18, passes=3),
        message_gate_rank=64,
        reference_revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
    ),
    "debugmodel": _DEBUG,
}
