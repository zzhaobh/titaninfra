# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""K3 matrix roles and logical blocks for the shared DistMuon implementation."""

import re

import torch
from torch.distributed.tensor import Shard
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.common.attention.kda import KDA
from torchtitan.models.common.feed_forward import DenseFeedForward

from titaninfra.models.kimi_k3.attention import KimiMLAAttention
from titaninfra.models.kimi_k3.model import KimiK3Model
from titaninfra.models.kimi_k3.moe import KimiLatentMoE
from titaninfra.optimizers._dist_muon_heads import HeadBlocks, declared_head_blocks
from titaninfra.optimizers._dist_muon_matrix import ep_edp_expert_layout


def _on_dp_axes(placement) -> ComputeLayout:
    return ComputeLayout(
        shardings_by_mesh_axis={
            MeshAxisName.DP_SHARD.value: placement,
            f"{MeshAxisName.DP_SHARD.value}_{MeshAxisName.CP.value}": placement,
        },
        compute_dtype=torch.bfloat16,
    )


def _per_expert_compute_layout(parallelism: ParallelismConfig) -> ComputeLayout:
    ep_size = parallelism.expert_parallel_degree
    if ep_size <= 0:
        raise ValueError("expert_parallel_degree must be positive")
    if ep_size == 1:
        return _on_dp_axes(Shard(0))
    return ep_edp_expert_layout()


def _attention_layouts(model: KimiK3Model.Config) -> tuple[dict[str, HeadBlocks], dict[str, HeadBlocks]]:
    """The shared block tables require the same logical row boundaries in every layer of each kind."""
    mla = kda = None
    mla_blocks: dict[str, HeadBlocks] = {}
    kda_blocks: dict[str, HeadBlocks] = {}
    for index, layer in enumerate(model.layers):
        attention = layer.attention
        if isinstance(attention, KimiMLAAttention.Config):
            if mla is not None and (
                mla.qk_nope_head_dim != attention.qk_nope_head_dim
                or mla.qk_rope_head_dim != attention.qk_rope_head_dim
                or mla.kv_lora_rank != attention.kv_lora_rank
                or mla.v_head_dim != attention.v_head_dim
            ):
                raise ValueError(f"K3 DistMuon requires consistent MLA block sizes at layers.{index}.")
            mla = attention
            mla_blocks = declared_head_blocks(attention)
        elif isinstance(attention, KDA.Config):
            if kda is not None and kda.head_dim != attention.head_dim:
                raise ValueError(f"K3 DistMuon requires consistent KDA head widths at layers.{index}.")
            kda = attention
            kda_blocks = declared_head_blocks(attention)
        else:
            raise ValueError(f"K3 DistMuon requires MLA or KDA attention at layers.{index}.")
    if mla is None or kda is None:
        raise ValueError("K3 DistMuon requires both MLA and KDA layers to build its matrix layouts.")
    return mla_blocks, kda_blocks


def build_kimi_k3_dist_muon_layout(
    model_config: KimiK3Model.Config,
    parallelism: ParallelismConfig,
) -> tuple[str, dict[str, ComputeLayout], tuple[BucketConfig, ...]]:
    if getattr(parallelism, "tensor_parallel_degree", 1) != 1:
        raise ValueError("K3 DistMuon requires tensor_parallel_degree=1")
    attention, delta_attention = _attention_layouts(model_config)
    owned = _on_dp_axes(Owned())

    # Preserve K3's existing FQN and bucket order. The low-rank input
    # and output matrices still belong to one whole-matrix owner.
    attention_shardings = {
        "wq_a": owned,
        "wq_b": _on_dp_axes(attention["wq_b.weight"].block_shard()),
        "wkv_a": _on_dp_axes(attention["wkv_a.weight"].block_shard()),
        "inner_attention.wkv_b": _on_dp_axes(attention["inner_attention.wkv_b.weight"].block_shard()),
        "gate": _on_dp_axes(attention["gate.weight"].block_shard()),
        "wo": owned,
    }
    per_kda_head = _on_dp_axes(delta_attention["q_proj.weight"].block_shard())
    delta_attention_shardings = {
        "q_proj": per_kda_head,
        "k_proj": per_kda_head,
        "v_proj": per_kda_head,
        "forget_a": owned,
        "forget_b": per_kda_head,
        "output_gate": per_kda_head,
        "output_proj": owned,
    }
    feed_forward_shardings = {"w13": _on_dp_axes(Shard(0)), "w2": owned}
    per_expert = _per_expert_compute_layout(parallelism)
    moe_shardings = {
        "routed_experts.w13": per_expert,
        "routed_experts.w2": per_expert,
        "router.gate": owned,
        **{f"shared_experts.{name}": layout for name, layout in feed_forward_shardings.items()},
        "routed_down": owned,
        "routed_up": owned,
    }

    compute_sharding_by_fqn: dict[str, ComputeLayout] = {}
    routed_fqns_per_layer, non_routed_fqns_per_layer = [], []
    for layer_id, layer in enumerate(model_config.layers):
        attention_table = (
            attention_shardings if isinstance(layer.attention, KimiMLAAttention.Config) else delta_attention_shardings
        )
        if isinstance(layer.feed_forward, DenseFeedForward.Config):
            feed_forward_table = feed_forward_shardings
        elif isinstance(layer.feed_forward, KimiLatentMoE.Config):
            if layer.feed_forward.num_experts % parallelism.expert_parallel_degree:
                raise ValueError(f"K3 DistMuon requires whole experts per EP rank at layers.{layer_id}")
            feed_forward_table = moe_shardings
        else:
            raise ValueError(f"K3 DistMuon requires dense or latent MoE projections at layers.{layer_id}")
        layer_shardings = {
            f"layers.{layer_id}.{module}.{name}.weight": layout
            for module, table in (
                ("attention", attention_table),
                ("feed_forward", feed_forward_table),
            )
            for name, layout in table.items()
        }
        compute_sharding_by_fqn |= layer_shardings
        routed_fqns_per_layer.append([fqn for fqn, layout in layer_shardings.items() if layout is per_expert])
        non_routed_fqns_per_layer.append([fqn for fqn, layout in layer_shardings.items() if layout is not per_expert])

    num_layers = len(model_config.layers)
    bucket_layer_ids = [[0]] + [list(range(first, min(first + 2, num_layers))) for first in range(1, num_layers, 2)]
    bucket_configs = []
    for layer_ids in bucket_layer_ids:
        name = "layers." + "-".join(map(str, layer_ids))
        non_routed = tuple(f for i in layer_ids for f in non_routed_fqns_per_layer[i])
        routed = tuple(f for i in layer_ids for f in routed_fqns_per_layer[i])
        bucket_configs.append(BucketConfig(name=name, patterns=non_routed))
        if routed:
            bucket_configs.append(BucketConfig(name=f"{name}.routed-experts", patterns=routed))

    # Escape every literal path component. In particular the dot inside
    # inner_attention.wkv_b must never match an unrelated projection.
    attention_names = "|".join(map(re.escape, attention_shardings | delta_attention_shardings))
    mlp_names = "|".join(map(re.escape, feed_forward_shardings | moe_shardings))
    muon_pattern = rf"^layers\.\d+\.(?:attention\.(?:{attention_names})|feed_forward\.(?:{mlp_names}))\.weight$"
    return muon_pattern, compute_sharding_by_fqn, tuple(bucket_configs)


def _verify_attention_blocks(model: torch.nn.Module, layouts: dict[str, ComputeLayout], members: dict) -> None:
    """Check the actual local stage, including a whole extra or missing head."""
    expected = {
        name for name in members if isinstance(layouts[name].shardings_by_mesh_axis.get("dp_shard"), BlockShard)
    }
    for path, module in model.named_modules():
        if not isinstance(module, (KimiMLAAttention, KDA)):
            continue
        prefix = canonical_fqn(path)
        if not re.fullmatch(r"layers\.\d+\.attention", prefix):
            continue
        for suffix, blocks in declared_head_blocks(module).items():
            name = f"{prefix}.{suffix}"
            if (
                name not in expected
                or tuple(members[name].shape) != blocks.shape
                or layouts[name] != _on_dp_axes(blocks.block_shard())
            ):
                raise ValueError(f"Invalid K3 DistMuon head boundaries for {name!r}")
            expected.remove(name)
    if expected:
        raise ValueError(f"Missing K3 DistMuon attention declarations for {sorted(expected)[:4]}")


def matrix_group(model, config, claimed):
    """Select named roles before the AdamW catch-all, retaining local PP order."""
    pattern = re.compile(config.pattern)
    layouts = config.compute_sharding_by_fqn
    members = {}
    pending = set()
    names = set()
    owners = {}
    layers = set()
    for raw, parameter in model.named_parameters(remove_duplicate=False):
        name = canonical_fqn(raw)
        layer = re.match(r"layers\.\d+\.", name)
        if layer:
            layers.add(layer.group())
        owner = owners.setdefault(id(parameter), name)
        if name in names or owner != name:
            raise ValueError(f"Duplicate or aliased K3 parameters {owner!r}, {name!r}")
        names.add(name)
        if bool(pattern.search(name)) != (name in layouts):
            raise ValueError(f"K3 DistMuon role and layout disagree for {name!r}")
        if name not in layouts:
            continue
        if raw in claimed or not parameter.requires_grad:
            raise ValueError(f"K3 DistMuon parameter {name!r} is frozen or shadowed")
        layout = layouts[name]
        placements = layout.shardings_by_mesh_axis
        placement = placements.get("dp_shard")
        if isinstance(placement, BlockShard):
            if parameter.ndim != 2 or parameter.shape[0] % sum(placement.block_sizes):
                raise ValueError(f"Invalid K3 DistMuon head boundaries for {name!r}")
        elif name.endswith(".w13.weight"):
            ndim = 4 if ".routed_experts." in name else 3
            if parameter.ndim != ndim or parameter.shape[-3] != 2:
                raise ValueError(f"K3 DistMuon requires separate gate and up matrices for {name!r}")
        elif parameter.ndim != (3 if ".routed_experts." in name else 2):
            raise ValueError(f"Invalid K3 DistMuon matrix shape for {name!r}")
        members[name] = parameter
        pending.add(raw)
    missing = [name for name in layouts if name.startswith(tuple(layers)) and name not in members]
    if missing or not members:
        raise ValueError(f"Missing K3 DistMuon matrix roles on this stage: {missing[:4]}")
    _verify_attention_blocks(model, layouts, members)
    claimed.update(pending)
    return {"params": list(members.values()), "param_names": list(members)}
