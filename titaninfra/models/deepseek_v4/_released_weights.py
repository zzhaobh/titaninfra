# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import torch

from titaninfra.models.deepseek_v3.state_dict_adapter import DeepSeekV3StateDictAdapter

if TYPE_CHECKING:
    from .model import DeepSeekV4Model


def validate_topology(spec: DeepSeekV4Model.Config, keys: set[str], *, hf: bool) -> None:
    """Inspect the source index before DCP reduces it to requested keys."""
    if any(key.startswith("model.layers.") for key in keys):
        raise ValueError("Legacy DeepSeek V4 checkpoints cannot initialize a released topology")
    if ("embed.weight" if hf else "tok_embeddings.weight") not in keys:
        # Partial expert conversions and policy-only MTP probes have no root.
        return
    if hf and any(key.endswith(".scale") for key in keys):
        raise ValueError("DeepSeek V4 requires dequantized weights, not the mixed FP4/FP8 storage layout")
    for index, layer in enumerate(spec.layers):
        prefix = f"layers.{index}"
        gate = f"{prefix}.ffn.gate" if hf else f"{prefix}.feed_forward.router"
        weight = f"{gate}.weight" if hf else f"{gate}.gate.weight"
        table = f"{gate}.tid2eid"
        uses_hash = index < layer.feed_forward.router.n_hash_layers
        if weight not in keys:
            raise ValueError(f"Legacy or incomplete DeepSeek V4 MoE layout, missing {weight}")
        if (table in keys) != uses_hash:
            raise ValueError(f"Incorrect DeepSeek V4 hash layout at {table}")
        if hf and (f"{gate}.bias" in keys) == uses_hash:
            raise ValueError(f"Incorrect DeepSeek V4 bias layout at {gate}")
        if hf:
            for expert in range(layer.feed_forward.num_experts):
                for name in ("w1", "w2", "w3"):
                    key = f"{prefix}.ffn.experts.{expert}.{name}.weight"
                    if key not in keys:
                        raise ValueError(f"Missing DeepSeek V4 expert: {key}")
        else:
            for name in ("w13", "w2"):
                key = f"{prefix}.feed_forward.routed_experts.{name}.weight"
                if key not in keys:
                    raise ValueError(f"Missing DeepSeek V4 projection: {key}")


def validate_hash_table(value: torch.Tensor, block, key: str) -> None:
    """Preserve integer routing identities, including the order in each row."""
    router = block.router
    expected = (router.vocab_size, router.top_k)
    if value.dtype != torch.int64 or tuple(value.shape) != expected:
        raise ValueError(f"Expected int64 shape {expected} for {key}")
    if value.is_meta:
        return
    from torch.distributed.tensor import DTensor

    local = value.to_local() if isinstance(value, DTensor) else value
    if local.numel() and ((local < 0) | (local >= block.num_experts)).any():
        raise ValueError(f"Expert ID out of range for {key}")
    if local.size(-1) == router.top_k and (local.sort(dim=-1).values.diff(dim=-1) == 0).any():
        raise ValueError(f"Repeated expert ID for {key}")


class ReleasedWeights(DeepSeekV3StateDictAdapter):
    # V4 converts its MTP layers to its own HF names (mtp.N.*) in to_hf().
    _MTP_SHARED_COPIES: dict[str, str] = {}

    hf_experts_key_fragment = "ffn.experts"

    def __init__(
        self,
        model_config: DeepSeekV4Model.Config,
        hf_assets_path: str | None,
    ):
        # V4 configs reuse the V3 decoder layout, so the V3 adapter's init
        # accepts them; the narrower subclass type trips pyrefly here.
        # pyrefly: ignore [bad-argument-type]
        super().__init__(model_config, hf_assets_path)

        self.from_hf_map = {
            "embed.weight": "tok_embeddings.weight",
            # Attention
            "layers.{}.attn.attn_sink": "layers.{}.attention.attn_sink.weight",
            "layers.{}.attn.kv_norm.weight": "layers.{}.attention.kv_norm.weight",
            "layers.{}.attn.q_norm.weight": "layers.{}.attention.q_norm.weight",
            "layers.{}.attn.wo_a.weight": "layers.{}.attention.wo_a.weight",
            "layers.{}.attn.wo_b.weight": "layers.{}.attention.wo_b.weight",
            "layers.{}.attn.wkv.weight": "layers.{}.attention.wkv.weight",
            "layers.{}.attn.wq_a.weight": "layers.{}.attention.wq_a.weight",
            "layers.{}.attn.wq_b.weight": "layers.{}.attention.wq_b.weight",
            # Norms
            "layers.{}.attn_norm.weight": "layers.{}.attention_norm.weight",
            "layers.{}.ffn_norm.weight": "layers.{}.ffn_norm.weight",
            # MoE
            "layers.{}.ffn.experts.{}.w1.weight": "layers.{}.feed_forward.routed_experts.w1_EFD",
            "layers.{}.ffn.experts.{}.w3.weight": "layers.{}.feed_forward.routed_experts.w3_EFD",
            "layers.{}.ffn.experts.{}.w2.weight": "layers.{}.feed_forward.routed_experts.w2.weight",
            "layers.{}.ffn.gate.weight": "layers.{}.feed_forward.router.gate.weight",
            "layers.{}.ffn.gate.bias": "layers.{}.feed_forward.expert_bias_E",
            "layers.{}.ffn.shared_experts.w1.weight": "layers.{}.feed_forward.shared_experts.w1.weight",
            "layers.{}.ffn.shared_experts.w3.weight": "layers.{}.feed_forward.shared_experts.w3.weight",
            "layers.{}.ffn.shared_experts.w2.weight": "layers.{}.feed_forward.shared_experts.w2.weight",
            # mHC
            "layers.{}.hc_attn_base": "layers.{}.hc_attn_base",
            "layers.{}.hc_attn_fn": "layers.{}.hc_attn_fn",
            "layers.{}.hc_attn_scale": "layers.{}.hc_attn_scale",
            "layers.{}.hc_ffn_base": "layers.{}.hc_ffn_base",
            "layers.{}.hc_ffn_fn": "layers.{}.hc_ffn_fn",
            "layers.{}.hc_ffn_scale": "layers.{}.hc_ffn_scale",
            # MTP
            "layers.{}.enorm.weight": "layers.{}.enorm.weight",
            "layers.{}.hnorm.weight": "layers.{}.hnorm.weight",
            "layers.{}.e_proj.weight": "layers.{}.e_proj.weight",
            "layers.{}.h_proj.weight": "layers.{}.h_proj.weight",
            "layers.{}.norm.weight": "layers.{}.mtp_norm.weight",
            "layers.{}.hc_head_base": "layers.{}.hc_head.hc_base",
            "layers.{}.hc_head_fn": "layers.{}.hc_head.hc_fn",
            "layers.{}.hc_head_scale": "layers.{}.hc_head.hc_scale",
            "hc_head_base": "hc_head_base",
            "hc_head_fn": "hc_head_fn",
            "hc_head_scale": "hc_head_scale",
            "norm.weight": "norm.weight",
            "head.weight": "lm_head.weight",
        }

        self.num_main_layers = len(model_config.layers)
        self.n_hash_layers = model_config.layers[0].feed_forward.router.n_hash_layers
        self.compress_ratios = model_config.compress_ratios
        for layer_id in range(model_config.n_layers):
            cr = self.compress_ratios[layer_id]
            if cr > 1:
                comp = "compressor" if cr == 4 else "compressor_128"
                self.from_hf_map.update(
                    {
                        f"layers.{layer_id}.attn.compressor.ape": (f"layers.{layer_id}.attention.{comp}.ape"),
                        f"layers.{layer_id}.attn.compressor.norm.weight": (
                            f"layers.{layer_id}.attention.{comp}.norm.weight"
                        ),
                        f"layers.{layer_id}.attn.compressor.wgate.weight": (
                            f"layers.{layer_id}.attention.{comp}.wgate.weight"
                        ),
                        f"layers.{layer_id}.attn.compressor.wkv.weight": (
                            f"layers.{layer_id}.attention.{comp}.wkv.weight"
                        ),
                    }
                )
            if cr == 4:
                self.from_hf_map.update(
                    {
                        f"layers.{layer_id}.attn.indexer.compressor.ape": (
                            f"layers.{layer_id}.attention.indexer.compressor.ape"
                        ),
                        f"layers.{layer_id}.attn.indexer.compressor.norm.weight": (
                            f"layers.{layer_id}.attention.indexer.compressor.norm.weight"
                        ),
                        f"layers.{layer_id}.attn.indexer.compressor.wgate.weight": (
                            f"layers.{layer_id}.attention.indexer.compressor.wgate.weight"
                        ),
                        f"layers.{layer_id}.attn.indexer.compressor.wkv.weight": (
                            f"layers.{layer_id}.attention.indexer.compressor.wkv.weight"
                        ),
                        f"layers.{layer_id}.attn.indexer.wq_b.weight": (
                            f"layers.{layer_id}.attention.indexer.wq_b.weight"
                        ),
                        f"layers.{layer_id}.attn.indexer.weights_proj.weight": (
                            f"layers.{layer_id}.attention.indexer.weights_proj.weight"
                        ),
                    }
                )
            # pyrefly: ignore [missing-attribute]
            if layer_id < model_config.layers[0].feed_forward.router.n_hash_layers:
                self.from_hf_map.update(
                    {
                        f"layers.{layer_id}.ffn.gate.tid2eid": f"layers.{layer_id}.feed_forward.router.tid2eid",
                    }
                )

    @staticmethod
    def _abstract_key(key: str, count: int) -> str:
        return re.sub(r"(\d+)", "{}", key, count=count)

    @staticmethod
    def _first_number(key: str) -> str:
        match = re.search(r"\d+", key)
        if match is None:
            raise ValueError(f"Expected a layer number in key: {key}")
        return match.group(0)

    @staticmethod
    def _is_v4_special_titan_key(key: str) -> bool:
        return any(t in key for t in ("compressor", "indexer", "tid2eid"))

    @staticmethod
    def _is_v4_special_hf_key(key: str) -> bool:
        return any(t in key for t in ("compressor", "indexer", "tid2eid"))

    def _can_delegate_titan_key(self, key: str, to_hf_map: dict[str, str]) -> bool:
        if key in to_hf_map or self._is_expert_weight_key(key):
            return True
        if key.startswith("mtp_layers."):
            abstract_key = self._abstract_key(key, count=1).replace(
                "mtp_layers.{}.",
                "layers.{}.",
                1,
            )
            return abstract_key in to_hf_map
        if "layers" in key:
            return self._abstract_key(key, count=1) in to_hf_map
        return False

    def _can_delegate_hf_key(self, key: str) -> bool:
        if key in self.from_hf_map or self.hf_experts_key_fragment in key:
            return True
        if "layers" in key:
            count = 2 if self.hf_experts_key_fragment in key else 1
            return self._abstract_key(key, count=count) in self.from_hf_map
        return False

    def to_hf(self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False) -> dict[str, Any]:
        # DCP requests this layout to construct a *read* target. V4StorageReader
        # already exposes logical names/shapes for both formats. No requantization.
        del to_quantized_layout
        # The local decoder registers only mtp.N. The shared V3 conversion
        # understands mtp_layers.N and performs the actual split for experts.
        state_dict = self._native_fused_linears_to_hf(
            {k.replace("mtp.", "mtp_layers.", 1): v for k, v in state_dict.items()}
        )
        to_hf_map = {v: k for k, v in self.from_hf_map.items()}
        hf_state_dict = {}
        delegated_state_dict = {}

        for key, value in state_dict.items():
            if self._is_v4_special_titan_key(key) and key in to_hf_map:
                new_key = to_hf_map[key]
                hf_state_dict[new_key] = value
            elif "attention.attn_sink.weight" in key:
                new_key, layer_num = self._map_to_hf_layer_key(key, to_hf_map)
                hf_state_dict[new_key.format(layer_num)] = value.squeeze(-1)
            elif (
                key.startswith("layers.")
                and key.endswith(".feed_forward.expert_bias_E")
                and int(self._first_number(key)) < self.n_hash_layers
            ):
                # A hash table determines the experts. No selection bias is
                # stored for these layers in the released format.
                continue
            elif self._can_delegate_titan_key(key, to_hf_map):
                delegated_state_dict[key] = value
            else:
                raise ValueError(f"Unknown DeepSeek V4 native key: {key}")

        if delegated_state_dict:
            hf_state_dict.update(super().to_hf(delegated_state_dict))
        # The shared V3 conversion numbers MTP layers after the main layers.
        for key in list(hf_state_dict):
            if key.startswith("layers."):
                layer_num = int(self._first_number(key))
                if layer_num >= self.num_main_layers:
                    mtp_key = key.replace(
                        f"layers.{layer_num}.",
                        f"mtp.{layer_num - self.num_main_layers}.",
                        1,
                    )
                    hf_state_dict[mtp_key] = hf_state_dict.pop(key)
        return hf_state_dict

    def from_hf(self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False) -> dict[str, Any]:
        del is_quantized_layout
        if any(
            key.endswith(".scale") or value.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.int64)
            for key, value in hf_state_dict.items()
        ):
            raise ValueError("DeepSeek V4 requires dequantized weights, not the mixed FP4/FP8 storage layout")
        if any(k.startswith("model.layers.") for k in hf_state_dict):
            raise ValueError("Legacy DeepSeek V4 checkpoints cannot initialize a released topology")
        # DCP also converts components in isolation. A complete checkpoint
        # must account for every real layer before any expert is regrouped.
        full = {"embed.weight", "head.weight", "norm.weight"} <= hf_state_dict.keys()
        if full and not self.local_experts_indices:
            validate_topology(self.model_config, set(hf_state_dict), hf=True)
            self._check_predictors(hf_state_dict)
        state_dict = {}
        delegated_hf_state_dict = {}

        for key, value in hf_state_dict.items():
            if key == "norm.weight":
                # Root RMSNorm is shared. Keep it outside V3's decoder-wide
                # MTP check, whose required projection is the fused eh_proj.
                state_dict[key] = value
                continue
            if key.startswith("layers.") and int(self._first_number(key)) >= self.num_main_layers:
                raise ValueError(f"Unexpected DeepSeek V4 backbone index: {key}")
            if key.startswith("mtp."):
                layer_num = int(self._first_number(key))
                if layer_num >= len(self.model_config.mtp_layers):
                    raise ValueError(f"Unexpected DeepSeek V4 prediction depth: {key}")
                key = key.replace(
                    f"mtp.{layer_num}.",
                    f"layers.{self.num_main_layers + layer_num}.",
                    1,
                )
            if self.hf_experts_key_fragment in key:
                layer = int(self._first_number(key))
                blocks = self.model_config.layers
                block = blocks[layer] if layer < len(blocks) else self.model_config.mtp_layers[layer - len(blocks)]
                expert = key.split(".experts.", 1)[1].split(".", 1)[0]
                if not expert.isdecimal() or int(expert) >= block.feed_forward.num_experts:
                    raise ValueError(f"Unexpected expert index for {key}")
            if self._is_v4_special_hf_key(key) and key in self.from_hf_map:
                new_key = self.from_hf_map[key]
                if "tid2eid" in key:
                    layer = int(self._first_number(key))
                    block = self.model_config.layers[layer].feed_forward
                    validate_hash_table(value, block, key)
                    if block.load_balance_coeff is not None:
                        state_dict[f"layers.{layer}.feed_forward.expert_bias_E"] = torch.zeros(
                            block.num_experts, device=value.device, dtype=torch.float32
                        )
                state_dict[new_key] = value
            elif "attn.attn_sink" in key:
                new_key, layer_num = self._map_from_hf_layer_key(
                    self._abstract_key(key, count=1), self._first_number(key)
                )
                state_dict[new_key.format(layer_num)] = value.unsqueeze(-1)
            elif self._can_delegate_hf_key(key):
                delegated_hf_state_dict[key] = value
            else:
                raise ValueError(f"Unknown DeepSeek V4 checkpoint key: {key}")

        if delegated_hf_state_dict:
            state_dict.update(super().from_hf(delegated_hf_state_dict))
        return {k.replace("mtp_layers.", "mtp.", 1): v for k, v in state_dict.items()}

    def _check_predictors(self, weights: dict[str, Any]) -> None:
        for depth, block in enumerate(self.model_config.mtp_layers):
            prefix = f"mtp.{depth}"
            for name in ("e_proj", "h_proj", "enorm", "hnorm", "norm", "ffn.gate"):
                key = f"{prefix}.{name}.weight"
                if key not in weights:
                    raise ValueError(f"Missing DeepSeek V4 predictor key: {key}")
            for expert in range(block.feed_forward.num_experts):
                for name in ("w1", "w2", "w3"):
                    key = f"{prefix}.ffn.experts.{expert}.{name}.weight"
                    if key not in weights:
                        raise ValueError(f"Missing DeepSeek V4 predictor expert: {key}")
