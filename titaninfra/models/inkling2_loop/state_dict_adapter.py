# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native Inkling 2 Mini training weights and canonical floating-point HF VLM weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.tensor import DTensor
from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    from .model import Inkling2Mini


_ROOT_KEYS = {
    "tok_embeddings.weight": "model.language_model.embed_tokens.weight",
    "embed_norm.weight": "model.language_model.embed_tokens.embed_norm.weight",
    "norm.weight": "model.language_model.norm.weight",
    "lm_head.weight": "lm_head.weight",
    "final_query": "model.language_model.final_input.query",
    "message_query": "model.language_model.message_input.query",
}

_LAYER_KEYS = {
    "attention.wq.weight": "self_attn.q_proj.linear.weight",
    "attention.wk.weight": "self_attn.k_proj.linear.weight",
    "attention.wv.weight": "self_attn.v_proj.linear.weight",
    "attention.wo.weight": "self_attn.o_proj.linear.weight",
    "attention.wgate.weight": "self_attn.o_proj.gate_proj.weight",
    "attention.wsink.weight": "self_attn.sink_proj.weight",
    "attention.wr.weight": "self_attn.relative_position_bias.linear.weight",
    "attention.q_scale": "self_attn.q_proj.norm.scale",
    "attention.rel_scale": "self_attn.relative_position_bias.norm.scale",
    "attention.rel_proj": "self_attn.relative_position_bias.proj",
    "attn_query": "attention_input.query",
    "mlp_query": "mlp_input.query",
    "attention_conv": "post_attention_convolution.conv1d.weight",
    "ffn_conv": "post_mlp_convolution.conv1d.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "feed_forward.routed_experts.w13.weight": "mlp.experts.gate_up_proj",
    "feed_forward.routed_experts.w2.weight": "mlp.experts.down_proj",
    "feed_forward.router.gate.weight": "mlp.gate.weight",
    "feed_forward.expert_bias_E": "mlp.gate.e_score_correction_bias",
    **{
        f"message_gates.{stream}.{proj}.weight": f"{stream}_message_gate.{proj}.weight"
        for stream in ("q", "k", "v", "mlp")
        for proj in ("down_proj", "forget_gate_proj", "message_gate_proj")
    },
}

_PACKED_CHECKPOINT_ERROR = (
    "Convert the published Inkling 2 Mini snapshot with scripts/tools/convert_inkling2_loop.py first."
)


def _unique_index_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate HF index key: {key}")
        result[key] = value
    return result


def _vision_keys(num_layers: int):
    roots = {
        "class_embedding": "embeddings.class_embedding",
        "cls_position_embedding": "embeddings.cls_position_embedding",
        "position_embedding": "embeddings.position_embedding.weight",
        "patch_embed.weight": "embeddings.patch_embedding.weight",
        "pre_layernorm.weight": "pre_layernorm.weight",
        "pre_layernorm.bias": "pre_layernorm.bias",
        "merger.linear_fc1.weight": "merger.linear_1.weight",
        "merger.linear_fc2.weight": "merger.linear_2.weight",
    }
    layers = {
        "norm1": "layernorm_before",
        "norm2": "layernorm_after",
        "attn.wq": "self_attn.q_proj",
        "attn.wk": "self_attn.k_proj",
        "attn.wv": "self_attn.v_proj",
        "attn.proj": "self_attn.out_proj",
        "mlp.linear_fc1": "mlp.fc1",
        "mlp.linear_fc2": "mlp.fc2",
    }
    for i in range(num_layers):
        for name in ("lambda_1", "lambda_2"):
            roots[f"layers.{i}.{name}"] = f"layers.{i}.{name}"
        for src, dst in layers.items():
            for param in ("weight", "bias"):
                roots[f"layers.{i}.{src}.{param}"] = f"layers.{i}.{dst}.{param}"
    return {f"vision_encoder.{src}": f"model.vision_tower.{dst}" for src, dst in roots.items()}


class Inkling2StateDictAdapter(StateDictAdapter):
    def __init__(self, model_config: Inkling2Mini.Config, hf_assets_path: str | None):
        if (
            model_config.reference_revision
            and hf_assets_path
            and (config_path := Path(hf_assets_path) / "config.json").is_file()
        ):
            config = json.loads(config_path.read_bytes())
            if "text_config" in config:
                model_config.validate_text_config(config["text_config"])
        super().__init__(model_config, hf_assets_path)
        self._to_hf = dict(_ROOT_KEYS)
        for i, layer in enumerate(model_config.layers):
            full = layer.attention.inner_attention.is_full_attention
            keys = dict(_LAYER_KEYS)
            if i == 0:
                del keys["attn_query"]
            if layer.message_gate is None:
                keys = {k: v for k, v in keys.items() if not k.startswith("message_gates.")}
            keys["attention_norm.weight"] = "q_input_layernorm.weight" if full else "input_layernorm.weight"
            for proj in ("k", "v"):
                conv = f"self_attn.{proj}_proj.sconv."
                keys[f"attention.{proj}_conv_weight"] = conv + ("static_weight" if full else "conv1d.weight")
                if full:
                    keys[f"attention.w{proj}_taps.weight"] = conv + "weight_proj.weight"
                    keys[f"{proj}_norm.weight"] = f"{proj}_input_layernorm.weight"
            self._to_hf.update(
                (f"layers.{i}.{native}", f"model.language_model.layers.{i}.{hf}") for native, hf in keys.items()
            )
        if vision := getattr(model_config, "vision_encoder", None):
            self._to_hf.update(_vision_keys(vision.num_layers))
        self._from_hf = {hf: native for native, hf in self._to_hf.items()}

    def finalize_hf_export(self, path: Path) -> None:
        from titaninfra.data.inkling2_base import finalize_base_sft_export

        finalize_base_sft_export(path, tokenizer_path=self.hf_assets_path)

    def to_hf(
        self, state_dict: dict[str, torch.Tensor], *, to_quantized_layout: bool = False
    ) -> dict[str, torch.Tensor]:
        if to_quantized_layout:
            raise ValueError(_PACKED_CHECKPOINT_ERROR)
        result = {}
        for key, weight in state_dict.items():
            if key.endswith(".routed_experts.w13.weight"):
                # A feature shard owns disjoint row ranges in [gate rows, up rows].
                # The HF storage reader only accepts contiguous slices per rank.
                if isinstance(weight, DTensor) and any(p.is_shard(2) for p in weight.placements):
                    raise ValueError(
                        "HF I/O does not support feature-sharded W13; use expert-axis sharding or native DCP."
                    )
                weight = weight.flatten(1, 2)
            result[self._to_hf[key]] = weight
        return result

    def from_hf(
        self,
        hf_state_dict: dict[str, torch.Tensor],
        *,
        is_quantized_layout: bool = False,
    ) -> dict[str, torch.Tensor]:
        if is_quantized_layout:
            raise ValueError(_PACKED_CHECKPOINT_ERROR)
        return {
            self._from_hf[key]: (weight.unflatten(1, (2, -1)) if key.endswith(".experts.gate_up_proj") else weight)
            for key, weight in hf_state_dict.items()
        }

    @staticmethod
    def validate_hf_assets(model_config: Inkling2Mini.Config, path: Path) -> None:
        if (path / "hf_quant_config.json").exists():
            raise ValueError(_PACKED_CHECKPOINT_ERROR)
        config_path = path / "config.json"
        if not config_path.exists() and not model_config.reference_revision:
            return
        config = json.loads(config_path.read_bytes())
        if "quantization_config" in config or "quantization_config" in config.get("text_config", {}):
            raise ValueError(_PACKED_CHECKPOINT_ERROR)
        if model_config.reference_revision:
            if config.get("model_type") != "inkling2_loop" or "text_config" not in config:
                raise ValueError("Inkling 2 Mini requires model_type=inkling2_loop and text_config")
            model_config.validate_text_config(config["text_config"])

    def get_hf_storage_reader(
        self,
        path: str,
        from_quantized: bool = False,
        *,
        thread_count: int | None = None,
    ) -> HuggingFaceStorageReader:
        if from_quantized:
            raise ValueError(_PACKED_CHECKPOINT_ERROR)
        source = Path(path)
        self.validate_hf_assets(self.model_config, source)
        reader = super().get_hf_storage_reader(path, thread_count=thread_count)
        # DCP loads only requested keys and casts into the destination buffers.
        expected = self._base_hf_metadata()
        metadata = reader.read_metadata()
        actual = metadata.state_dict_metadata
        if different := actual.keys() ^ expected.keys():
            raise ValueError(f"Missing or unexpected HF tensor: {min(different)}")
        for key, tensor in expected.items():
            entry = actual[key]
            if len(entry.chunks) != 1 or entry.size != tensor.shape or entry.chunks[0].sizes != tensor.shape:
                raise ValueError(f"Duplicate or wrong shape for HF tensor: {key}")
            if entry.properties.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                raise ValueError(f"Expected floating-point HF tensor: {key}")
        index = source / "model.safetensors.index.json"
        if index.is_file():
            files = json.loads(index.read_bytes(), object_pairs_hook=_unique_index_keys)["weight_map"]
            if different := files.keys() ^ expected.keys():
                raise ValueError(f"Missing or unexpected HF index key: {min(different)}")
            for item, info in metadata.storage_data.items():
                if files[item.fqn] != Path(info.relative_path).name:
                    raise ValueError(f"Wrong HF shard for {item.fqn}")
        return reader

    def _base_hf_metadata(self) -> dict[str, torch.Tensor]:
        """Describe the original HF weights even after a LoRA config transform."""
        with torch.device("meta"):
            state = self.model_config.build().state_dict()
            # TorchTitan marks LoRA factors NEW in its fresh-start view. Rebuild
            # that inventory only for the reader. Export must never drop factors.
            for name in self._to_hf:
                if not name.endswith(".weight") or name not in state:
                    continue
                prefix = name.removesuffix(".weight")
                a, b = f"{prefix}.lora_a.weight", f"{prefix}.lora_b.weight"
                if a in state and b in state:
                    del state[a], state[b]
            if unknown := state.keys() - self._to_hf.keys():
                raise ValueError(f"Unexpected native tensor in Mini HF load view: {min(unknown)}")
            return self.to_hf(state)
