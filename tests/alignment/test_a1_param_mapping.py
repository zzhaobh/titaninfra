"""A1: Kimi-VL-Thinking parameter mapping parity between HF checkpoint and Titan model.

Uses the real upstream KimiK25Model config/meta state_dict and
KimiK25StateDictAdapter to verify:
  - adapter.to_hf covers exactly the non-RoPE safetensors keys of the HF checkpoint
  - every mapped tensor shape matches the real HF safetensors header shape
  - from_hf(to_hf(...)) roundtrip recovers Titan parameter keys and shapes on meta
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

KIMI_CKPT = Path(
    os.environ.get("KIMI_THINKING_HF")
    or os.environ.get("HF_CKPT_PATH")
    or "/root/torch216/models/Kimi-VL-A3B-Thinking"
)


def _build_meta_titan():
    from titaninfra.engine.pretrain import _load_model_spec

    model_config = _load_model_spec("kimi_k2_7", "Kimi-VL-A3B", attn_backend="flex")
    with torch.device("meta"):
        model = model_config.build()
    return model_config, model


@pytest.fixture(scope="module")
def titan_setup():
    return _build_meta_titan()


@pytest.fixture(scope="module")
def adapter(titan_setup):
    from torchtitan.models.kimi_k2_7.state_dict_adapter import KimiK25StateDictAdapter

    model_config, _ = titan_setup
    return KimiK25StateDictAdapter(model_config, str(KIMI_CKPT))


@pytest.fixture(scope="module")
def hf_weight_map():
    index_path = KIMI_CKPT / "model.safetensors.index.json"
    if not index_path.is_file():
        pytest.skip(f"Kimi-VL-Thinking checkpoint index not found at {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    return index["weight_map"]


class TestA1KimiVLThinkingParamMapping:
    """Lock Kimi-VL-Thinking HF <-> Titan state dict mapping coverage and shapes."""

    def test_meta_model_and_to_hf_key_bijection(self, titan_setup, adapter, hf_weight_map):
        _, model = titan_setup
        meta_sd = model.state_dict()
        hf_sd = adapter.to_hf(meta_sd, to_quantized_layout=False)

        expected_hf_keys = {
            key for key in hf_weight_map if not key.endswith("rotary_emb.inv_freq")
        }
        assert len(meta_sd) == 793
        assert set(hf_sd.keys()) == expected_hf_keys, (
            f"missing in to_hf: {len(expected_hf_keys - set(hf_sd))}, "
            f"extra in to_hf: {len(set(hf_sd) - expected_hf_keys)}"
        )
        assert len(hf_sd) == 5652

    def test_representative_shapes_match_safetensors_headers(self, adapter, hf_weight_map):
        from safetensors import safe_open

        _, model = _build_meta_titan()
        hf_sd = adapter.to_hf(model.state_dict(), to_quantized_layout=False)

        sample_hf_keys = [
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.1.self_attn.kv_a_proj_with_mqa.weight",
            "language_model.model.layers.1.self_attn.kv_b_proj.weight",
            "language_model.model.layers.1.self_attn.o_proj.weight",
            "language_model.model.layers.1.mlp.gate.weight",
            "language_model.model.layers.1.mlp.gate.e_score_correction_bias",
            "language_model.model.layers.1.mlp.experts.0.gate_proj.weight",
            "language_model.model.layers.1.mlp.experts.0.down_proj.weight",
            "language_model.model.layers.1.mlp.shared_experts.gate_proj.weight",
            "language_model.model.norm.weight",
            "language_model.lm_head.weight",
            "vision_tower.patch_embed.proj.weight",
            "vision_tower.patch_embed.pos_emb.weight",
            "multi_modal_projector.linear_1.weight",
            "multi_modal_projector.linear_2.weight",
        ]
        for hf_key in sample_hf_keys:
            assert hf_key in hf_weight_map, f"missing in checkpoint: {hf_key}"
            assert hf_key in hf_sd, f"adapter.to_hf did not produce {hf_key}"
            shard = hf_weight_map[hf_key]
            with safe_open(str(KIMI_CKPT / shard), framework="pt") as f:
                shape = tuple(f.get_slice(hf_key).get_shape())
            assert tuple(hf_sd[hf_key].shape) == shape, (
                f"shape mismatch for {hf_key}: titan adapter {tuple(hf_sd[hf_key].shape)} vs HF {shape}"
            )

    def test_from_hf_targets_match_titan_state_dict_keys(self, titan_setup, adapter):
        _, model = titan_setup
        meta_sd = model.state_dict()
        hf_sd = adapter.to_hf(meta_sd, to_quantized_layout=False)
        # from_hf on meta-valued placeholders is pure tensor shape/view plumbing.
        back = adapter.from_hf(hf_sd)
        assert set(back.keys()) == set(meta_sd.keys())
        for key, value in back.items():
            assert tuple(value.shape) == tuple(meta_sd[key].shape), (
                f"roundtrip shape mismatch at {key}: {tuple(value.shape)} vs {tuple(meta_sd[key].shape)}"
            )

    def test_mla_and_moe_key_names_locked(self, adapter, hf_weight_map):
        text_non_inv = {
            k for k in hf_weight_map if k.startswith("language_model.model.layers.1.") and "inv_freq" not in k
        }
        for expected in (
            "language_model.model.layers.1.self_attn.kv_a_proj_with_mqa.weight",
            "language_model.model.layers.1.self_attn.kv_a_layernorm.weight",
            "language_model.model.layers.1.self_attn.kv_b_proj.weight",
            "language_model.model.layers.1.self_attn.q_proj.weight",
            "language_model.model.layers.1.mlp.gate.e_score_correction_bias",
            "language_model.model.layers.1.mlp.experts.63.up_proj.weight",
        ):
            assert expected in text_non_inv
        assert "language_model.model.layers.0.mlp.gate.weight" not in hf_weight_map
