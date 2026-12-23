"""Independent storage and provenance checks for the Inkling2 DSpark drafter."""

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from titaninfra.rl.inkling2_draft import inspect_inkling2_draft

_RELEASE_SHA256 = "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"
_Q_PROJ = "layers.1.self_attn.q_proj.weight"


def _checkpoint_shapes(hidden, intermediate, head_dim, q, kv, vocab, rank):
    layer_shapes = {
        "dflare_norm.weight": (hidden,),
        "input_layernorm.weight": (hidden,),
        "post_attention_layernorm.weight": (hidden,),
        "mlp.down_proj.weight": (hidden, intermediate),
        "mlp.gate_proj.weight": (intermediate, hidden),
        "mlp.up_proj.weight": (intermediate, hidden),
        "self_attn.k_norm.weight": (head_dim,),
        "self_attn.k_norm_ctx.weight": (head_dim,),
        "self_attn.k_proj.weight": (kv, hidden),
        "self_attn.k_proj_ctx.weight": (kv, hidden),
        "self_attn.o_proj.weight": (hidden, q),
        "self_attn.q_norm.weight": (head_dim,),
        "self_attn.q_proj.weight": (q, hidden),
        "self_attn.v_proj.weight": (kv, hidden),
        "self_attn.v_proj_ctx.weight": (kv, hidden),
    }
    return {
        **{f"layers.{i}.{key}": shape for i in range(3) for key, shape in layer_shapes.items()},
        "fuse_weight": (4, 4),
        "markov_head.dflare_norm.weight": (hidden,),
        "markov_head.hidden_out.bias": (hidden,),
        "markov_head.hidden_out.weight": (hidden, rank),
        "markov_head.markov_w1.weight": (vocab, rank),
        "markov_head.rnn_proj.bias": (3 * rank,),
        "markov_head.rnn_proj.weight": (3 * rank, 2 * rank + 2 * hidden),
        "mask_embed": (hidden,),
        "norm.weight": (hidden,),
    }


@pytest.fixture
def draft_checkpoint(tmp_path):
    config = {
        "dtype": "bfloat16",
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": 4,
            "num_hidden_layers": 24,
            "vocab_size": 16,
            "unpadded_vocab_size": 15,
            "final_logit_softcapping": 30.0,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": False,
            },
        },
        "mtp_config": {
            "hidden_size": 4,
            "num_hidden_layers": 3,
            "num_attention_heads": 3,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "intermediate_size": 8,
            "max_position_embeddings": 1048576,
            "torch_dtype": "bfloat16",
            "q_bias": False,
            "o_bias": False,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "local_layer_ids": [0, 2],
            "sliding_window_size": 1024,
            "block_size": 8,
            "markov_rank": 2,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": [5, 23, 41, 48],
        },
    }
    shapes = _checkpoint_shapes(4, 8, 2, 6, 2, 16, 2)
    tensors = {name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in shapes.items()}
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(tensors, tmp_path / "mtp.safetensors", metadata={"format": "pt"})
    return config, tensors


def test_inspects_only_the_standalone_draft(tmp_path, draft_checkpoint):
    config, tensors = draft_checkpoint
    config_path = tmp_path / "config.json"
    weights = tmp_path / "mtp.safetensors"
    # A stale target index is deliberately unusable by the main converter.
    main_index = tmp_path / "model.safetensors.index.json"
    main_index.write_text("unreadable target index")
    config_bytes, weight_bytes = config_path.read_bytes(), weights.read_bytes()
    digest = hashlib.sha256(weight_bytes).hexdigest()

    assets = inspect_inkling2_draft(tmp_path, expected_sha256=digest)

    assert assets.weight_path == weights
    assert assets.weight_bytes == len(weight_bytes)
    assert assets.weight_sha256 == digest
    assert assets.mtp_config == config["mtp_config"]
    assert assets.tensors == {name: ("BF16", tuple(tensor.shape)) for name, tensor in tensors.items()}
    assert config_path.read_bytes() == config_bytes
    assert weights.read_bytes() == weight_bytes
    assert main_index.read_text() == "unreadable target index"
    assert {path.name for path in tmp_path.iterdir()} == {config_path.name, weights.name, main_index.name}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hidden_size", 8),
        ("block_size", True),
        ("target_layer_ids", [5, 23, 41, 49]),
        ("local_layer_ids", [0, 3]),
        ("markov_head_type", "linear"),
        ("q_bias", True),
    ],
)
def test_rejects_unsupported_draft_config(tmp_path, draft_checkpoint, key, value):
    config, _ = draft_checkpoint
    config["mtp_config"][key] = value
    (tmp_path / "config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match=key):
        inspect_inkling2_draft(tmp_path)


def test_rejects_converted_config_without_mtp(tmp_path, draft_checkpoint):
    config, _ = draft_checkpoint
    del config["mtp_config"]
    (tmp_path / "config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="mtp_config"):
        inspect_inkling2_draft(tmp_path)


@pytest.mark.parametrize(
    ("key", "replacement"),
    [
        (_Q_PROJ, None),
        (_Q_PROJ, torch.zeros((4, 6), dtype=torch.bfloat16)),
        (_Q_PROJ, torch.zeros((6, 4), dtype=torch.float32)),
        ("lm_head.weight", torch.zeros((16, 4), dtype=torch.bfloat16)),
    ],
    ids=["missing-projection", "wrong-shape", "wrong-dtype", "unexpected-shared-head"],
)
def test_rejects_wrong_checkpoint_inventory(tmp_path, draft_checkpoint, key, replacement):
    _, tensors = draft_checkpoint
    if replacement is None:
        del tensors[key]
    else:
        tensors[key] = replacement
    save_file(tensors, tmp_path / "mtp.safetensors", metadata={"format": "pt"})

    with pytest.raises(ValueError, match=key):
        inspect_inkling2_draft(tmp_path)


def test_rejects_same_shape_different_payload_when_sha_is_pinned(tmp_path, draft_checkpoint):
    weights = tmp_path / "mtp.safetensors"
    original = weights.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    weights.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))

    with pytest.raises(ValueError, match="SHA.?256"):
        inspect_inkling2_draft(tmp_path, expected_sha256=digest)


def test_pinned_inkling2_mini_draft():
    raw = os.environ.get("INKLING2_RAW")
    if not raw:
        pytest.skip("Set INKLING2_RAW to validate the local Inkling-2-Mini release")

    assets = inspect_inkling2_draft(Path(raw), expected_sha256=_RELEASE_SHA256)

    assert assets.weight_bytes == 635801416
    assert assets.weight_sha256 == _RELEASE_SHA256
    assert assets.mtp_config["num_hidden_layers"] == 3
    assert assets.mtp_config["block_size"] == 8
    assert assets.mtp_config["target_layer_ids"] == [5, 23, 41, 48]
    assert assets.tensors == {
        name: ("BF16", shape) for name, shape in _checkpoint_shapes(2304, 9216, 128, 3072, 1024, 201024, 256).items()
    }
