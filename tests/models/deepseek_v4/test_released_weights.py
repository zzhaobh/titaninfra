"""Original DeepSeek release layouts, independently pinned to safetensors headers."""

import hashlib
import json
import re

import pytest
import torch

pytest.importorskip("torchtitan.models.common.moe")

from titaninfra.models.deepseek_v4 import build_model_config, has_mtp_weights  # noqa: E402
from titaninfra.models.deepseek_v4.state_dict_adapter import DeepSeekV4StateDictAdapter  # noqa: E402

# Metadata only. For each pinned deepseek-ai/DeepSeek-V4-* release, all
# model.safetensors.index.json names matched the union of the shard headers.
# The hashes below cover sorted keys and the sorted JSON map of key -> shape.
_RELEASES = {
    # Flash@60d8d70770c6776ff598c94bb586a859a38244f1 (46 shards)
    "deepseek_v4_flash": (
        69187,
        "f010f0041b4630a335fcf2368134154c4e7c1e17a04e750baa62a1ffe0a4f87a",
        "f8f8ba7882f4155f09fba367f79d91a50c61f3a3b7b9e862129b5da4733d4bfc",
    ),
    # Pro@b5968e9190ef611bbf34a7229255be88a0e937c1 (64 shards)
    "deepseek_v4_pro": (
        145116,
        "635d466ab77beff9abe9d8ab0362c176fe0e4a83bfbd9fc74cf5277d77e91aec",
        "cf5235139b340b55e1cb4ecd8a836b9cd9893a350b08aad1f997be04482babdb",
    ),
}


def _storage_shapes(weights):
    """Repack dimensions only. No approximated quantization in the training adapter."""
    shapes = {}
    fp8 = re.compile(
        r"\.(?:attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b|indexer\.wq_b)|ffn\.shared_experts\.w[123]|[eh]_proj)\.weight$"
    )
    for key, value in weights.items():
        shape = tuple(value.shape)
        scale_key = key.removesuffix(".weight") + ".scale"
        if ".ffn.experts." in key:
            rows, cols = shape
            assert cols % 32 == 0
            shapes[scale_key] = (rows, cols // 32)
            shape = (rows, cols // 2)
        elif fp8.search(key):
            rows, cols = shape
            assert rows % 128 == cols % 128 == 0
            shapes[scale_key] = (rows // 128, cols // 128)
        shapes[key] = shape
    return shapes


@pytest.mark.parametrize("flavor", _RELEASES)
def test_every_published_key_and_packed_shape_from_meta(flavor):
    count, names_digest, shapes_digest = _RELEASES[flavor]
    config = build_model_config(flavor, n_mtp_layers=1)
    adapter = DeepSeekV4StateDictAdapter(config)
    with torch.device("meta"):
        model = config.build()
        native = model.state_dict()
        weights = adapter.to_hf(native)
        shapes = _storage_shapes(weights)
        assert len(shapes) == count
        assert hashlib.sha256(("\n".join(sorted(shapes)) + "\n").encode()).hexdigest() == names_digest
        encoded = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(encoded).hexdigest() == shapes_digest
        restored = adapter.from_hf(weights)
        assert {k: v.shape for k, v in native.items()} == {k: v.shape for k, v in restored.items()}
        for i in range(3):
            key = f"layers.{i}.ffn.gate.tid2eid"
            assert weights[key].dtype == torch.int64


def test_bad_layer_layouts_fail_at_the_source_and_before_copying():
    spec = build_model_config("debugmodel", seq_len=128, n_mtp_layers=1)
    adapter = DeepSeekV4StateDictAdapter(spec)
    with torch.device("meta"):
        model = spec.build()
        state = model.state_dict()
        weights = adapter.to_hf(state)
    assert has_mtp_weights(spec, weights.keys(), hf=True)
    assert has_mtp_weights(spec, state.keys(), hf=False)
    for key, shifted in (
        ("layers.1.ffn.gate.tid2eid", "layers.2.ffn.gate.tid2eid"),
        ("layers.2.ffn.experts.1.w2.weight", "layers.1.ffn.experts.1.w2.weight"),
    ):
        bad = weights.copy()
        bad[shifted] = bad.pop(key)
        with pytest.raises(ValueError, match="hash|expert"):
            has_mtp_weights(spec, bad, hf=True)
        with pytest.raises(ValueError, match="hash|expert"):
            adapter.from_hf(bad)
    with pytest.raises(ValueError, match="Legacy"):
        adapter.from_hf({"model.layers.0.mlp.gate_proj.weight": weights["embed.weight"]})
    with pytest.raises(ValueError, match="FP4/FP8"):
        adapter.from_hf({"layers.0.attn.wq_a.scale": torch.ones(1)})
    hash_key = "layers.0.ffn.gate.tid2eid"
    with pytest.raises(ValueError, match="int64"):
        adapter.from_hf({**weights, hash_key: weights[hash_key].float()})
    with pytest.raises(ValueError, match="int64"):
        adapter.from_hf({**weights, hash_key: weights[hash_key][:1]})


def test_native_load_fails_before_earlier_tensors_change():
    spec = build_model_config("debugmodel", seq_len=128)
    model = spec.build()
    assert not model.mtp
    model.init_states(buffer_device=torch.device("cpu"))
    state = model.state_dict()
    original = state["tok_embeddings.weight"].clone()
    state["tok_embeddings.weight"] = original + 1
    key = "layers.1.feed_forward.router.tid2eid"
    with pytest.raises(ValueError, match="shape"):
        model.load_state_dict({**state, key: state[key][:-1]})
    torch.testing.assert_close(model.tok_embeddings.weight, original, rtol=0, atol=0)
    for bad, reason in ((-1, "out of range"), (4, "out of range"), (0, "Repeated expert")):
        table = torch.full_like(state[key], bad)
        with pytest.raises(ValueError, match=reason):
            model.load_state_dict({**state, key: table})
        torch.testing.assert_close(model.tok_embeddings.weight, original, rtol=0, atol=0)
    del state[key]
    with pytest.raises(ValueError, match="tid2eid"):
        model.load_state_dict(state, strict=False)
    torch.testing.assert_close(model.tok_embeddings.weight, original, rtol=0, atol=0)
    state = model.state_dict()
    key = "layers.0.feed_forward.routed_experts.w13.weight"
    state["layers.0.feed_forward.w13.weight"] = state.pop(key)[0]
    with pytest.raises(ValueError, match="projection"):
        model.load_state_dict(state, strict=False)
