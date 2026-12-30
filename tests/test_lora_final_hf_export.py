"""Keep the terminal Grain checkpoint distinct from a merged adapter snapshot."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from tests.conftest import make_test_model_config
from tests.grain_train_support import recipe
from tests.test_live_hf_export import _write_source
from tests.test_lora_checkpoint import base_state, projection
from titaninfra.checkpointing.hf import export_live_hf
from titaninfra.config import ClusterConfig, LoRAConfig, preflight
from titaninfra.lora_export import save_merged_hf
from titaninfra.models.qwen3 import model_registry
from titaninfra.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter

_REQUEST = LoRAConfig(rank=2, alpha=4, target_modules=["layers.0.attention.wo"])


def test_grain_preflight_keeps_the_resumable_adapter_checkpoint():
    model = make_test_model_config(name="qwen3/debugmodel", attn_mask_type="block_causal")
    adapted = model.model_copy(update={"lora": _REQUEST})
    train = recipe(steps=2, initial_load_path="/base", initial_load_in_hf=True, initial_load_model_only=True)
    export = train.model_copy(update={"last_save_model_only": True, "last_save_in_hf": True})
    cluster = ClusterConfig(gpus_per_node=1)
    preflight(model=model, train=export, cluster=cluster).require_valid()
    preflight(model=adapted, train=train, cluster=cluster).require_valid()
    candidate = preflight(model=adapted, train=export, cluster=cluster).candidates[0]
    assert not candidate.valid
    assert any(
        check.status == "fail" and {"model.lora", "train.last_save_in_hf"} <= set(check.fields)
        for check in candidate.checks
    )


@pytest.fixture
def tied_projection():
    # Keep only the paths under test. The real Qwen adapter uses one HF
    # embedding for both native names and only maps known projection keys.
    model = nn.Module()
    model.tok_embeddings = nn.Embedding(16, 8).requires_grad_(False)
    model.lm_head = nn.Linear(8, 16, bias=False)
    model.lm_head.weight = model.tok_embeddings.weight
    layer = nn.Module()
    model.layers = nn.ModuleList([layer])
    layer.attention = nn.Module()
    layer.attention.wo = projection()
    with torch.no_grad():
        layer.attention.wo.weight.fill_(0.5)
        layer.attention.wo.lora_a.weight.fill_(0.125)
        layer.attention.wo.lora_b.weight.fill_(0.25)
    adapter = Qwen3StateDictAdapter(model_registry("debugmodel", seq_len=16), None)
    return model, adapter


def test_live_hf_rejects_unmerged_factors_before_conversion(tmp_path, tied_projection):
    model, adapter = tied_projection
    engine = SimpleNamespace(model_parts=[model], state_dict_adapter=adapter)
    source, target = tmp_path / "source", tmp_path / "export"
    _write_source(source, adapter.to_hf(base_state(model)))
    with pytest.raises(ValueError, match="LoRA.*save_merged_hf"):
        export_live_hf(engine, hf_path=target, source=source, dtype="bfloat16")
    assert not target.exists()


def test_separate_merge_preserves_delta_and_restores_both_tied_names(tmp_path, tied_projection):
    model, adapter = tied_projection
    target = tmp_path / "merged"
    save_merged_hf(
        target, model, _REQUEST, base=base_state(model), state_dict_adapter=adapter, hf_config={"tie_word_embeddings": True}
    )
    weights = load_file(target / "model.safetensors")
    assert set(weights) == {"model.embed_tokens.weight", "model.layers.0.self_attn.o_proj.weight"}
    restored = adapter.from_hf(weights)
    assert restored["tok_embeddings.weight"] is restored["lm_head.weight"]
    torch.testing.assert_close(restored["lm_head.weight"], model.lm_head.weight)
    # 0.5 + (alpha / rank) * rank * 0.125 * 0.25
    torch.testing.assert_close(restored["layers.0.attention.wo.weight"], torch.full((8, 8), 0.625))
    torch.testing.assert_close(model.layers[0].attention.wo.weight, torch.full((8, 8), 0.5))


def test_merge_cannot_silently_drop_a_different_output_weight(tmp_path, tied_projection):
    model, adapter = tied_projection
    model.lm_head.weight = nn.Parameter(model.tok_embeddings.weight + 1, requires_grad=False)
    target = tmp_path / "incompatible"
    with pytest.raises(ValueError, match=r"HF reload lm_head\.weight"):
        save_merged_hf(
            target, model, _REQUEST, base=base_state(model), state_dict_adapter=adapter,
            hf_config={"tie_word_embeddings": True},
        )
    assert not target.exists()
