"""Local Llama 3 variants preserve context limits and tied checkpoint weights."""

import pytest
import torch
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.decoder import Decoder

from titaninfra.models import llama3
from titaninfra.models.llama3.model import Llama3TransformerBlock
from titaninfra.models.llama3.state_dict_adapter import Llama3StateDictAdapter


@pytest.mark.parametrize(
    "name,dim,depth,heads,tied",
    [
        ("debugmodel", 256, 6, 16, False),
        ("debugmodel_mxfp8", 256, 6, 8, False),
        ("1B", 2048, 16, 32, True),
        ("3B", 3072, 28, 24, True),
        ("8B", 4096, 32, 32, False),
        ("70B", 8192, 80, 64, False),
        ("405B", 16384, 126, 128, False),
    ],
)
def test_local_llama_layout(name, dim, depth, heads, tied):
    assert set(llama3.MODEL_FLAVORS) == set(llama3.llama3_configs)
    config = llama3.model_registry(name)
    assert isinstance(config, Decoder.Config)
    assert llama3.Llama3Model.__module__ == "titaninfra.models.llama3.model"
    assert llama3.Llama3Model.state_dict_adapter_cls is Llama3StateDictAdapter
    assert type(config.layers[0]) is Llama3TransformerBlock.Config
    assert (config.dim, len(config.layers), config.layers[0].attention.n_heads) == (dim, depth, heads)
    assert config.enable_weight_tying is tied
    assert config.max_context_length == (2048 if name == "debugmodel" else 131072)
    if not tied:
        assert config.tok_embeddings.param_init["weight"].keywords["std"] == 0.02


def test_tied_embedding_and_hf_index():
    config = llama3.build_model_config("1B", parallelism=ParallelismConfig(), seq_len=128, attn_backend="flex")
    with torch.device("meta"):
        model = config.build()
    assert model.tok_embeddings.weight is model.lm_head.weight
    adapter = Llama3StateDictAdapter(config, None)
    adapter.fqn_to_index_mapping = {"lm_head.weight": 2, "model.embed_tokens.weight": 1}
    native = {"tok_embeddings.weight": model.tok_embeddings.weight, "lm_head.weight": model.lm_head.weight}
    hf = adapter.to_hf(native)
    assert set(hf) == set(adapter.fqn_to_index_mapping) == {"model.embed_tokens.weight"}
    restored = adapter.from_hf(hf)
    assert restored["tok_embeddings.weight"] is restored["lm_head.weight"]


def test_debug_context_and_grouped_query_permutation():
    config = llama3.build_model_config("debugmodel", parallelism=ParallelismConfig(), seq_len=4096)
    assert config.max_context_length == config.layers[0].attention.rope.max_context_length == 4096
    adapter = Llama3StateDictAdapter(config, None)
    weight = torch.arange(32 * 64).reshape(32, 64)
    assert torch.equal(adapter._reverse_permute(adapter._permute(weight, 4), 4), weight)
    with pytest.raises(ValueError, match="exceeds max context"):
        llama3.build_model_config("8B", parallelism=ParallelismConfig(), seq_len=131073)
