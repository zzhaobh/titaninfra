"""Narrow Qwen3 HF export checks without a vLLM process, network or training job."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import make_test_model_config
from titaninfra.rl.backends.qwen3_weights import (
    _check_parameters,
    _single_file_keys,
    qwen3_export_scope,
    validate_qwen3_checkpoint,
)


@pytest.fixture
def checkpoint_config():
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "eos_token_id": 151645,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "max_position_embeddings": 40960,
        "model_type": "qwen3",
        "num_attention_heads": 16,
        "num_hidden_layers": 28,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-6,
        "rope_scaling": None,
        "rope_theta": 1000000,
        "sliding_window": None,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "use_sliding_window": False,
        "vocab_size": 151936,
    }


@pytest.mark.parametrize(("eos", "context"), [(151645, 40960), (151643, 32768)], ids=["chat", "base"])
def test_decoder_math_preserves_renderer_metadata(tmp_path, checkpoint_config, eos, context):
    # Base shares decoder math but has a different EOS. The chat renderer
    # checks its own EOS, tokenizer and generation config separately.
    config = checkpoint_config | {"eos_token_id": eos, "max_position_embeddings": context}
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert validate_qwen3_checkpoint(tmp_path) == config


def test_consistent_hf_precision_and_attention_aliases(tmp_path, checkpoint_config):
    config = checkpoint_config | {
        "dtype": "bfloat16",
        "layer_types": ["full_attention"] * 28,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1e6},
        "rope_theta": 1e6,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert validate_qwen3_checkpoint(tmp_path) == config


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("architectures", ["Qwen3MoeForCausalLM"]),
        ("model_type", "qwen2"),
        ("num_hidden_layers", 28.0),
        ("num_attention_heads", 8),
        ("num_key_value_heads", 4),
        ("hidden_size", 2048),
        ("intermediate_size", 4096),
        ("head_dim", 64),
        ("vocab_size", 151937),
        ("max_position_embeddings", 8192),
        ("max_position_embeddings", 32768),
        ("eos_token_id", 151643),
        ("eos_token_id", 151645.0),
        ("tie_word_embeddings", 1),
        ("hidden_act", "gelu"),
        ("attention_bias", 0),
        ("attention_dropout", 0.1),
        ("use_sliding_window", True),
        ("sliding_window", 4096),
        ("layer_types", ["full_attention"] * 27 + ["sliding_attention"]),
        ("rope_theta", 10000),
        ("rms_norm_eps", 1e-3),
        ("rope_scaling", {"rope_type": "linear", "factor": 2}),
        ("rope_parameters", {"rope_type": "default", "rope_theta": 10000}),
        ("partial_rotary_factor", 0.5),
        ("torch_dtype", "float32"),
        ("dtype", "float16"),
        ("head_dtype", "float32"),
        ("quantization_config", {"quant_method": "fp8"}),
    ],
)
def test_reject_decoder_mismatch_before_loading_any_weights(tmp_path, checkpoint_config, key, value):
    (tmp_path / "config.json").write_text(json.dumps(checkpoint_config | {key: value}))
    model = make_test_model_config(name="qwen3/0.6B")
    with pytest.raises(ValueError, match="tied Qwen3-0.6B HF configuration"):
        validate_qwen3_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="HF configuration"):
        qwen3_export_scope(model, [object()], tmp_path)


def test_import_does_not_load_worker_libraries(tmp_path, checkpoint_config):
    (tmp_path / "config.json").write_text(json.dumps(checkpoint_config))
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
from pathlib import Path
from titaninfra.rl.backends.qwen3_weights import validate_qwen3_checkpoint
validate_qwen3_checkpoint(Path(sys.argv[1]))
assert not {'torch', 'torchtitan', 'safetensors', 'vllm'} & sys.modules.keys()
""",
            str(tmp_path),
        ],
        check=True,
    )


@pytest.mark.parametrize("change", [{"name": "qwen3/8B"}, {"param_dtype": "bf16"}, {"tp": 2}, {"dp_shard": 2}])
def test_only_unsharded_qwen3_06b(change, tmp_path):
    model = make_test_model_config(**({"name": "qwen3/0.6B"} | change))
    with pytest.raises(ValueError, match="Qwen3"):
        qwen3_export_scope(model, [object()], tmp_path)


def test_qwen3_requires_one_part_and_matching_hf_config(tmp_path):
    config = make_test_model_config(name="qwen3/0.6B")
    with pytest.raises(ValueError, match="one unsharded"):
        qwen3_export_scope(config, [], tmp_path)
    (tmp_path / "config.json").write_text('{"model_type": "qwen3", "tie_word_embeddings": false}')
    with pytest.raises(ValueError, match="HF configuration"):
        qwen3_export_scope(config, [object()], tmp_path)


@pytest.mark.parametrize(
    "damage", [None, "frozen", "untied", "view", "overlap", "bf16", "meta", "wrong_shape", "extra"]
)
def test_requires_the_same_loaded_parameter(damage):
    torch = pytest.importorskip("torch")
    model = torch.nn.Module()
    model.tok_embeddings = torch.nn.Embedding(3, 2)
    model.lm_head = torch.nn.Linear(2, 3, bias=False)
    weight = model.tok_embeddings.weight
    if damage != "untied":
        model.lm_head.weight = torch.nn.Parameter(weight.detach()) if damage == "view" else weight
    model.norm = torch.nn.LayerNorm(2, bias=damage == "extra")
    if damage == "frozen":
        model.norm.weight.requires_grad_(False)
    elif damage == "overlap":
        model.norm.weight = torch.nn.Parameter(weight[0].detach())
    elif damage == "bf16":
        model.bfloat16()
    elif damage == "meta":
        model.norm.to("meta")
    shape = (1,) if damage == "wrong_shape" else (2,)
    shapes = {"lm_head.weight": (3, 2), "tok_embeddings.weight": (3, 2), "norm.weight": shape}
    if damage is None:
        _check_parameters(model, shapes)
    else:
        with pytest.raises(ValueError):
            _check_parameters(model, shapes)


@pytest.fixture
def cpu_mesh():
    torch = pytest.importorskip("torch")
    dist = torch.distributed
    if not dist.is_available() or not dist.is_gloo_available() or dist.is_initialized():
        pytest.skip("requires an isolated CPU process group")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield dist.init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",))
    finally:
        dist.destroy_process_group()


def _wrap_fsdp(part, mesh):
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import Shard

    fully_shard([part.tok_embeddings, part.norm, part.lm_head], mesh=mesh)
    for layer in part.layers.values():
        fully_shard(layer, mesh=mesh, shard_placement_fn=lambda p: Shard(max(0, p.ndim - 2)))
    fully_shard(part, mesh=mesh)


@pytest.mark.parametrize("damage", [None, "untied", "plain", "stale", "local", "global", "placement"])
def test_degree_one_fsdp_masters(cpu_mesh, damage):
    import torch
    from torch.distributed.tensor import DTensor, Replicate, Shard

    part = torch.nn.Module()
    part.tok_embeddings = torch.nn.Embedding(3, 2)
    part.lm_head = torch.nn.Linear(2, 3, bias=False)
    part.lm_head.weight = part.tok_embeddings.weight
    part.norm = torch.nn.LayerNorm(2, bias=False)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.randn(2, 4, 2))
    part.layers = torch.nn.ModuleDict({"0": layer})
    shapes = {key: tuple(t.shape) for key, t in part.state_dict().items()}
    _wrap_fsdp(part, cpu_mesh)
    if damage is None:
        before = dict(part.named_parameters())
        _check_parameters(part, shapes)
        state = part.state_dict()
        assert state["tok_embeddings.weight"].to_local().data_ptr() == state["lm_head.weight"].to_local().data_ptr()
        assert all(p is before[key] for key, p in part.named_parameters())
        return

    if damage == "untied":
        part.lm_head.weight = torch.nn.Parameter(part.tok_embeddings.weight.detach())
        reason = "share one Parameter"
    elif damage == "plain":
        part.norm.weight = torch.nn.Parameter(torch.ones(2))
        reason = "degree-one"
    else:
        local = torch.ones(1 if damage == "local" else 2)
        replacement = DTensor.from_local(
            local,
            cpu_mesh,
            (Replicate() if damage == "placement" else Shard(0),),
            shape=torch.Size([1 if damage == "global" else 2]),
            stride=(1,),
            run_check=False,
        )
        part.norm.weight = torch.nn.Parameter(replacement)
        reason = {"placement": "degree-one", "stale": "owning FSDP"}.get(damage, "shape")
    with pytest.raises(ValueError, match=reason):
        _check_parameters(part, shapes)


def test_fsdp_rejects_swapped_same_shape_masters(cpu_mesh):
    import torch

    part = torch.nn.Module()
    part.tok_embeddings = torch.nn.Embedding(3, 2)
    part.lm_head = torch.nn.Linear(2, 3, bias=False)
    part.lm_head.weight = part.tok_embeddings.weight
    part.norm = torch.nn.LayerNorm(2, bias=False)
    part.layers = torch.nn.ModuleDict({str(i): torch.nn.Linear(2, 2, bias=False) for i in range(2)})
    shapes = {key: tuple(t.shape) for key, t in part.state_dict().items()}
    _wrap_fsdp(part, cpu_mesh)
    # Finish lazy initialization while the original module slots still match.
    with torch.no_grad():
        for layer in part.layers.values():
            layer(torch.ones(1, 2))
            layer.reshard()
    _check_parameters(part, shapes)
    first, second = part.layers.values()
    first.weight, second.weight = second.weight, first.weight
    with pytest.raises(ValueError, match="owning FSDP"):
        _check_parameters(part, shapes)


@pytest.mark.parametrize("duplicate", [False, True], ids=["tied-only", "duplicate-head"])
@pytest.mark.parametrize("damage", [None, "missing", "missing_embedding", "extra", "shape", "dtype", "index", "second"])
def test_exact_file_inventory_and_bitwise_tie(tmp_path, damage, duplicate):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    embedding = torch.zeros(3, 2, dtype=torch.bfloat16)
    data = {"model.embed_tokens.weight": embedding, "model.norm.weight": embedding[0].clone()}
    if duplicate:
        data["lm_head.weight"] = embedding.clone()
    if damage == "missing":
        del data["model.norm.weight"]
    elif damage == "missing_embedding":
        del data["model.embed_tokens.weight"]
    elif damage == "extra":
        data["unknown"] = embedding.clone()
    elif damage == "shape":
        data["model.norm.weight"] = embedding.clone()
    elif damage == "dtype":
        data["model.norm.weight"] = data["model.norm.weight"].float()
    elif damage == "index":
        (tmp_path / "model.safetensors.index.json").write_text("{}")
    elif damage == "second":
        (tmp_path / "other.safetensors").touch()
    save_file(data, tmp_path / "model.safetensors")
    shapes = {"model.embed_tokens.weight": (3, 2), "model.norm.weight": (2,)}
    if damage is None:
        assert _single_file_keys(tmp_path, shapes) == tuple(sorted(shapes))
    else:
        with pytest.raises(ValueError):
            _single_file_keys(tmp_path, shapes)


@pytest.mark.parametrize("damage", ["signed_zero", "shape", "dtype"])
def test_duplicate_head_must_match_embedding_bits(tmp_path, damage):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    embedding = torch.zeros(3, 2, dtype=torch.bfloat16)
    head = embedding.clone()
    if damage == "signed_zero":
        head[0, 0] = -0.0
        assert torch.equal(head, embedding)
    elif damage == "shape":
        head = head.reshape(2, 3)
    else:
        head = head.float()
    save_file({"model.embed_tokens.weight": embedding, "lm_head.weight": head}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="differ" if damage == "signed_zero" else "Expected BF16"):
        _single_file_keys(tmp_path, {"model.embed_tokens.weight": (3, 2)})


@pytest.mark.parametrize("fsdp", [False, True], ids=["plain", "fsdp"])
def test_real_tied_hf_roundtrip_and_publish_inventory(request, fsdp):
    directory = os.getenv("TITANINFRA_QWEN3_06B_HF")
    if not directory:
        pytest.skip("set TITANINFRA_QWEN3_06B_HF to the original single-file Qwen3-0.6B snapshot")
    import torch
    from safetensors import safe_open

    from titaninfra.models.qwen3 import model_registry
    from titaninfra.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter
    from titaninfra.rl.weights.hf_source import KimiHFWeightSource

    def fingerprint(tensor):
        return hashlib.sha256(memoryview(tensor.contiguous().view(torch.uint8).numpy())).digest()

    path = Path(directory)
    spec = model_registry("0.6B")
    adapter = Qwen3StateDictAdapter(spec, directory)
    # Finish model initialization before mapping the checkpoint to bound peak CPU memory.
    with torch.device("cpu"):
        part = spec.build()
    if fsdp:
        from torchtitan.distributed.fsdp import apply_fsdp_to_decoder

        apply_fsdp_to_decoder(
            part,
            request.getfixturevalue("cpu_mesh"),
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            pp_enabled=False,
        )
    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as file:
        original = {key: file.get_tensor(key) for key in list(file.keys())}
        fingerprints = {key: fingerprint(t) for key, t in original.items()}
        state = adapter.from_hf(original)
        del original
    del file
    if fsdp:
        from torch.distributed.tensor import DTensor

        masters = part.state_dict()
        assert masters.keys() == state.keys()
        for name, dest in masters.items():
            state[name] = DTensor.from_local(state[name], dest.device_mesh, dest.placements, run_check=False)
    part.load_state_dict(state, strict=True)
    del state
    config = make_test_model_config(name="qwen3/0.6B")
    scope, keys = qwen3_export_scope(config, [part], path)
    assert part.tok_embeddings.weight is part.lm_head.weight
    assert scope.trainable_prefixes == ("model.",) and not scope.frozen_prefixes
    assert len(keys) == 310 and set(keys) == set(fingerprints) - {"lm_head.weight"}
    assert "model.layers.0.mlp.gate_proj.weight" in keys and "model.layers.0.self_attn.q_proj.weight" in keys
    source = KimiHFWeightSource(
        state_dict=part.state_dict(),
        adapter=adapter,
        transfer_dtype=torch.bfloat16,
        scope=scope,
        expected_hf_keys=keys,
        collect_ulp_metrics=False,
    )
    assert not source.completeness().missing and not source.completeness().unexpected
    observed = {}
    for meta, (name, value) in zip(source.metadata, source.iter_full(), strict=True):
        assert name == meta.name and value.dtype == torch.bfloat16
        assert meta.owners == ((0,) if fsdp else None)
        observed[name] = fingerprint(value)
    if "lm_head.weight" in fingerprints:
        observed["lm_head.weight"] = observed["model.embed_tokens.weight"]
    assert observed == fingerprints
