"""Validate the single-file, tied Qwen3-0.6B export inventory before publication."""

from __future__ import annotations

import json
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from titaninfra.config import ModelConfig
    from titaninfra.rl.weights.hf_source import ExportScope


def _check_parameters(part: torch.nn.Module, shapes: dict[str, tuple[int, ...]]) -> None:
    import torch
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor, Shard

    fsdp = isinstance(part, FSDPModule)
    params = dict(part.named_parameters(remove_duplicate=False))
    if params.keys() != shapes.keys():
        raise ValueError("Unexpected Qwen3 parameter inventory")
    embedding = params["tok_embeddings.weight"]
    if params["lm_head.weight"] is not embedding or len({id(p) for p in params.values()}) != len(params) - 1:
        raise ValueError("Qwen3 requires exactly the embedding and lm_head to share one Parameter")
    # Validate the actual masters, never a new module populated with local aliases.
    spans = []
    for name, param in params.items():
        shape = shapes[name]
        if not param.requires_grad:
            raise ValueError(f"Unexpected frozen Qwen3 parameter {name}")
        if fsdp:
            # TorchTitan shards matrix rows, including dim 1 on stacked linears.
            if (
                type(param) is not DTensor
                or not isinstance(param, torch.nn.Parameter)
                or param.device_mesh.size() != 1
                or param.device_mesh.get_coordinate() is None
                or param.device_mesh.mesh.tolist() != [0]
                or param.device_mesh.device_type != param.device.type
                or param.placements != (Shard(max(0, len(shape) - 2)),)
            ):
                raise ValueError(f"Expected a rank-zero degree-one FSDP Qwen3 parameter at {name}")
            local = param.detach().to_local()
        else:
            if type(param) is not torch.nn.Parameter:
                raise ValueError(f"Expected a plain Qwen3 parameter at {name}")
            local = param
        if (
            param.device.type not in ("cpu", "cuda")
            or param.device != embedding.device
            or local.device != param.device
            or any(
                t.dtype != torch.float32
                or t.layout != torch.strided
                or not t.is_contiguous()
                or tuple(t.shape) != shape
                for t in (param, local)
            )
        ):
            raise ValueError(f"Expected unsharded FP32 Qwen3 parameter {name} with shape {shape}")
        if name != "lm_head.weight":
            start = local.data_ptr()
            spans.append((start, start + local.nbytes))
    spans.sort()
    if any(left[1] > right[0] for left, right in pairwise(spans)):
        raise ValueError("Unexpected overlapping Qwen3 parameter storage")
    if fsdp:
        from titaninfra.planning.layouts import _fsdp_records

        # FSDP restores each module slot on reshard. A set of parameter IDs
        # alone cannot distinguish two same-shaped layers swapping masters.
        slots = {
            (id(module), name, id(param))
            for module in part.modules()
            for name, param in module.named_parameters(recurse=False, remove_duplicate=False)
        }
        for record in _fsdp_records((part,)).values():
            info = record._module_info
            shared = zip(info.shared_modules, info.shared_param_names, strict=True)
            for module, name in ((info.module, info.param_name), *shared):
                slot = (id(module), name, id(record.sharded_param))
                if slot not in slots:
                    raise ValueError(f"Qwen3 {name} does not match its owning FSDP group")
                slots.remove(slot)
        if slots:
            raise ValueError("Qwen3 parameters do not match the owning FSDP groups")


def _single_file_keys(folder: Path, shapes: dict[str, tuple[int, ...]]) -> tuple[str, ...]:
    import torch
    from safetensors import safe_open

    path = folder / "model.safetensors"
    if list(folder.glob("*.safetensors")) != [path] or any(folder.glob("*.safetensors.index.json")):
        raise ValueError("Qwen3 requires exactly one unindexed model.safetensors")
    embedding = "model.embed_tokens.weight"
    head = "lm_head.weight"
    with safe_open(str(path), framework="pt", device="cpu") as file:
        # The HF adapter reconstructs the tied head from the mandatory embedding.
        actual = set(file.keys())
        expected = shapes | {head: shapes[embedding]} if head in actual else shapes
        if actual != expected.keys():
            raise ValueError("Unexpected Qwen3 safetensors inventory")
        for name, shape in expected.items():
            view = file.get_slice(name)
            if view.get_dtype() != "BF16" or tuple(view.get_shape()) != shape:
                raise ValueError(f"Expected BF16 Qwen3 tensor {name} with shape {shape}")
        # Only the physical duplicate needs a payload check. Compare bits, including signed zero.
        if head in actual:
            left, right = file.get_slice(embedding), file.get_slice(head)
            for start in range(0, shapes[embedding][0], 4096):
                rows = slice(start, start + 4096)
                if not torch.equal(left[rows].view(torch.int16), right[rows].view(torch.int16)):
                    raise ValueError("Qwen3 embedding and lm_head differ in the HF checkpoint")
    return tuple(sorted(shapes))


def validate_qwen3_checkpoint(folder: Path) -> dict[str, Any]:
    """Match the trainer's fixed 0.6B decoder math. The renderer owns chat and stop policy."""
    config = json.loads((folder / "config.json").read_bytes())
    fields = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "vocab_size": 151936,
        "hidden_size": 1024,
        "num_hidden_layers": 28,
        "intermediate_size": 3072,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_act": "silu",
        "attention_bias": False,
    }
    error = "Expected tied Qwen3-0.6B HF configuration"
    if not isinstance(config, dict):
        raise ValueError(error)
    # The original chat and Base snapshots share decoder math but differ in
    # their maximum context and EOS. Do not accept a hybrid configuration.
    eos = config.get("eos_token_id")
    if type(eos) is not int or eos not in (151645, 151643):
        raise ValueError(f"{error}: eos_token_id")
    fields["max_position_embeddings"] = 40960 if eos == 151645 else 32768
    for key, expected in fields.items():
        if type(config.get(key)) is not type(expected) or config[key] != expected:
            raise ValueError(f"{error}: {key}")
    # HF also recognizes newer spellings and per-layer attention settings.
    # Reject conflicting overrides even when all the legacy fields match.
    for key, expected in (("rope_theta", 1_000_000), ("rms_norm_eps", 1e-6), ("attention_dropout", 0)):
        if type(config.get(key)) not in (int, float) or config[key] != expected:
            raise ValueError(f"{error}: {key}")
    if (
        config.get("dtype", "bfloat16") != "bfloat16"
        or config.get("head_dtype") not in (None, "bfloat16")
        or config.get("quantization_config") is not None
        or config.get("use_sliding_window", False) is not False
        or config.get("sliding_window") is not None
        or config.get("layer_types", ["full_attention"] * 28) != ["full_attention"] * 28
        or config.get("rope_scaling") is not None
        or config.get("rope_parameters") not in (None, {"rope_type": "default", "rope_theta": 1_000_000})
        or config.get("partial_rotary_factor", 1.0) != 1.0
    ):
        raise ValueError(f"{error}: incompatible precision, attention or RoPE settings")
    return config


def qwen3_export_scope(
    model: ModelConfig, model_parts: Sequence[torch.nn.Module], hf_path: str | Path
) -> tuple[ExportScope, tuple[str, ...]]:
    """Resolve canonical HF names once for a loaded model. The tied head has no separate update."""
    from titaninfra.config import ModelConfig

    if (
        not isinstance(model, ModelConfig)
        or model.name != "qwen3/0.6B"
        or model.dtype != "bf16"
        or model.param_dtype != "fp32"
        or model.lora_rank is not None
        or model.dp_shard not in (-1, 1)
        or not model.dp_replicate == model.tp == model.pp == model.ep == model.cp == 1
        or len(model_parts) != 1
    ):
        raise ValueError("Expected one unsharded Qwen3-0.6B model with FP32 parameters and BF16 compute")
    folder = Path(hf_path)
    validate_qwen3_checkpoint(folder)

    import torch
    from torch.distributed.fsdp import FSDPModule

    from titaninfra.models.qwen3 import model_registry
    from titaninfra.models.qwen3.model import Qwen3Model
    from titaninfra.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter
    from titaninfra.rl.weights.hf_source import ExportScope

    part = model_parts[0]
    if type(part).__bases__ == (FSDPModule, Qwen3Model):
        units = (part.tok_embeddings, part.norm, part.lm_head, *part.layers.values())
        if not all(isinstance(unit, FSDPModule) for unit in units):
            raise ValueError("Incomplete Qwen3 FSDP wrapping")
    elif type(part) is not Qwen3Model:
        raise ValueError("Expected Qwen3 or its degree-one FSDP wrapper")
    if part.config.enable_weight_tying is not True:
        raise ValueError("Expected a complete tied Qwen3 model")
    # Derive both inventories from a storage-free reference, independently of the loaded part.
    spec = model_registry("0.6B")
    with torch.device("meta"):
        reference = spec.build().state_dict()
    _check_parameters(part, {k: tuple(t.shape) for k, t in reference.items()})
    logical = Qwen3StateDictAdapter(spec, None).to_hf(reference)
    if len(logical) != 310 or not all(k.startswith("model.") for k in logical):
        raise ValueError("Unexpected Qwen3 adapter inventory")
    keys = _single_file_keys(folder, {k: tuple(t.shape) for k, t in logical.items()})
    return ExportScope(trainable_prefixes=("model.",), frozen_prefixes=(), revision=str(hf_path)), keys
