# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Convert the published Inkling 2 Mini VLM to floating-point HF training shards.

Run once with transformers==5.25.0. The model stays on meta; conversion uses
one shard plus the current projection's temporaries. The separate MTP drafter
is not a parameter of Inkling2LoopForConditionalGeneration.
"""

import argparse
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import safe_open
from safetensors.torch import save_file

_INDEX = "model.safetensors.index.json"
_LOOP = {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": False}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_index(source: Path) -> dict[str, str]:
    index = source / _INDEX
    if index.is_file():
        files = json.loads(index.read_bytes(), object_pairs_hook=_unique_keys)["weight_map"]
        for filename in set(files.values()):
            if (
                Path(filename).name != filename
                or not filename.endswith(".safetensors")
                or filename == "mtp.safetensors"
            ):
                raise ValueError(f"Invalid model shard name: {filename}")
        return files
    with safe_open(source / "model.safetensors", framework="pt") as f:
        return dict.fromkeys(f.keys(), "model.safetensors")


def validate_storage(source: Path, files: dict[str, str], expected: dict[str, tuple[str, tuple[int, ...]]]) -> None:
    if different := files.keys() ^ expected.keys():
        raise ValueError(f"Missing or unexpected indexed tensor: {min(different)}")
    missing = set(expected)
    for filename in sorted(set(files.values())):
        with safe_open(source / filename, framework="pt") as f:
            for key in f.keys():
                if files.get(key) != filename:
                    raise ValueError(f"Unexpected tensor or wrong shard: {key} in {filename}")
                entry = f.get_slice(key)
                actual = entry.get_dtype(), tuple(entry.get_shape())
                if actual != expected[key]:
                    raise ValueError(f"Wrong dtype or shape for {key}: expected {expected[key]}, got {actual}")
                missing.remove(key)
    if missing:
        raise ValueError(f"Missing tensor in storage: {min(missing)}")


def _storage_spec(key, group, target_shape):
    transform = group["weight_transform"]
    if ".mlp.experts." not in key:
        if transform != "cast":
            raise ValueError(f"Unsupported dense format for {key}: {transform}")
        dtype = {"float32": "F32", "bfloat16": "BF16"}[group["output_dtype"]]
        if key == "model.llm.unembed.weight":
            target_shape = (201024, 2304)
        elif key.startswith("model.llm.middle_cycle_cross_pass"):
            target_shape = (24, 2304)
        return {key: (dtype, target_shape)}

    experts, rows, columns = target_shape
    layer = int(key.split(".")[3])
    if (
        layer < 20
        and transform == "nvfp4_nearest"
        and group.get("weight_scale_format") == "amax_denominator"
        and group["weight_block_shape"] == [1, 16]
    ):
        return {
            key: ("U8", (experts, rows, columns // 2)),
            key + "_scale": ("F8_E4M3", (experts, rows, columns // 16)),
            key + "_amax": ("F32", (experts,)),
            key + "_outer_scale_denominator": ("F32", (1,)),
        }
    if layer >= 20 and transform == "mxfp8_nearest" and group["weight_block_shape"] == [32, 32]:
        return {
            key: ("F8_E4M3", (experts, rows, columns)),
            key + "_scale": ("U8", (experts, rows, columns // 32)),
        }
    raise ValueError(f"Unsupported expert format for {key}: {transform}")


def open_checkpoint(source: Path):
    config = json.loads((source / "config.json").read_bytes(), object_pairs_hook=_unique_keys)
    text = config["text_config"]
    if config["model_type"] != "inkling2_loop" or text.get("loop_config") != _LOOP:
        raise ValueError(f"Expected fixed Inkling 2 Mini loop_config: {_LOOP}")
    if (
        text["num_hidden_layers"],
        text["hidden_size"],
        text["n_routed_experts"],
        text["num_experts_per_tok"],
        text["vocab_size"],
        text["unpadded_vocab_size"],
        config["eos_token_id"],
    ) != (24, 2304, 128, 8, 201024, 200058, 200006):
        raise ValueError("Expected the released Inkling 2 Mini architecture and vocabulary")
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    config.pop("quantization_config", None)
    config.pop("mtp_config", None)
    cfg = Inkling2LoopConfig.from_dict(config)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration._from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="eager"
        )
    target = model.state_dict()
    transforms = get_model_conversion_mapping(model, add_legacy=False)
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, WeightConverter)]
    by_pattern = {pat: t for t in converters for pat in t.source_patterns}
    files = read_index(source)
    groups = json.loads((source / "hf_quant_config.json").read_bytes(), object_pairs_hook=_unique_keys)["model"][
        "parameter_groups"
    ]
    expected = {}
    for group in groups:
        for key in group["tensors"]:
            if key in expected:
                raise ValueError(f"Duplicate weight declaration: {key}")
            name, _ = rename_source_key(key, renamings, converters)
            if name not in target:
                raise ValueError(f"Unknown source tensor: {key} → {name}")
            expected.update(_storage_spec(key, group, tuple(target[name].shape)))
    validate_storage(source, files, expected)
    inputs = defaultdict(dict)
    for key in files:
        name, pattern = rename_source_key(key, renamings, converters)
        if pattern in inputs[name]:
            raise ValueError(f"Multiple source tensors for {name} ({pattern})")
        inputs[name][pattern] = key
    if different := inputs.keys() ^ target.keys():
        raise ValueError(f"Source does not match target model: {min(different)}")

    def load(name: str) -> torch.Tensor:
        parts = {}
        for pattern, key in inputs[name].items():
            with safe_open(source / files[key], framework="pt") as f:
                parts[pattern] = f.get_tensor(key)
            tensor = parts[pattern]
            if key.endswith("_outer_scale_denominator") and not (0 < tensor.item() < float("inf")):
                raise ValueError(f"Invalid denominator: {key}")
            if ".mlp.experts." in key and key.endswith(("_scale", "_amax")):
                if tensor.dtype == torch.uint8:
                    if (tensor == 255).any():
                        raise ValueError(f"Reserved MXFP8 scale encoding: {key}")
                else:
                    values = tensor.float()
                    if not torch.isfinite(values).all() or (values < 0).any():
                        raise ValueError(f"Expected finite nonnegative NVFP4 companion: {key}")
        if None not in parts:
            transform = by_pattern[next(iter(parts))]
            # Rounding the original FP32 expert amax before dequantization changes the BF16 weights.
            for op in transform.operations:
                parts = op.convert(
                    parts,
                    transform.source_patterns,
                    transform.target_patterns,
                    model=model,
                    config=cfg,
                    full_layer_name=name,
                )
        (value,) = parts.values()
        if value.shape != target[name].shape:
            raise ValueError(f"Wrong shape for {name}: {value.shape} != {target[name].shape}")
        value = value.to(target[name].dtype).contiguous()
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite converted tensor: {name}")
        return value

    return model, load


def convert_checkpoint(source: Path, output: Path, *, max_shard_size: str = "2GB") -> None:
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("The output must be a new or empty directory")
    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("The output must be outside the original snapshot")
    model, load = open_checkpoint(source)
    shards = split_torch_state_dict_into_shards(model.state_dict(), max_shard_size=max_shard_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < shards.metadata["total_size"]:
        raise OSError(f"Insufficient space for {shards.metadata['total_size']} bytes in {output.parent}")
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        dest = Path(staging) / "model"
        dest.mkdir()
        for filename, names in shards.filename_to_tensors.items():
            save_file({name: load(name) for name in names}, dest / filename, metadata={"format": "pt"})
            print(f"{filename}: {len(names)} tensors", flush=True)
        if shards.is_sharded:
            index = {"metadata": shards.metadata, "weight_map": shards.tensor_to_filename}
            (dest / _INDEX).write_text(json.dumps(index, indent=2) + "\n")
        model.config.architectures = [type(model).__name__]
        model.config.save_pretrained(dest)
        for filename in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "processor_config.json",
            "generation_config.json",
        ):
            shutil.copyfile(source / filename, dest / filename)
        if (source / "tiktoken/tokenizer.model").is_file():
            (dest / "tiktoken").mkdir()
            shutil.copyfile(source / "tiktoken/tokenizer.model", dest / "tiktoken/tokenizer.model")
        dtypes = {torch.float32: "F32", torch.bfloat16: "BF16"}
        validate_storage(
            dest, read_index(dest), {k: (dtypes[v.dtype], tuple(v.shape)) for k, v in model.state_dict().items()}
        )
        dest.rename(output)
    print(f"Converted {len(shards.tensor_to_filename)} tensors ({shards.metadata['total_size']} bytes) to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-shard-size", default="2GB")
    args = parser.parse_args()
    convert_checkpoint(args.source, args.output, max_shard_size=args.max_shard_size)
