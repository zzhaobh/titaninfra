import json
import os
from pathlib import Path

import pytest
import torch


def test_rejects_variable_loop_snapshot(tmp_path):
    from scripts.tools.convert_inkling2_loop import convert_checkpoint

    source, output = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    config = {
        "model_type": "inkling2_loop",
        "text_config": {
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": True}
        },
    }
    (source / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="loop_config"):
        convert_checkpoint(source, output)
    assert not output.exists()


def test_rejects_existing_or_nested_output(tmp_path):
    from scripts.tools.convert_inkling2_loop import convert_checkpoint

    source = tmp_path / "source"
    source.mkdir()
    for dest in (tmp_path, source / "derived"):
        with pytest.raises(ValueError, match="output"):
            convert_checkpoint(source, dest)
    assert list(source.iterdir()) == []


def test_rejects_duplicate_index_keys(tmp_path):
    from scripts.tools.convert_inkling2_loop import read_index

    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"x":"a.safetensors","x":"b.safetensors"}}')
    with pytest.raises(ValueError, match="Duplicate.*x"):
        read_index(tmp_path)


@pytest.mark.parametrize("sharded", [True, False])
def test_shards_and_invalid_quantization_companions(tmp_path, sharded):
    from safetensors.torch import save_file

    from scripts.tools.convert_inkling2_loop import read_index, validate_storage

    key = "model.llm.layers.0.mlp.experts.w13_weight"
    tensors = {
        key: torch.full((2, 64, 16), 0xD1, dtype=torch.uint8),
        key + "_scale": torch.ones(2, 64, 2).to(torch.float8_e4m3fn),
        key + "_amax": torch.tensor([1.005, 2.125]),
        key + "_outer_scale_denominator": torch.tensor([2688.0]),
    }
    spec = {
        key: ("U8", (2, 64, 16)),
        key + "_scale": ("F8_E4M3", (2, 64, 2)),
        key + "_amax": ("F32", (2,)),
        key + "_outer_scale_denominator": ("F32", (1,)),
    }
    if sharded:
        files = {k: f"model-{i % 2 + 1:05}-of-00002.safetensors" for i, k in enumerate(reversed(tensors))}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))
    else:
        files = dict.fromkeys(tensors, "model.safetensors")
    for filename in set(files.values()):
        save_file({k: t for k, t in tensors.items() if files[k] == filename}, tmp_path / filename)
    assert read_index(tmp_path) == files
    validate_storage(tmp_path, files, spec)
    filename = files[key + "_amax"]
    shard = {k: t for k, t in tensors.items() if files[k] == filename}
    shard[key + "_amax"] = torch.tensor([1.0])
    save_file(shard, tmp_path / filename)
    with pytest.raises(ValueError, match="_amax"):
        validate_storage(tmp_path, files, spec)
    del shard[key + "_amax"]
    save_file(shard, tmp_path / filename)
    with pytest.raises(ValueError, match="_amax"):
        validate_storage(tmp_path, files, spec)


@pytest.mark.skipif(not os.environ.get("INKLING2_SOURCE"), reason="Requires the released Inkling 2 Mini snapshot")
def test_released_model_layout():
    from safetensors import safe_open

    from scripts.tools.convert_inkling2_loop import open_checkpoint

    source = Path(os.environ["INKLING2_SOURCE"])
    model, load = open_checkpoint(source)
    target = model.state_dict()
    assert len(target) == 1115
    assert sum(k.startswith("model.vision_tower.") for k in target) == 422
    files = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]

    def raw(key):
        with safe_open(source / files[key], framework="pt") as f:
            return f.get_tensor(key)

    q_mlp = raw("model.llm.middle_cycle_cross_pass_queries").view(12, 2, 2304)
    kv = raw("model.llm.middle_cycle_cross_pass_kv_queries").view(12, 2, 2304)
    queries = load("model.language_model.message_input.query")
    torch.testing.assert_close(queries, torch.cat([q_mlp[:, :1], kv, q_mlp[:, 1:]], dim=1), rtol=0, atol=0)
    torch.testing.assert_close(
        load("model.language_model.layers.5.attention_input.query"),
        raw("model.llm.attn_res.attn_queries.4"),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        load("model.vision_tower.merger.linear_1.weight"), raw("model.visual.proj_in.weight"), rtol=0, atol=0
    )
    assert load("lm_head.weight").shape == (200058, 2304)
    assert not hasattr(model.config, "quantization_config")
    assert not hasattr(model.config, "mtp_config")


@pytest.fixture
def expert_snapshot(tmp_path, monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("transformers", minversion="5.25.0")
    import transformers.conversion_mapping as mapping_module
    from safetensors.torch import save_file
    from transformers import Inkling2LoopForConditionalGeneration
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping

    from scripts.tools.convert_inkling2_loop import _LOOP

    text = dict(
        loop_config=_LOOP,
        num_hidden_layers=24,
        hidden_size=2304,
        n_routed_experts=128,
        num_experts_per_tok=8,
        vocab_size=201024,
        unpadded_vocab_size=200058,
    )
    config = dict(model_type="inkling2_loop", text_config=text, eos_token_id=200006)
    groups = [
        dict(
            weight_transform="nvfp4_nearest",
            weight_scale_format="amax_denominator",
            weight_block_shape=[1, 16],
            tensors=[],
        ),
        dict(weight_transform="mxfp8_nearest", weight_block_shape=[32, 32], tensors=[]),
    ]
    tensors, expected = {}, {}
    for layer in range(24):
        for projection, name in (("w13", "gate_up_proj"), ("w2", "down_proj")):
            key = f"model.llm.layers.{layer}.mlp.experts.{projection}_weight"
            groups[int(layer >= 20)]["tensors"].append(key)
            rows = 64 if projection == "w13" else 32
            row = torch.arange(rows).view(1, rows, 1)
            if layer < 20:
                tensors[key] = torch.full((2, rows, 16), 0xD1, dtype=torch.uint8)
                scale = ((row + layer) % 5).expand(2, rows, 2).clone().to(torch.float8_e4m3fn)
                scale[:, :, 1] = torch.ones(2, rows).to(scale.dtype)
                tensors[key + "_scale"] = scale
                tensors[key + "_amax"] = torch.tensor([1.005, 0.0])
                tensors[key + "_outer_scale_denominator"] = torch.tensor([2688.0])
                values = torch.tensor([0.5, -3.0] * 16) * scale.float().repeat_interleave(16, -1)
                values *= (tensors[key + "_amax"] / 2688.0)[:, None, None]
            else:
                tensors[key] = torch.full((2, rows, 32), layer - 19.0).to(torch.float8_e4m3fn)
                scale = (row % 4 + 125).expand(2, rows, 1).clone().byte()
                scale[0, 0] = 0
                tensors[key + "_scale"] = scale
                values = tensors[key].float() * (2.0 ** (scale.float() - 127))
            if projection == "w13":
                values = torch.cat((values[:, ::2], values[:, 1::2]), dim=1)
            expected[f"model.language_model.layers.{layer}.mlp.experts.{name}"] = values.bfloat16()

    def build(cfg, **kwargs):
        return SimpleNamespace(config=cfg, state_dict=lambda: expected, get_parameter=expected.__getitem__)

    def mapping(*args, **kwargs):
        return get_checkpoint_conversion_mapping("inkling2_loop") + get_checkpoint_conversion_mapping(
            "inkling2_loop_text"
        )

    monkeypatch.setattr(Inkling2LoopForConditionalGeneration, "_from_config", build)
    monkeypatch.setattr(mapping_module, "get_model_conversion_mapping", mapping)

    def write(sharded):
        source = tmp_path / ("split" if sharded else "single")
        source.mkdir()
        (source / "config.json").write_text(json.dumps(config))
        (source / "hf_quant_config.json").write_text(json.dumps({"model": {"parameter_groups": groups}}))
        for asset in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "processor_config.json",
            "generation_config.json",
        ):
            (source / asset).write_text("{}")
        if sharded:
            files = {key: f"part-{i % 4}.safetensors" for i, key in enumerate(reversed(tensors))}
            (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))
        else:
            files = dict.fromkeys(tensors, "model.safetensors")
        for filename in set(files.values()):
            save_file({k: t for k, t in tensors.items() if files[k] == filename}, source / filename)
        return source

    return tensors, expected, write


def test_expert_values_across_shards(expert_snapshot, tmp_path):
    from safetensors.torch import load_file

    from scripts.tools.convert_inkling2_loop import convert_checkpoint

    _, expected, write = expert_snapshot
    for sharded in (False, True):
        output = tmp_path / f"out-{sharded}"
        if sharded:
            output.mkdir()
        convert_checkpoint(write(sharded), output)
        torch.testing.assert_close(load_file(output / "model.safetensors"), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "layer,suffix,value",
    [
        (19, "_scale", -1),
        (19, "_scale", float("nan")),
        (19, "_amax", -1),
        (19, "_amax", float("inf")),
        (19, "_outer_scale_denominator", 0),
        (20, "_scale", 255),
    ],
)
def test_invalid_expert_companion_never_published(expert_snapshot, tmp_path, layer, suffix, value):
    from scripts.tools.convert_inkling2_loop import convert_checkpoint

    tensors, _, write = expert_snapshot
    key = f"model.llm.layers.{layer}.mlp.experts.w2_weight{suffix}"
    bad = tensors[key].float()
    bad.view(-1)[-1] = value
    tensors[key] = bad.to(tensors[key].dtype)
    source = write(True)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match=suffix):
        convert_checkpoint(source, output, max_shard_size="16KB")
    assert list(tmp_path.iterdir()) == [source]
