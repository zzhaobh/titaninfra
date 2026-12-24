import json

import pytest
import torch


def test_public_dcp_hf_roundtrip(tmp_path):
    pytest.importorskip("torchtitan")
    import torch.distributed.checkpoint as dcp
    from safetensors import safe_open

    from titaninfra import from_hf, to_hf
    from titaninfra.models import load_model_spec

    cfg = load_model_spec("inkling2_loop", "debugmodel")
    model = cfg.build()
    model.init_states()
    with torch.no_grad():
        model.message_query.copy_(torch.linspace(-0.33, 0.34, model.message_query.numel()).view_as(model.message_query))
        bias = model.layers["0"].feed_forward.expert_bias_E
        bias.copy_(torch.linspace(-0.1, 0.1, bias.numel()))
    original = model.state_dict()
    assets = tmp_path / "assets"
    assets.mkdir()
    for name in ("config.json", "processor_config.json", "chat_template.jinja", "tiktoken/tokenizer.model"):
        path = assets / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("{}")
    dcp.save(original, checkpoint_id=tmp_path / "input")
    exported = tmp_path / "export"
    exported.mkdir()
    to_hf(str(tmp_path / "input"), str(exported), "inkling2_loop/debugmodel", str(assets), "bfloat16", "256KB")
    for name in ("processor_config.json", "chat_template.jinja", "tiktoken/tokenizer.model"):
        assert (exported / name).read_text() == "{}"
    index = json.loads((exported / "model.safetensors.index.json").read_text())["weight_map"]
    assert len(set(index.values())) > 1
    for key, dtype in (
        ("model.language_model.message_input.query", torch.float32),
        ("model.language_model.layers.0.mlp.gate.e_score_correction_bias", torch.float32),
        ("model.language_model.layers.0.mlp.experts.gate_up_proj", torch.bfloat16),
    ):
        with safe_open(exported / index[key], framework="pt") as f:
            assert f.get_tensor(key).dtype == dtype
    restored = tmp_path / "restored"
    from_hf(str(exported), str(restored), "inkling2_loop/debugmodel")
    actual = {k: torch.empty_like(v) for k, v in original.items()}
    dcp.load(actual, checkpoint_id=restored)
    preserve = {name for name, _ in model.named_preserve_dtype_params()} | set(dict(model.named_buffers()))
    for name, tensor in original.items():
        expected = tensor if name in preserve else tensor.bfloat16().to(tensor.dtype)
        torch.testing.assert_close(actual[name], expected, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("defect", ["extra", "integer", "missing", "shape", "duplicate", "index", "duplicate_index"])
def test_rejects_invalid_hf_source_before_dcp_load(tmp_path, defect):
    from safetensors.torch import save_file

    from titaninfra import from_hf
    from titaninfra.models import load_model_spec

    cfg = load_model_spec("inkling2_loop", "debugmodel")
    model = cfg.build()
    model.init_states()
    weights = model.state_dict_adapter_cls(cfg, None).to_hf(model.state_dict())
    src, dest = tmp_path / "source", tmp_path / "dest"
    src.mkdir()
    key = "lm_head.weight"
    if defect == "extra":
        weights["extra.weight"] = torch.ones(1)
    elif defect == "integer":
        weights[key] = weights[key].int()
    elif defect == "missing":
        del weights[key]
    elif defect == "shape":
        weights[key] = weights[key][:-1]
    elif defect == "duplicate":
        save_file({key: weights[key]}, src / "other.safetensors")
    filename = "model.safetensors"
    if defect in ("index", "duplicate_index"):
        filename = "model-00001-of-00002.safetensors"
        index = dict.fromkeys(weights, filename)
        index[key] = "model-00002-of-00002.safetensors"
        mapping = json.dumps(index)
        if defect == "duplicate_index":
            mapping = mapping[:-1] + f', "{key}": "{filename}"}}'
        (src / "model.safetensors.index.json").write_text('{"weight_map":' + mapping + "}")
    save_file(weights, src / filename)
    with pytest.raises(ValueError, match="extra.weight|lm_head.weight"):
        from_hf(str(src), str(dest), "inkling2_loop/debugmodel")
    assert not dest.exists()


def test_lora_reads_only_the_original_hf_weights_and_keeps_new_factors(tmp_path):
    pytest.importorskip("torchtitan")
    import torch.distributed.checkpoint as dcp
    from safetensors.torch import save_file
    from torchtitan.config.transform import transform_model_config_
    from torchtitan.config.transform.lora import LoRATransform

    from titaninfra.models import load_model_spec

    cfg = load_model_spec("inkling2_loop", "debugmodel")
    base = cfg.build()
    base.init_states()
    original = base.state_dict()
    adapter_cls = base.state_dict_adapter_cls
    weights = adapter_cls(cfg, None).to_hf(original)
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    cfg = transform_model_config_(cfg, [LoRATransform(rank=4, target_modules=["attention.wq"])])
    model = cfg.build()
    model.init_states()
    adapter = adapter_cls(cfg, None)
    state = model.state_dict()
    new = {k: v.clone() for k, v in state.items() if ".lora_" in k}
    assert len(new) == 2 * len(cfg.layers)
    destination = adapter.to_hf({k: torch.zeros_like(v) for k, v in state.items() if k not in new})
    reader = adapter.get_hf_storage_reader(str(tmp_path))
    dcp.load(destination, storage_reader=reader)
    incompatible = model.load_state_dict(adapter.from_hf(destination), strict=False)
    assert set(incompatible.missing_keys) == new.keys() and not incompatible.unexpected_keys
    for key, tensor in model.state_dict().items():
        expected = new[key] if key in new else original[key]
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0, msg=key)
    # The base reader must still reject extra or missing on-disk tensors.
    save_file(weights | {"layers.0.attention.wq.lora_a.weight": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="unexpected HF tensor.*lora_a"):
        adapter.get_hf_storage_reader(str(tmp_path))
    del weights["lm_head.weight"]
    save_file(weights, path)
    with pytest.raises(ValueError, match="Missing.*lm_head.weight"):
        adapter.get_hf_storage_reader(str(tmp_path))
    with pytest.raises(KeyError, match="lora_"):
        adapter.to_hf(model.state_dict())


def test_mini_checks_actual_checkpoint_separately_from_tokenizer(tmp_path):
    pytest.importorskip("torchtitan")
    from titaninfra.models import load_model_spec

    cfg = load_model_spec("inkling2_loop", "Mini")
    tokenizer, weights = tmp_path / "tokenizer", tmp_path / "weights"
    tokenizer.mkdir()
    weights.mkdir()
    adapter = cfg._owner.state_dict_adapter_cls(cfg, str(tokenizer))
    loop = dict(core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=False)
    for kind, spec in [("inkling2", loop), ("inkling2_loop", dict(loop, num_passes=2)), ("inkling2_loop", {})]:
        (weights / "config.json").write_text(json.dumps({"model_type": kind, "text_config": {"loop_config": spec}}))
        with pytest.raises(ValueError, match="model_type|loop_config"):
            adapter.get_hf_storage_reader(str(weights))
    with pytest.raises(ValueError, match="model_type|text_config"):
        (weights / "config.json").write_text("{}")
        adapter.get_hf_storage_reader(str(weights))


@pytest.mark.parametrize("direction", ["import", "export"])
def test_public_conversion_output_isolation(tmp_path, direction):
    from titaninfra import from_hf, to_hf

    source, assets, occupied = (tmp_path / name for name in ("source", "assets", "occupied"))
    for path in (source, assets, occupied):
        (path / "sharded").mkdir(parents=True)
        (path / "sharded/original").write_bytes(b"original")
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    destinations = [source, source / "out", alias / "out", tmp_path, occupied]
    if direction == "export":
        destinations.extend([assets, assets / "out"])
    for dest in destinations:
        with pytest.raises(ValueError, match="output"):
            if direction == "export":
                to_hf(str(source), str(dest), "inkling2_loop/debugmodel", str(assets))
            else:
                from_hf(str(source), str(dest), "inkling2_loop/debugmodel")
        for path in (source, assets, occupied):
            assert list(path.iterdir()) == [path / "sharded"]
            assert (path / "sharded/original").read_bytes() == b"original"


@pytest.mark.parametrize("marker", ["hf_quant_config.json", "config.json"])
def test_export_rejects_quantized_assets(tmp_path, marker):
    from titaninfra import to_hf

    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / marker).write_text(json.dumps({"quantization_config": {"quant_method": "nvfp4"}}))
    with pytest.raises(ValueError, match="convert_inkling2_loop"):
        to_hf(str(tmp_path / "input"), str(tmp_path / "out"), "inkling2_loop/debugmodel", str(assets))
    assert list(tmp_path.iterdir()) == [assets]


@pytest.mark.parametrize("direction", ["import", "export"])
def test_incomplete_checkpoint_never_published(tmp_path, monkeypatch, direction):
    import torch.distributed.checkpoint as dcp

    from titaninfra import from_hf, to_hf
    from titaninfra.models import load_model_spec

    name = "inkling2_loop/debugmodel"
    model = load_model_spec("inkling2_loop", "debugmodel").build()
    model.init_states()
    source, exported, output = (tmp_path / key for key in ("source", "exported", "output"))
    dcp.save(model.state_dict(), checkpoint_id=source)
    if direction == "import":
        to_hf(str(source), str(exported), name, str(source))
        output.mkdir()
    save = dcp.save

    def incomplete(state, **kwargs):
        if direction == "import":
            partial = state.copy()
            partial.pop(next(iter(partial)))
            save(partial, **kwargs)
        else:
            from pathlib import Path

            save(state, **kwargs)
            index = Path(kwargs["storage_writer"].consolidated_output_path) / "model.safetensors.index.json"
            data = json.loads(index.read_bytes())
            data["weight_map"].pop(next(iter(state)))
            index.write_text(json.dumps(data))

    monkeypatch.setattr(dcp, "save", incomplete)
    before = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match="[Mm]issing|coverage"):
        if direction == "import":
            from_hf(str(exported), str(output), name)
        else:
            to_hf(str(source), str(output), name, str(source))
    assert set(tmp_path.iterdir()) == before
    if direction == "import":
        assert not list(output.iterdir())


def test_feature_sharded_w13_rejected():
    from unittest.mock import Mock

    from torch.distributed.tensor import DTensor, Shard

    from titaninfra.models import load_model_spec

    cfg = load_model_spec("inkling2_loop", "debugmodel")
    adapter = cfg._owner.state_dict_adapter_cls(cfg, None)
    weight = Mock(spec=DTensor, placements=(Shard(2),))
    with pytest.raises(ValueError, match="feature-sharded W13"):
        adapter.to_hf({"layers.0.feed_forward.routed_experts.w13.weight": weight})


def test_failed_asset_copy_preserves_sharded_and_empty_output(tmp_path, monkeypatch):
    import shutil

    import torch.distributed.checkpoint as dcp

    from titaninfra import to_hf
    from titaninfra.models import load_model_spec

    model = load_model_spec("inkling2_loop", "debugmodel").build()
    model.init_states()
    source, output = tmp_path / "source", tmp_path / "output"
    dcp.save(model.state_dict(), checkpoint_id=source)
    (source / "config.json").write_text("{}")
    (source / "sharded").mkdir()
    original = source / "sharded/original"
    original.write_bytes(b"original")
    output.mkdir()

    def interrupt(src, dst):
        assert not list(output.iterdir())
        raise OSError("interrupted")

    monkeypatch.setattr(shutil, "copy2", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        to_hf(str(source), str(output), "inkling2_loop/debugmodel", str(source))
    assert not list(output.iterdir())
    assert original.read_bytes() == b"original"
    assert set(tmp_path.iterdir()) == {source, output}
