"""Tiny safetensors written as bytes so UE8M0 remains testable on older bindings."""

import json
import math
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file
from torch.distributed.checkpoint.metadata import MetadataIndex
from torch.distributed.checkpoint.planner import LoadItemType, LoadPlan, ReadItem

pytest.importorskip("torchtitan.models.common.moe")

from titaninfra.models.deepseek_v4 import _storage, build_model_config, enable_mtp, has_mtp_weights  # noqa: E402
from titaninfra.models.deepseek_v4.state_dict_adapter import DeepSeekV4StateDictAdapter  # noqa: E402

_FP4 = "layers.0.ffn.experts.0.w1.weight"
_FP8 = "layers.0.attn.wo_a.weight"
_CONFIG = {
    "model_type": "deepseek_v4",
    "expert_dtype": "fp4",
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "scale_fmt": "ue8m0",
        "weight_block_size": [128, 128],
    },
}


def _file(path, contents):
    head, raw = {}, bytearray()
    for key, (dtype, shape, payload) in contents.items():
        start = len(raw)
        raw.extend(payload)
        head[key] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(raw)]}
    header = json.dumps(head).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(len(header).to_bytes(8, "little") + header + raw)


def _write(root, data):
    root.mkdir(exist_ok=True)
    index = {}
    for i, scale in enumerate((False, True), 1):
        name = f"model-{i:05}-of-00002.safetensors"
        group = {k: v for k, v in data.items() if k.endswith(".scale") == scale}
        _file(root / name, group)
        index.update(dict.fromkeys(group, name))
    (root / "config.json").write_text(json.dumps(_CONFIG))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def _tiny():
    spec = build_model_config("debugmodel", seq_len=128)
    spec.layers = spec.layers[:2]
    return spec


@pytest.fixture(scope="module")
def packed():
    spec = enable_mtp(_tiny())
    with torch.device("meta"):
        weights = DeepSeekV4StateDictAdapter(spec).to_hf(spec.build().state_dict())
    entries = {}
    for key, value in weights.items():
        shape = value.shape
        count = math.prod(shape)
        if ".ffn.experts." in key:
            rows, cols = shape
            # Signed byte 0xf1 stores the two values +0.5 and -6.0.
            entries[key] = ("I8", [rows, cols // 2], bytes([0xF1]) * (count // 2))
            scales = bytes(127 + (i % 2) for i in range(cols // 32)) * rows
            entries[key.removesuffix(".weight") + ".scale"] = ("F8_E8M0", [rows, cols // 32], scales)
        elif key.endswith(
            tuple(
                f".{suffix}.weight"
                for suffix in (
                    "attn.wkv",
                    "attn.wq_a",
                    "attn.wq_b",
                    "attn.wo_a",
                    "attn.wo_b",
                    "ffn.shared_experts.w1",
                    "ffn.shared_experts.w2",
                    "ffn.shared_experts.w3",
                    "e_proj",
                    "h_proj",
                )
            )
        ):
            rows, cols = shape
            assert not rows % 128 and not cols % 128
            entries[key] = ("F8_E4M3", shape, bytes([0x38]) * count)
            scales = bytes(126 + k % 3 for k in range(count // 16384))
            entries[key.removesuffix(".weight") + ".scale"] = ("F8_E8M0", [rows // 128, cols // 128], scales)
        elif key.endswith(".tid2eid"):
            entries[key] = ("I64", shape, b"".join(i.to_bytes(8, "little") for i in range(3)) * shape[0])
        else:
            entries[key] = ("BF16", shape, bytes(count * 2))
    return entries


def _reader(root):
    return DeepSeekV4StateDictAdapter(_tiny(), str(root)).get_hf_storage_reader(str(root))


def _request(reader, key, start, shape):
    request = ReadItem(
        type=LoadItemType.TENSOR,
        dest_index=MetadataIndex(key),
        storage_index=MetadataIndex(key),
        storage_offsets=torch.Size(start),
        dest_offsets=torch.Size([0, 0]),
        lengths=torch.Size(shape),
    )
    destination = torch.full(shape, float("nan"))
    commits = []
    planner = SimpleNamespace(
        resolve_tensor=lambda req: destination, commit_tensor=lambda req, value: commits.append(req)
    )
    reader.read_data(LoadPlan([request]), planner).wait()
    assert commits == [request]
    return destination


def test_unaligned_slice_crosses_quantization_blocks_and_tiles(tmp_path, packed, monkeypatch):
    _write(tmp_path, packed)
    reader = _reader(tmp_path)
    metadata = reader.read_metadata()
    reader.set_up_storage_reader(metadata, is_coordinator=True)
    assert has_mtp_weights(_tiny(), metadata.state_dict_metadata, hf=True)
    assert not any(name.endswith(".scale") for name in metadata.state_dict_metadata)
    assert metadata.state_dict_metadata[_FP4].size == (256, 256)
    assert metadata.state_dict_metadata[_FP8].size == (256, 2048)
    monkeypatch.setattr(_storage, "_TILE_ELEMENTS", 128 * 2048)
    fp4 = _request(reader, _FP4, (3, 29), (7, 8))
    expected = torch.tensor([-6.0, 0.5, -6.0, 1.0, -12.0, 1.0, -12.0, 1.0])
    torch.testing.assert_close(fp4, expected.expand_as(fp4), atol=0, rtol=0)
    fp8 = _request(reader, _FP8, (127, 126), (2, 4))
    torch.testing.assert_close(fp8, torch.tensor([[0.5, 0.5, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0]]), atol=0, rtol=0)
    with pytest.raises(ValueError, match="bounds"):
        _request(reader, _FP8, (255, 0), (2, 1))


def test_real_dcp_plan_and_unquantized_export(tmp_path, packed):
    source, dest = tmp_path / "source", tmp_path / "dest"
    _write(source, packed)
    spec = enable_mtp(_tiny())
    adapter = DeepSeekV4StateDictAdapter(spec, str(source))
    model = spec.build()
    logical = adapter.to_hf(model.state_dict(), to_quantized_layout=True)
    dcp.load(logical, storage_reader=adapter.get_hf_storage_reader(str(source), from_quantized=True))
    restored = adapter.from_hf(logical, is_quantized_layout=True)
    model.load_state_dict(restored)
    torch.testing.assert_close(
        restored["layers.0.feed_forward.routed_experts.w13.weight"][0, 0, 0, :2], torch.tensor([0.5, -6.0])
    )
    dcp.save(restored, checkpoint_id=tmp_path / "dcp")
    reloaded = {k: torch.empty_like(v) for k, v in restored.items()}
    dcp.load(reloaded, checkpoint_id=tmp_path / "dcp")
    for name, value in restored.items():
        torch.testing.assert_close(value, reloaded[name], atol=0, rtol=0)
    dest.mkdir()
    shutil.copyfile(source / "config.json", dest / "config.json")
    save_file({k: v.contiguous().clone() for k, v in adapter.to_hf(reloaded).items()}, dest / "model.safetensors")
    with pytest.raises(ValueError, match="source"):
        adapter.finalize_hf_export(source)
    adapter.finalize_hf_export(dest)
    assert json.loads((source / "config.json").read_text()) == _CONFIG
    assert json.loads((dest / "config.json").read_text()) == {"model_type": "deepseek_v4", "torch_dtype": "float32"}
    output = {k: torch.empty_like(v) for k, v in logical.items()}
    dcp.load(output, storage_reader=adapter.get_hf_storage_reader(str(dest)))
    for name, value in logical.items():
        torch.testing.assert_close(output[name], value, atol=0, rtol=0)
    with pytest.raises(ValueError, match="disagrees"):
        adapter.get_hf_storage_reader(str(dest), from_quantized=True).read_metadata()


@pytest.mark.parametrize("corruption", ["missing", "orphan", "wrong_scale", "unknown", "shifted", "declared", "size"])
def test_bad_source_rejected_before_rows(tmp_path, packed, corruption):
    data = packed.copy()
    scale = _FP4.removesuffix(".weight") + ".scale"
    if corruption == "missing":
        del data[scale]
    elif corruption == "orphan":
        data["embed.scale"] = data[scale]
    elif corruption == "wrong_scale":
        data[scale] = ("I8", *data[scale][1:])
    elif corruption == "unknown":
        data[_FP8] = ("F8_E5M2", *data[_FP8][1:])
    elif corruption == "shifted":
        data[_FP4.replace("experts.0.", "experts.10.")] = data.pop(_FP4)
    elif corruption == "size":
        data[_FP8] = ("F8_E4M3", [2**30, 4096], b"")
    _write(tmp_path, data)
    if corruption == "declared":
        (tmp_path / "config.json").write_text(json.dumps({**_CONFIG, "expert_dtype": "int4"}))
    with pytest.raises(ValueError, match="DeepSeek|V4"):
        _reader(tmp_path).read_metadata()


def test_nonfinite_scale_and_changed_source(tmp_path, packed):
    scale = _FP8.removesuffix(".weight") + ".scale"
    dtype, shape, contents = packed[scale]
    _write(tmp_path, {**packed, scale: (dtype, shape, bytes([255]) + contents[1:])})
    reader = _reader(tmp_path)
    reader.set_up_storage_reader(reader.read_metadata(), is_coordinator=True)
    with pytest.raises(ValueError, match="E8M0"):
        _request(reader, _FP8, (0, 0), (1, 1))
    info = reader.storage_data[_FP8]
    reader.storage_data[_FP8] = replace(info, identity=(0, 0, 0, 0))
    with pytest.raises(ValueError, match="changed"):
        _request(reader, _FP8, (0, 0), (1, 1))


def test_index_identity_and_storage_limits(tmp_path, packed):
    _write(tmp_path, packed)
    index_file = tmp_path / "model.safetensors.index.json"
    raw = index_file.read_text()
    index = json.loads(raw)
    index["weight_map"][_FP4] = "model-00002-of-00002.safetensors"
    index_file.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="misassigned"):
        _reader(tmp_path).read_metadata()
    index["weight_map"][_FP4] = "../model-00001-of-00002.safetensors"
    index_file.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="filename"):
        _reader(tmp_path)
    index_file.write_text(raw)
    source = tmp_path / "model-00001-of-00002.safetensors"
    with source.open("r+b") as shard:
        shard.write((_storage._MAX_JSON + 1).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="header length"):
        _reader(tmp_path).read_metadata()


def test_plain_release_does_not_silently_accept_a_packed_config(tmp_path, packed):
    _write(tmp_path, packed)
    (tmp_path / "config.json").write_text('{"model_type":"deepseek_v4"}')
    with pytest.raises(ValueError, match="disagrees"):
        _reader(tmp_path).read_metadata()
    (tmp_path / "config.json").write_text(json.dumps(_CONFIG))
    adapter = DeepSeekV4StateDictAdapter(_tiny(), str(tmp_path))
    assert not any(key.endswith(".scale") for key in adapter.fqn_to_index_mapping)
    assert set(adapter.fqn_to_index_mapping.values()) == {1}
