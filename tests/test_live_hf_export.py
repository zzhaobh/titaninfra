"""CPU checks for collective export directly from a live model."""

from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard

from titaninfra.checkpointing import hf
from titaninfra.checkpointing.hf import _live_state, _samples, export_live_hf
from titaninfra.models.inkling2_loop import Inkling2StateDictAdapter, model_registry

_INDEX = "model.safetensors.index.json"
_ASSETS = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "processor_config.json",
    "tiktoken/tokenizer.model",
)


def _write_source(path, tensors, *, indexed=True):
    path.mkdir()
    for name in _ASSETS:
        file = path / name
        file.parent.mkdir(exist_ok=True)
        file.write_text("{}")
    names = (
        ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"] if indexed else ["model.safetensors"]
    )
    mapping = {}
    for i, name in enumerate(names):
        keys = sorted(tensors)[i :: len(names)]
        save_file({key: tensors[key].detach().contiguous().clone() for key in keys}, path / name)
        mapping.update(dict.fromkeys(keys, name))
    if indexed:
        (path / _INDEX).write_text(json.dumps({"weight_map": mapping}))


def _read_export(path):
    mapping = json.loads((path / _INDEX).read_bytes())["weight_map"]
    files = set(mapping.values())
    assert {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()} == files | {_INDEX, *_ASSETS}
    assert not (path / "sharded").exists()
    result = {}
    for name in files:
        shard = load_file(path / name)
        assert shard.keys() == {key for key, file in mapping.items() if file == name}
        result.update(shard)
    return result


def test_mini_float_inventory_matches_live_export_policy():
    # Check the production layout independently of the smaller value round-trip.
    with torch.device("meta"):
        cfg = model_registry("Mini")
        model = cfg.build()
    adapter = Inkling2StateDictAdapter(cfg, None)
    engine = SimpleNamespace(model_parts=[model], state_dict_adapter=adapter)
    tensors = adapter.to_hf(_live_state(engine, "bfloat16"))
    assert len(tensors) == 1115
    assert sum(k.startswith("model.vision_tower.") for k in tensors) == 422
    assert sum(k.endswith(".e_score_correction_bias") for k in tensors) == 24
    assert sum(t.dtype == torch.float32 for t in tensors.values()) == 281
    assert all(t.dtype in (torch.float32, torch.bfloat16) for t in tensors.values())
    # Pin the per-key dtype and global shape of the verified floating Mini export.
    layout = {name: [str(value.dtype), list(value.shape)] for name, value in tensors.items()}
    raw = json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(raw).hexdigest() == "460c4af8e046efa198d7e4c3f339d0ad4d121ca92aae4041890b419ff64bb095"


def test_live_mini_includes_frozen_vision_and_excludes_detached_draft(tmp_path):
    from tests.test_grain_final_export import _train
    from titaninfra.data.grain_workers import Group
    from titaninfra.engine.pretrain import _export_grain_model

    train = _train(tmp_path, freeze_params=["vision_encoder"])
    cfg = model_registry("debugmodel")
    model = cfg.build()
    model.init_states(buffer_device=torch.device("cpu"))
    profile = tmp_path / "profile"
    profile.mkdir()
    adapter = Inkling2StateDictAdapter(cfg, str(profile))
    engine = SimpleNamespace(
        model_parts=[model], state_dict_adapter=adapter, draft=nn.Linear(2, 2), num_completed_steps=1
    )
    trainer = SimpleNamespace(engine=engine, dataloader=SimpleNamespace(group=Group()))
    source, target = Path(train.initial_load_path), tmp_path / "export" / "hf"
    _write_source(source, adapter.to_hf(model.state_dict()))
    with torch.no_grad():
        # A restored tower may differ from the HF source used for shard layout.
        next(model.vision_encoder.parameters()).fill_(0.625)
        model.vision_encoder.requires_grad_(False)
        model.message_query.fill_(0.123456)
        model.layers["0"].feed_forward.expert_bias_E.fill_(0.234567)
        model.layers["0"].feed_forward.routed_experts.w13.weight.fill_(0.345678)
    _export_grain_model(trainer, train, source=source, target=target.parent)
    assert list(target.parent.iterdir()) == [target]
    assert not list(tmp_path.glob(".export-*"))
    actual = _read_export(target)
    assert len(list(target.glob("*.safetensors"))) == 2
    for name in _ASSETS:
        assert (target / name).read_bytes() == (source / name).read_bytes()
    adapter.get_hf_storage_reader(str(target))
    reloaded = adapter.from_hf(actual)
    assert reloaded.keys() == model.state_dict().keys()
    keep = {name for name, _ in model.named_preserve_dtype_params()} | set(dict(model.named_buffers()))
    for name, original in model.state_dict().items():
        expected = original if name in keep else original.bfloat16()
        torch.testing.assert_close(reloaded[name], expected, atol=0, rtol=0, msg=name)


@pytest.mark.parametrize("configured", [False, True])
def test_grain_rejects_mismatched_live_decoder_before_staging(tmp_path, configured):
    from tests.test_grain_final_export import _train
    from titaninfra.config import DSparkConfig
    from titaninfra.data.grain_workers import Group
    from titaninfra.engine.pretrain import _export_grain_model

    draft = DSparkConfig(raw_model_path=str(tmp_path / "factory"))
    train = _train(tmp_path, speculative=draft if configured else None)
    engine = SimpleNamespace(num_completed_steps=1, mini_draft=None if configured else object())
    trainer = SimpleNamespace(engine=engine, dataloader=SimpleNamespace(group=Group()))
    with pytest.raises(ValueError, match="configured detached decoder"):
        _export_grain_model(trainer, train, source=Path(train.initial_load_path), target=tmp_path / "export")
    assert not list(tmp_path.iterdir())


class _Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.Parameter(torch.arange(48, dtype=torch.float32).reshape(4, 2, 2, 3))
        self.frozen = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(3, 2), requires_grad=False)
        self.register_buffer("bias", torch.tensor([0.123456]))


class _Adapter:
    @staticmethod
    def to_hf(state):
        return {"projection": state["experts"].flatten(1, 2), "image": state["frozen"], "bias": state["bias"]}

    @staticmethod
    def get_hf_storage_reader(path):
        return dcp.HuggingFaceStorageReader(path)


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_other_structure_unindexed_source_and_explicit_precision(tmp_path, dtype):
    model = _Projection()
    engine = SimpleNamespace(model_parts=[model], state_dict_adapter=_Adapter())
    source, target = tmp_path / "source", tmp_path / "hf"
    _write_source(source, _Adapter.to_hf(model.state_dict()), indexed=False)
    export_live_hf(engine, hf_path=target, source=source, dtype=dtype)
    actual = _read_export(target)
    assert actual["image"].dtype == actual["projection"].dtype == getattr(torch, dtype)
    assert actual["bias"].dtype == torch.float32
    torch.testing.assert_close(actual["bias"], model.bias)


@pytest.mark.parametrize(
    "problem", ["occupied", "overlap", "missing", "shape", "stale-index", "dtype", "parts", "adapter"]
)
def test_refuse_invalid_live_handoff_before_writing(tmp_path, problem):
    model = _Projection()
    engine = SimpleNamespace(model_parts=[model], state_dict_adapter=_Adapter())
    source, target = tmp_path / "source", tmp_path / "hf"
    tensors = _Adapter.to_hf(model.state_dict())
    if problem == "missing":
        del tensors["image"]
    if problem == "shape":
        tensors["projection"] = tensors["projection"].flatten()
    _write_source(source, tensors)
    if problem == "occupied":
        target.mkdir()
        (target / "preserve").write_bytes(b"keep me")
    if problem == "overlap":
        target = source / "output"
    if problem == "stale-index":
        (source / _INDEX).write_text('{"weight_map":{}}')
    if problem == "parts":
        engine.model_parts.append(model)
    if problem == "adapter":
        engine.state_dict_adapter = None
    with pytest.raises(ValueError):
        export_live_hf(engine, hf_path=target, source=source, dtype="int8" if problem == "dtype" else "bfloat16")
    if problem == "occupied":
        assert (target / "preserve").read_bytes() == b"keep me"
    else:
        assert not target.exists()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 1e10])
def test_nonfinite_after_cast_is_rejected_before_io(tmp_path, value):
    model = _Projection()
    engine = SimpleNamespace(model_parts=[model], state_dict_adapter=_Adapter())
    source = tmp_path / "source"
    _write_source(source, _Adapter.to_hf(model.state_dict()))
    with torch.no_grad():
        model.experts[1, 0, 0, 1] = value
    with pytest.raises(ValueError, match="Non-finite HF export tensor: projection"):
        export_live_hf(engine, hf_path=tmp_path / "hf", source=source, dtype="float16")
    assert not (tmp_path / "hf").exists()


@pytest.mark.parametrize("key", ["image", "projection", "bias"])
def test_same_shape_corruption_is_seen_by_the_exporter(tmp_path, monkeypatch, key):
    model = _Projection()
    engine = SimpleNamespace(model_parts=[model], state_dict_adapter=_Adapter())
    source = tmp_path / "source"
    _write_source(source, _Adapter.to_hf(model.state_dict()))
    check_layout = hf._verify_hf

    def corrupt(path, expected):
        index = json.loads((path / _INDEX).read_bytes())["weight_map"]
        file = path / index[key]
        tensors = {name: t.clone() for name, t in load_file(file).items()}
        tensors[key].reshape(-1)[-1] += 10
        file.unlink()
        save_file(tensors, file)
        check_layout(path, expected)

    monkeypatch.setattr(hf, "_verify_hf", corrupt)
    with pytest.raises(ValueError, match=f"value mismatch for {key}"):
        export_live_hf(engine, hf_path=tmp_path / "hf", source=source, dtype="bfloat16")


def test_scalar_and_noncontiguous_samples_are_bounded():
    scalar = torch.tensor(0.25)
    assert list(_samples(scalar)) == [((), scalar)]
    tensor = torch.arange(8 * 120).reshape(120, 8).T
    samples = list(_samples(tensor))
    assert len(samples) == 2
    for region, values in samples:
        assert values.numel() == 16
        assert torch.equal(values, tensor[region])


def _distributed(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=(root / "rendezvous").as_uri(), timeout=timedelta(seconds=90)
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        for shape, axis in (((3, 40), 1), ((5, 8), 0), ((1, 4), 0)):
            full = torch.arange(shape[0] * shape[1]).reshape(shape)
            piece = distribute_tensor(full, mesh, [Shard(axis)])
            samples = list(_samples(piece))
            assert bool(samples) == (piece.to_local().numel() > 0)
            for region, values in samples:
                assert torch.equal(full[region], values)

        # Same singleton EDP followed by expert-axis sharding as Mini
        # on eight devices. Offsets must survive flattening gate/up.
        ep = init_device_mesh("cpu", (1, 2), mesh_dim_names=("edp_shard", "ep"))
        model = _Projection()
        experts = model.experts.detach()
        model.experts = nn.Parameter(
            DTensor.from_local(
                experts.chunk(2)[rank],
                ep,
                [_StridedShard(0, split_factor=2), Shard(0)],
                shape=experts.shape,
                stride=experts.stride(),
                run_check=False,
            )
        )
        model.frozen = nn.Parameter(distribute_tensor(model.frozen, mesh, [Shard(0)]), requires_grad=False)
        with torch.no_grad():
            model.experts.to_local().add_(rank + 1)
        engine = SimpleNamespace(model_parts=[model], state_dict_adapter=_Adapter())
        source, target = root / "source", root / "hf"
        with pytest.raises(ValueError, match="DP disagreement"):
            export_live_hf(engine, hf_path=target, source=source, dtype="bfloat16" if rank else "float32")
        with pytest.raises(ValueError, match="source index"):
            export_live_hf(engine, hf_path=target, source=root / "bad", dtype="bfloat16")
        if rank:
            model.bias.fill_(float("nan"))
        with pytest.raises(ValueError, match="rank 1: .*Non-finite HF export tensor: bias"):
            export_live_hf(engine, hf_path=target, source=source, dtype="bfloat16")
        model.bias.fill_(0.123456)
        from torch.distributed.checkpoint import _consolidate_hf_safetensors as native

        with (
            patch.object(DTensor, "full_tensor", side_effect=AssertionError("full tensor gather")),
            patch.object(
                native,
                "consolidate_safetensors_files_on_every_rank",
                wraps=native.consolidate_safetensors_files_on_every_rank,
            ) as merge,
        ):
            export_live_hf(engine, hf_path=target, source=source, dtype="bfloat16")
        merge.assert_called_once()
        assert Path(merge.call_args.kwargs["input_dir"]) == target / "sharded"
        assert Path(merge.call_args.kwargs["output_dir"]) == target
        assert set(merge.call_args.kwargs["fqn_to_index_mapping"].values()) == {1, 2}
        actual = _read_export(target)
        expected = _Adapter.to_hf(_Projection().state_dict())
        expected["projection"][:2] += 1
        expected["projection"][2:] += 2
        for name, value in expected.items():
            torch.testing.assert_close(actual[name], value if name == "bias" else value.bfloat16(), atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_two_ranks_export_live_expert_slices_and_propagate_failures(tmp_path):
    tensors = _Adapter.to_hf(_Projection().state_dict())
    _write_source(tmp_path / "source", tensors)
    _write_source(tmp_path / "bad", tensors)
    (tmp_path / "bad" / _INDEX).write_text('{"weight_map":{}}')
    torch.multiprocessing.spawn(_distributed, args=(tmp_path,), nprocs=2)
