"""Exercise native model-only initialization and two-source training restore on CPU."""

import json
import shutil
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file

from tests.test_lora_checkpoint import LORA, Fixture, base_state
from tests.test_lora_checkpoint_data import _factory, _optimizer, _update
from titaninfra.checkpointing.lora import LoRACheckpointManager, check_lora_identity
from titaninfra.engine._pretrain_helpers import _build_lora_checkpoint_type_map
from titaninfra.lora_export import audit_lora_checkpoint


@dataclass
class Progress:
    num_completed_steps: int = 0
    ntokens_seen: int = 0
    parallelism_context = SimpleNamespace(cp=1)

    def state_dict(self):
        return {"step": self.num_completed_steps, "ntokens_seen": self.ntokens_seen}

    def load_state_dict(self, fields):
        self.num_completed_steps = fields["step"]
        self.ntokens_seen = fields["ntokens_seen"]


def _config(folder, base, lora=LORA, **changes):
    options = dict(
        lora=lora,
        folder=str(folder),
        initial_load_path=str(base),
        initial_load_model_only=True,
        model_param_checkpoint_type_map=_build_lora_checkpoint_type_map(SimpleNamespace(lora=lora)),
        last_save_model_only=False,
        interval=1,
        keep_latest_k=0,
    )
    return LoRACheckpointManager.Config(**(options | changes))


def _manager(config, model, *, loader=None, progress=None, opt=None, sched=None, adapter=None):
    manager = config.build(
        model_parts=[model],
        optimizers=opt if opt is not None else Progress(),
        lr_schedulers=sched if sched is not None else Progress(),
        ema=None,
        extra_states={
            "train_state": progress if progress is not None else Progress(),
            "dataloader": loader if loader is not None else Progress(),
        },
        sd_adapter=adapter,
    )
    assert isinstance(manager, LoRACheckpointManager)
    return closing(manager)


@pytest.mark.parametrize("grain", [True, False], ids=["grain", "full_preload"])
def test_original_base_then_native_adapter_and_cursor(tmp_path, grain):
    # The transaction wrapper is tested separately. Here TorchTitan owns
    # selection, read ordering, saves and the real dataloader state.
    torch.manual_seed(314)
    build = _factory(tmp_path, grain, "cpt")
    base = base_state(Fixture())
    base["embedding.weight"].mul_(0.125)
    path, root = tmp_path / "original", tmp_path / "checkpoints"
    dcp.save(base, checkpoint_id=path, no_dist=True)
    model = Fixture()
    new_a = model.projection.lora_a.weight.detach().clone()
    opt, sched = _optimizer(model)
    progress = Progress()
    config = _config(root, path)
    with build() as loader, _manager(config, model, loader=loader, progress=progress, opt=opt, sched=sched) as manager:
        with pytest.raises(ValueError, match="verified base"):
            manager._flattened_model_states_sd()
        assert manager.load()
        assert torch.equal(model.projection.lora_a.weight, new_a)
        assert all(torch.equal(model.state_dict()[key], value) for key, value in base.items())
        _update(model, loader, opt, sched, grain=grain, sft=False)
        progress.num_completed_steps = 1
        progress.ntokens_seen = 10
        cursor = deepcopy(loader.state_dict())
        first = deepcopy(model.state_dict())
        assert manager.save(1)
        pin = manager.lora_binding.sha256
        audit_lora_checkpoint(root / "step-1", model, LORA, base=base, identity_sha256=pin)
        expected = _update(model, loader, opt, sched, grain=grain, sft=False)
        final_cursor = loader.state_dict()

    relocated = tmp_path / "identical-copy"
    shutil.copytree(path, relocated)
    restored = Fixture()
    with torch.no_grad():
        restored.embedding.weight.fill_(8)
        restored.projection.weight.fill_(9)
    opt2, sched2 = _optimizer(restored)
    for group in opt2.param_groups:
        for param in group["params"]:
            param.grad = torch.zeros_like(param)
    opt2.step()  # Allocate the destination slots required by plain torch.optim.AdamW.
    progress = Progress()
    with (
        build() as loader,
        _manager(
            _config(root, relocated), restored, loader=loader, progress=progress, opt=opt2, sched=sched2
        ) as manager,
    ):
        assert manager.lora_binding.sha256 == pin
        with patch.object(manager, "_load_checkpoint", wraps=manager._load_checkpoint) as reads:
            assert manager.load()
        base_read, step_read = reads.call_args_list
        assert base_read.args[0] == {"model": manager._resume_base_model_view}
        assert base_read.args[1] == str(relocated)
        assert step_read.args[0]["model"] is manager.states["model"]
        assert step_read.args[1] == str(root / "step-1")
        assert progress.num_completed_steps == 1 and loader.state_dict() == cursor
        for name, tensor in first.items():
            assert torch.equal(restored.state_dict()[name], tensor), name
        assert _update(restored, loader, opt2, sched2, grain=grain, sft=False) == expected
        assert loader.state_dict() == final_cursor
        for name, tensor in model.state_dict().items():
            assert torch.equal(restored.state_dict()[name], tensor), name
        progress.num_completed_steps = 2
        progress.ntokens_seen = 20
        assert manager.save(2, last_step=True)
        audit_lora_checkpoint(root / "step-2", restored, LORA, base=base, identity_sha256=pin)


@pytest.mark.parametrize("fault", ["base", "alpha", "extra_frozen", "untagged", "changed_after_binding", "truncated"])
def test_invalid_step_or_base_fails_before_any_native_tensor_read(tmp_path, fault):
    base = base_state(Fixture())
    path, root = tmp_path / "base", tmp_path / "output"
    dcp.save(base, checkpoint_id=path, no_dist=True)
    config = _config(root, path)
    with _manager(config, Fixture()) as manager:
        assert manager.load()
        states = manager._flattened_model_states_sd()
        if fault == "extra_frozen":
            states["embedding.weight"] = base["embedding.weight"]
        if fault == "untagged":
            states.pop("titaninfra_lora")
        dcp.save(states, checkpoint_id=root / "step-1", no_dist=True)
    model = Fixture()
    if fault == "base":
        other = tmp_path / "same-shape"
        dcp.save({**base, "projection.weight": base["projection.weight"] + 1}, checkpoint_id=other, no_dist=True)
        config = _config(root, other)
    if fault == "alpha":
        changed = LORA.model_copy(update={"alpha": 8.0})
        model.projection._lora_scaling = changed.alpha / changed.rank
        config = _config(root, path, changed)
    before = deepcopy(model.state_dict())
    with _manager(config, model) as manager:
        if fault == "changed_after_binding":
            with next(path.glob("*.distcp")).open("ab") as stream:
                stream.write(b"changed")
        if fault == "truncated":
            next((root / "step-1").glob("*.distcp")).write_bytes(b"x")
        with patch.object(dcp.FileSystemReader, "read_data", side_effect=AssertionError("read unverified tensors")):
            with pytest.raises(ValueError, match="LoRA"):
                manager.load()
    for name, tensor in before.items():
        assert torch.equal(model.state_dict()[name], tensor), name


def test_hf_shards_are_bound_and_checked_before_reader_selection(tmp_path):
    base, root = tmp_path / "base", tmp_path / "steps"
    base.mkdir()
    (base / "config.json").write_text("{}")
    state = base_state(Fixture())
    weights = {key: f"model-{i}.safetensors" for i, key in enumerate(state)}
    index = base / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weights}))
    for key, name in weights.items():
        save_file({key: state[key]}, base / name)
    config = _config(root, base, initial_load_in_hf=True)
    with _manager(config, Fixture()) as manager:
        target = base / weights["embedding.weight"]
        save_file({"embedding.weight": state["embedding.weight"] + 1}, target)
        with pytest.raises(ValueError, match="changed after verification"):
            manager.load()
    target.unlink()
    with pytest.raises(ValueError, match="shards disagree"):
        _manager(config, Fixture())


@pytest.mark.parametrize("omit_frozen", [False, True])
def test_real_hf_reader_restores_only_frozen_view_before_dcp(tmp_path, omit_frozen):
    class Adapter:
        def __init__(self):
            self.requests = []

        def to_hf(self, state, *, to_quantized_layout):
            assert not to_quantized_layout
            self.requests.append(set(state))
            return {f"base.{k}": v.clone() for k, v in state.items()}

        def get_hf_storage_reader(self, path, from_quantized):
            assert not from_quantized
            return dcp.HuggingFaceStorageReader(path)

        def from_hf(self, state, *, is_quantized_layout):
            assert not is_quantized_layout
            if omit_frozen and len(self.requests) == 2:
                del state["base.projection.weight"]
            return {k.removeprefix("base."): v for k, v in state.items()}

    base, root = tmp_path / "hf", tmp_path / "steps"
    base.mkdir()
    (base / "config.json").write_text("{}")
    original = base_state(Fixture())
    save_file({f"base.{key}": tensor for key, tensor in original.items()}, base / "model.safetensors")
    config = _config(root, base, initial_load_in_hf=True)
    adapter, model = Adapter(), Fixture()
    with _manager(config, model, adapter=adapter) as writer:
        assert writer.load()
        assert adapter.requests == [set(original)]
        assert all(torch.equal(model.state_dict()[k], v) for k, v in original.items())
        with torch.no_grad():
            model.head.weight.add_(0.25)
            model.projection.lora_b.weight.fill_(0.125)
            model.offset.add_(1)
        writer.states["train_state"].num_completed_steps = 1
        assert writer.save(1, last_step=True)
    restored = Fixture()
    with _manager(config, restored, adapter=adapter) as reader:
        if omit_frozen:
            with pytest.raises(ValueError, match="incomplete or incompatible native view"):
                reader.load()
            with pytest.raises(ValueError, match="verified base"):
                reader._flattened_model_states_sd()
            return
        assert reader.load()
        assert adapter.requests == [set(original), {"projection.weight", "embedding.weight", "offset"}]
    for name, tensor in model.state_dict().items():
        assert torch.equal(restored.state_dict()[name], tensor), name


def test_reserved_tag_requires_one_typed_identity():
    pin = "a" * 64
    tag = f"titaninfra_lora.{pin}"
    good = {tag: dcp.BytesStorageMetadata()}
    check_lora_identity(good, pin)
    for invalid in ({}, {tag: object()}, {**good, tag + "b": dcp.BytesStorageMetadata()}):
        with pytest.raises(ValueError, match="unverifiable"):
            check_lora_identity(invalid, pin)


@pytest.mark.parametrize(
    "changed",
    [
        {"initial_load_model_only": False},
        {"initial_load_path": None},
        {"model_param_checkpoint_type_map": None},
        {"exclude_from_loading": ["train_state"]},
        {"last_save_model_only": True},
    ],
)
def test_unsafe_lora_config_cannot_resume(tmp_path, changed):
    with pytest.raises(ValueError, match="LoRA"):
        _config(tmp_path / "steps", tmp_path / "base", **changed)
