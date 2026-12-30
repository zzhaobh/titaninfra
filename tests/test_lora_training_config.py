"""Ordinary training must bind a base independently from the adapter step."""

from types import SimpleNamespace

import pytest

from titaninfra.config import LoRAConfig
from titaninfra.engine.pretrain import _validate_lora_initialization


def _train(**changes):
    return SimpleNamespace(**({
        "initial_load_path": None,
        "initial_load_in_hf": False,
        "initial_load_model_only": None,
        "last_save_model_only": False,
        "last_save_in_hf": False,
        "exclude_from_loading": (),
        "resume_from": "/adapter-step",
    } | changes))


def test_adapter_resume_still_requires_an_independent_base(tmp_path):
    _validate_lora_initialization(SimpleNamespace(lora=None), _train(), None)
    with pytest.raises(ValueError, match="base"):
        _validate_lora_initialization(SimpleNamespace(lora=LoRAConfig(rank=8)), _train(), None)
    (tmp_path / "model.safetensors").touch()
    _validate_lora_initialization(SimpleNamespace(lora=LoRAConfig(rank=8)), _train(), str(tmp_path))


@pytest.mark.parametrize(
    "change",
    [
        {"initial_load_model_only": False},
        {"initial_load_path": "/explicit-dcp"},
        {"exclude_from_loading": ["optimizer"]},
        {"last_save_model_only": True},
        {"last_save_in_hf": True},
    ],
)
def test_adapter_training_rejects_partial_restore_and_export_only_final_steps(tmp_path, change):
    (tmp_path / "model.safetensors").touch()
    with pytest.raises(ValueError, match="model.lora"):
        _validate_lora_initialization(SimpleNamespace(lora=LoRAConfig(rank=8)), _train(**change), str(tmp_path))


def test_adapter_training_can_read_a_model_only_dcp_base():
    train = _train(initial_load_path="/base/step-0", initial_load_model_only=True)
    _validate_lora_initialization(SimpleNamespace(lora=LoRAConfig(rank=8)), train, None)
