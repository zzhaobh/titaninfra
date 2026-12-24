"""Saved RL dataset paths keep their identity when resolved against the current config API."""

from importlib import import_module

import pytest

from titaninfra.config import (
    ArithmeticDatasetConfig,
    EvaluationConfig,
    FunctionEnvConfig,
    GSM8KDatasetConfig,
    GSM8KToolDatasetConfig,
    OpenMathDatasetConfig,
    SQuADDatasetConfig,
    SQuADSearchDatasetConfig,
)
from titaninfra.rl.trainer import _resolve_dataset_iterator
from titaninfra.rl.types import Sample

_dataset_cases = pytest.mark.parametrize(
    ("saved_path", "config_type", "kwargs"),
    [
        (
            "titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config",
            ArithmeticDatasetConfig,
            {"seed": 11, "num_samples": 4, "num_steps": 4},
        ),
        (
            "titaninfra.rl.datasets.gsm8k:GSM8KDataset.Config",
            GSM8KDatasetConfig,
            {"split": "train", "max_samples": 7, "max_prompt_chars": 120},
        ),
        (
            "titaninfra.rl.datasets.gsm8k_tool:GSM8KToolDataset.Config",
            GSM8KToolDatasetConfig,
            {"split": "train", "target": "annotation", "require_non_integer": True},
        ),
        (
            "titaninfra.rl.datasets.openmath:OpenMathDataset.Config",
            OpenMathDatasetConfig,
            {"seed": 13, "offset": 4, "max_samples": 6, "scan_rows": 100},
        ),
        (
            "titaninfra.rl.datasets.squad:SQuADDataset.Config",
            SQuADDatasetConfig,
            {"split": "train", "seed": 17, "max_samples": 9},
        ),
        (
            "titaninfra.rl.datasets.squad_search:SQuADSearchDataset.Config",
            SQuADSearchDatasetConfig,
            {"split": "train", "max_question_chars": 99, "max_context_chars": 850},
        ),
    ],
)


@pytest.mark.parametrize("recipe_type", [FunctionEnvConfig, EvaluationConfig])
@_dataset_cases
def test_saved_dataset_path_preserves_identity_and_builds_current_config(
    monkeypatch, recipe_type, saved_path, config_type, kwargs
):
    module, attr = saved_path.split(":")
    dataset_type = getattr(import_module(module), attr.removesuffix(".Config"))
    assert not hasattr(dataset_type, "Config")
    sample = Sample(sample_id="offline", messages=({"role": "user", "content": "Hello"},))
    builds = []

    def record_build(dataset):
        builds.append(dataset.config)
        return iter((sample,))

    # Exercise the actual config factory and intercept the runtime before any I/O.
    monkeypatch.setattr(dataset_type, "build", record_build)
    for path in (saved_path, f"titaninfra.config:{config_type.__name__}"):
        recipe = recipe_type(dataset=path, dataset_kwargs=kwargs)
        restored = recipe_type.model_validate_json(recipe.model_dump_json())
        assert list(_resolve_dataset_iterator(restored.dataset, restored.dataset_kwargs)) == [sample]
        assert restored.model_dump(mode="json")["dataset"] == path

    expected = config_type(**kwargs)
    assert builds == [expected, expected]
    assert all(type(config) is config_type for config in builds)


def test_similar_dataset_paths_still_use_normal_attribute_lookup():
    with pytest.raises(AttributeError, match="ArithmeticDataset"):
        _resolve_dataset_iterator("titaninfra.rl.datasets.gsm8k:ArithmeticDataset.Config")
