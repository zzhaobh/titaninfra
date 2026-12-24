"""Validate RL dataset, environment and reward combinations before loading data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict, Field, field_validator

from titaninfra.config._base import ConfigModel
from titaninfra.config.environment import _TRUSTED_IMPORT_PATH
from titaninfra.config.optimizer import DistMuonConfig

if TYPE_CHECKING:
    from titaninfra.config.rl import RLConfig


class ToolTaskPair(ConfigModel):
    """Binding published by a trusted two-turn dataset module and verified at resolution."""

    model_config = ConfigDict(frozen=True)
    dataset: str
    factory: str
    rubric: str
    tool: Literal["calculator", "search"]
    dataset_seed: int = Field(strict=True)

    @field_validator("dataset", "factory", "rubric")
    @classmethod
    def _validate_trusted_path(cls, value: str) -> str:
        if not _TRUSTED_IMPORT_PATH.fullmatch(value):
            raise ValueError(f"expected a trusted 'module:attr' import path, got {value!r}")
        return value


GEOMETRY_DATASET_PATH = "titaninfra.rl.datasets.geometry3k:tasks"
_GRID = "titaninfra.rl.gym:image_qa_dataset"
_IMAGE_FACTORY = "titaninfra.rl.gym:make_image_qa_environment"
_IMAGE_REWARDS = {
    GEOMETRY_DATASET_PATH: "titaninfra.rl.rubrics.geometry3k:geometry3k_reward",
    _GRID: "titaninfra.rl.gym:image_qa_reward",
}


def _validate_geometry(config: RLConfig) -> None:
    env = config.environment
    kwargs = env.dataset_kwargs
    path = kwargs.get("path")
    limit = kwargs.get("max_samples")
    if (
        not isinstance(path, str)
        or not path.strip()
        or kwargs.get("split") != "train"
        or kwargs.keys() - {"path", "split", "max_samples"}
        or ("max_samples" in kwargs and (type(limit) is not int or limit < 1))
    ):
        raise ValueError("Geometry3K task pair requires a local path, train split and optional positive max_samples")
    evaluation = config.evaluation
    if evaluation and (
        evaluation.dataset != GEOMETRY_DATASET_PATH
        or evaluation.dataset_kwargs != {"path": path, "split": "validation"}
    ):
        raise ValueError("Geometry3K task pair requires validation from the training snapshot")


def validate_task_pair(config: RLConfig) -> None:
    """Check config-only constraints before importing a dataset or opening its files."""
    env = config.environment
    factory = getattr(env, "factory", None)
    reward = getattr(config.rubric, "fn", None)
    pair = config.task_pair
    if env.dataset in _IMAGE_REWARDS:
        if (
            pair
            or factory != _IMAGE_FACTORY
            or reward != _IMAGE_REWARDS[env.dataset]
            or (env.dataset == GEOMETRY_DATASET_PATH and env.max_turns != 1)
            or not config.generator.image_inputs
        ):
            raise ValueError("image task pair requires the matching factory, turn budget, input mode and rubric")
        if env.dataset == GEOMETRY_DATASET_PATH:
            _validate_geometry(config)
        else:
            count = env.dataset_kwargs.get("count", 64)
            if env.dataset_kwargs.keys() - {"count"} or type(count) is not int or count < 1:
                raise ValueError("grid task pair accepts only a positive integer count")
    elif pair is not None:
        if (
            (env.dataset, factory, reward) != (pair.dataset, pair.factory, pair.rubric)
            or env.dataset_kwargs
            or env.max_turns != 2
            or env.dataset_mode != "fixed_batch"
            or config.generator.image_inputs
        ):
            raise ValueError(
                "tool task pair requires its declared dataset, factory and rubric in two-turn fixed_batch mode"
            )
    elif (
        isinstance(env.dataset, str)
        and env.dataset.startswith("examples.rl.")
        and env.dataset.endswith((":gsm8k_tool_dataset", ":search_qa_dataset"))
    ):
        # A serialized example must not become an unchecked custom recipe by dropping its binding.
        raise ValueError("missing task pair declaration for the tool dataset")
    elif reward == _IMAGE_REWARDS[GEOMETRY_DATASET_PATH]:
        raise ValueError("image task pair rubric does not match the dataset")


def uses_task_pair_binding(config: RLConfig) -> bool:
    return config.environment.dataset in _IMAGE_REWARDS or config.task_pair is not None


def uses_bound_checkpoint(config: RLConfig) -> bool:
    """Select the same committed step for logging, shard verification and worker startup."""
    # False selects eager Mini DistMuon. Only None leaves this option unset.
    return (
        uses_task_pair_binding(config)
        or config.mtp is not None
        or (
            isinstance(config.train.optimizer, DistMuonConfig)
            and config.train.optimizer.dist_muon_compile_ns is not None
        )
    )
