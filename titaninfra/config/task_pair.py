"""Validate RL dataset, environment and reward combinations before loading data."""

from __future__ import annotations

import re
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
GEOMETRY_SPLIT_DATASET_PATH = "titaninfra.rl.datasets.geometry3k:split_tasks"
GEOMETRY_BASE_DATASET_PATH = "titaninfra.rl.datasets.geometry3k_base:tasks"
GEOMETRY_READERS = (GEOMETRY_DATASET_PATH, GEOMETRY_SPLIT_DATASET_PATH, GEOMETRY_BASE_DATASET_PATH)
_GRID = "titaninfra.rl.gym:image_qa_dataset"
_IMAGE_FACTORY = "titaninfra.rl.gym:make_image_qa_environment"
_IMAGE_REWARDS = {
    **dict.fromkeys(GEOMETRY_READERS, "titaninfra.rl.rubrics.geometry3k:geometry3k_reward"),
    _GRID: "titaninfra.rl.gym:image_qa_reward",
}


def screened_draw_ids(config: RLConfig) -> tuple[str, ...] | None:
    """Check and return the finite draw order, or None for an update target.

    The split reader can select the same train_ids without changing its update target.
    Only readers that commit a prompt cursor through empty draws and resume from
    that cursor can use the finite budget.
    """
    from titaninfra.config.rl import GRPOConfig, SyncConfig

    env = config.environment
    if env.dataset != GEOMETRY_BASE_DATASET_PATH:
        return None
    algorithm = config.algorithm
    if (
        not isinstance(config.schedule, SyncConfig)
        or not isinstance(algorithm, GRPOConfig)
        or env.dataset_mode != "stream"
        or algorithm.max_candidate_groups is not None
    ):
        raise ValueError("Screened image GRPO requires a synchronous fixed draw budget")
    ids = env.dataset_kwargs.get("train_ids")
    if not isinstance(ids, (list, tuple)) or not ids or len(ids) != config.train.steps * algorithm.num_prompts_per_step:
        raise ValueError("Screened train_ids must cover train.steps * algorithm.num_prompts_per_step exactly")
    # Direct and restored configs retain the current Mini Base admission limit
    # until exhaustion and cursor recovery pass on a longer ordered selection.
    if len(ids) > 80:
        raise ValueError("Mini Base training currently accepts at most 80 screened train_ids")
    if config.schedule.max_consecutive_empty_steps < config.train.steps:
        raise ValueError("max_consecutive_empty_steps must cover all screened draws, including an empty final draw")
    return tuple(ids)


def _validate_geometry(config: RLConfig) -> None:
    env = config.environment
    kwargs = env.dataset_kwargs
    path = kwargs.get("path")
    limit = kwargs.get("max_samples")
    if not isinstance(path, str) or not path.strip() or kwargs.get("split") != "train":
        raise ValueError("Geometry3K task pair requires a local path and train split")
    if env.dataset in (GEOMETRY_SPLIT_DATASET_PATH, GEOMETRY_BASE_DATASET_PATH):
        ids = kwargs.get("train_ids")
        if env.dataset == GEOMETRY_BASE_DATASET_PATH and (
            config.model.name != "inkling2_loop/Mini" or not ids or config.evaluation is not None
        ):
            raise ValueError("Mini Base requires screened train_ids and independent held-out evaluation")
        if kwargs.keys() - {"path", "split", "train_ids"} or (
            "train_ids" in kwargs
            and (
                not isinstance(ids, (list, tuple))
                or not ids
                or any(not isinstance(s, str) or not re.fullmatch(r"geometry3k:train:(0|[1-9][0-9]*)", s) for s in ids)
                or len(set(ids)) != len(ids)
            )
        ):
            raise ValueError("Geometry3K split task pair accepts only an optional ordered list of unique train_ids")
    elif kwargs.keys() - {"path", "split", "max_samples"} or (
        "max_samples" in kwargs and (type(limit) is not int or limit < 1)
    ):
        raise ValueError("Geometry3K task pair requires a local path, train split and optional positive max_samples")
    evaluation = config.evaluation
    if evaluation and (
        evaluation.dataset != env.dataset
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
            or (env.dataset in GEOMETRY_READERS and env.max_turns != 1)
            or not config.generator.image_inputs
        ):
            raise ValueError("image task pair requires the matching factory, turn budget, input mode and rubric")
        if env.dataset in GEOMETRY_READERS:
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
    return (
        config.environment.dataset in _IMAGE_REWARDS
        or config.task_pair is not None
        or (config.mtp is not None and not config.mtp.detached)
    )


def uses_bound_checkpoint(config: RLConfig) -> bool:
    """Select the same committed step for logging, shard verification and worker startup."""
    return (
        uses_task_pair_binding(config)
        or config.mtp is not None
        or isinstance(config.train.optimizer, DistMuonConfig)
    )
