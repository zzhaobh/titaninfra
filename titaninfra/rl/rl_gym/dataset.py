"""Dataset construction; no downloads or external task registry."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from titaninfra.rl.rl_gym.config import RLGymConfig
from titaninfra.rl.rl_gym.tasks import build_task
from titaninfra.rl.types import Sample


class RLGymDataset:
    def __init__(self, config: RLGymConfig) -> None:
        if not isinstance(config, RLGymConfig):
            raise TypeError("RLGymDataset requires an RLGymConfig")
        self.config = config

    def build(self) -> Iterator[Sample]:
        tasks = self.config.enabled_tasks()
        for index in range(self.config.size):
            kind, task_config = tasks[index % len(tasks)]
            yield build_task(kind, task_config, seed=self.config.seed, index=index)


def rl_gym_dataset(**kwargs: Any) -> Iterator[Sample]:
    return RLGymDataset(RLGymConfig.model_validate(kwargs)).build()


__all__ = ["RLGymDataset", "rl_gym_dataset"]
