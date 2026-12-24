"""Two-update mixed calculator/search recipe over the project-owned RL gym.

The default two tasks are covered by the live two-turn acceptance. The
optional decimal, leg-counting and word-sorting direct tasks have since
passed their own real single-task GPU acceptance through the p7
direct-completion gate (``--recipe rl_gym --gym-task <task>``); those runs
remain engineering closure, not convergence validation.

The p7 ``--rubric-mode {composite,group}`` acceptance additionally rebuilds
this recipe with a pinned composed rubric through the full typed config:
``composite`` pairs only with ``decimal_arithmetic`` (equal-weight
``decimal_exact_reward`` + ``decimal_arithmetic_reward`` terms, no group)
and ``group`` pairs only with ``word_sorting`` (group-only
``word_sorting_rank_reward`` at weight 1.0). Both modes passed their real
two-update GPU acceptance with independently recomputed rewards. The rubric
produced here stays the legacy function rubric; omitting ``--rubric-mode``
keeps this recipe byte-identical.
"""

from __future__ import annotations

from examples.rl.kimi_tool_math import make_kimi_tool_math_config
from titaninfra.config import RLConfig, RLGymConfig, RLGymEnvironmentConfig
from titaninfra.config.gym import RL_GYM_REWARD_FN_PATH
from titaninfra.rl.gym import RLGym, rl_gym_dataset


def make_environment() -> RLGym:
    return RLGym()


def make_kimi_rl_gym_config(
    *,
    dump_folder: str,
    ckpt_subdir: str,
    base_url: str = "http://127.0.0.1:18091",
    gym: RLGymConfig | None = None,
) -> RLConfig:
    base = make_kimi_tool_math_config(
        dump_folder=dump_folder,
        ckpt_subdir=ckpt_subdir,
        base_url=base_url,
    )
    environment = RLGymEnvironmentConfig(
        gym=gym if gym is not None else RLGymConfig(),
        timeout_seconds=base.environment.timeout_seconds,
        max_context_tokens=base.environment.max_context_tokens,
    )
    data = base.model_dump(mode="python")
    data["environment"] = environment.model_dump(mode="python")
    data["rubric"] = base.rubric.model_copy(update={"fn": RL_GYM_REWARD_FN_PATH})
    return RLConfig(**data)


__all__ = ["make_environment", "make_kimi_rl_gym_config", "rl_gym_dataset"]
