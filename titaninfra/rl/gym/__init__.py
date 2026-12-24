"""Unified, deterministic, project-owned task gym for message-centric RL.

One package hosting the two task families: the message-centric RL gym
(:class:`titaninfra.config.RLGymConfig`) and the instruction-following gym
(:class:`titaninfra.config.IFGymConfig`). This module is the canonical trusted import home —
every gym dataset/factory/reward ``"module:attr"`` path points here. Public
names load lazily so importing a lightweight submodule does not import the
full stack.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.rl.gym.dataset import (
        RLGymDataset,
        if_gym_dataset,
        load_ifeval_rows,
        load_multi_if_rows,
        rl_gym_dataset,
    )
    from titaninfra.rl.gym.environment import (
        IFMessageEnv,
        RLGym,
        make_if_environment,
        make_image_qa_environment,
        make_rl_gym_environment,
    )
    from titaninfra.rl.gym.image_qa import image_qa_dataset, image_qa_reward
    from titaninfra.rl.gym.instructions import SUPPORTED_INSTRUCTION_IDS, check_instruction
    from titaninfra.rl.gym.scoring import (
        IF_VERIFIER_VERSION,
        RL_GYM_VERIFIER_VERSION,
        decimal_arithmetic_reward,
        decimal_exact_reward,
        if_turn_rewards,
        rl_gym_reward,
        word_sorting_rank_reward,
        word_sorting_reward,
        word_sorting_score,
    )
    from titaninfra.rl.gym.tools import (
        SEARCH_SYSTEM_PROMPT,
        TOOL_MATH_SYSTEM_PROMPT,
        calculator,
        make_search_tool,
        search_qa_messages,
        tool_math_messages,
    )

_LAZY_EXPORTS = {
    "RLGymDataset": "titaninfra.rl.gym.dataset",
    "if_gym_dataset": "titaninfra.rl.gym.dataset",
    "load_ifeval_rows": "titaninfra.rl.gym.dataset",
    "load_multi_if_rows": "titaninfra.rl.gym.dataset",
    "rl_gym_dataset": "titaninfra.rl.gym.dataset",
    "IFMessageEnv": "titaninfra.rl.gym.environment",
    "RLGym": "titaninfra.rl.gym.environment",
    "make_if_environment": "titaninfra.rl.gym.environment",
    "make_image_qa_environment": "titaninfra.rl.gym.environment",
    "make_rl_gym_environment": "titaninfra.rl.gym.environment",
    "image_qa_dataset": "titaninfra.rl.gym.image_qa",
    "image_qa_reward": "titaninfra.rl.gym.image_qa",
    "SUPPORTED_INSTRUCTION_IDS": "titaninfra.rl.gym.instructions",
    "check_instruction": "titaninfra.rl.gym.instructions",
    "IF_VERIFIER_VERSION": "titaninfra.rl.gym.scoring",
    "RL_GYM_VERIFIER_VERSION": "titaninfra.rl.gym.scoring",
    "decimal_arithmetic_reward": "titaninfra.rl.gym.scoring",
    "decimal_exact_reward": "titaninfra.rl.gym.scoring",
    "if_turn_rewards": "titaninfra.rl.gym.scoring",
    "rl_gym_reward": "titaninfra.rl.gym.scoring",
    "word_sorting_rank_reward": "titaninfra.rl.gym.scoring",
    "word_sorting_reward": "titaninfra.rl.gym.scoring",
    "word_sorting_score": "titaninfra.rl.gym.scoring",
    "SEARCH_SYSTEM_PROMPT": "titaninfra.rl.gym.tools",
    "TOOL_MATH_SYSTEM_PROMPT": "titaninfra.rl.gym.tools",
    "calculator": "titaninfra.rl.gym.tools",
    "make_search_tool": "titaninfra.rl.gym.tools",
    "search_qa_messages": "titaninfra.rl.gym.tools",
    "tool_math_messages": "titaninfra.rl.gym.tools",
}

__all__ = [
    "IFMessageEnv",
    "IF_VERIFIER_VERSION",
    "RLGym",
    "RLGymDataset",
    "RL_GYM_VERIFIER_VERSION",
    "SEARCH_SYSTEM_PROMPT",
    "SUPPORTED_INSTRUCTION_IDS",
    "TOOL_MATH_SYSTEM_PROMPT",
    "calculator",
    "check_instruction",
    "decimal_arithmetic_reward",
    "decimal_exact_reward",
    "if_gym_dataset",
    "if_turn_rewards",
    "image_qa_dataset",
    "image_qa_reward",
    "load_ifeval_rows",
    "load_multi_if_rows",
    "make_if_environment",
    "make_image_qa_environment",
    "make_rl_gym_environment",
    "make_search_tool",
    "rl_gym_dataset",
    "rl_gym_reward",
    "search_qa_messages",
    "tool_math_messages",
    "word_sorting_rank_reward",
    "word_sorting_reward",
    "word_sorting_score",
]


def __getattr__(name: str):
    try:
        module_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
