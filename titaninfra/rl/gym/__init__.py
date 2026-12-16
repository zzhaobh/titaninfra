"""Unified, deterministic, project-owned task gym for message-centric RL.

One package hosting the two task families: the message-centric RL gym
(:class:`RLGymConfig`) and the instruction-following gym
(:class:`IFGymConfig`). This module is the canonical trusted import home —
every gym dataset/factory/reward ``"module:attr"`` path points here. Public
names load lazily so importing a lightweight submodule does not import the
full stack.
"""

from importlib import import_module

_LAZY_EXPORTS = {
    "make_image_qa_environment": ("titaninfra.rl.gym.environment", "make_image_qa_environment"),
    "image_qa_dataset": ("titaninfra.rl.gym.image_qa", "image_qa_dataset"),
    "image_qa_reward": ("titaninfra.rl.gym.image_qa", "image_qa_reward"),
    "CurriculumConfig": ("titaninfra.rl.gym.config", "CurriculumConfig"),
    "ArithmeticConfig": ("titaninfra.rl.gym.config", "ArithmeticConfig"),
    "DecimalArithmeticConfig": ("titaninfra.rl.gym.config", "DecimalArithmeticConfig"),
    "LegCountingConfig": ("titaninfra.rl.gym.config", "LegCountingConfig"),
    "RLGymConfig": ("titaninfra.rl.gym.config", "RLGymConfig"),
    "RLGymEnvironmentConfig": ("titaninfra.rl.config", "RLGymEnvironmentConfig"),
    "SearchConfig": ("titaninfra.rl.gym.config", "SearchConfig"),
    "SearchTaskConfig": ("titaninfra.rl.gym.config", "SearchTaskConfig"),
    "WordSortingConfig": ("titaninfra.rl.gym.config", "WordSortingConfig"),
    "normalize_trusted_path": ("titaninfra.rl.gym.config", "normalize_trusted_path"),
    "BUILTIN_LICENSE": ("titaninfra.rl.gym.config", "BUILTIN_LICENSE"),
    "BUILTIN_SOURCE_DATASET": ("titaninfra.rl.gym.config", "BUILTIN_SOURCE_DATASET"),
    "IFEVAL_DATASET": ("titaninfra.rl.gym.config", "IFEVAL_DATASET"),
    "IFEVAL_LICENSE": ("titaninfra.rl.gym.config", "IFEVAL_LICENSE"),
    "IFEVAL_REVISION": ("titaninfra.rl.gym.config", "IFEVAL_REVISION"),
    "IF_DATASET_PATH": ("titaninfra.rl.gym.config", "IF_DATASET_PATH"),
    "IF_FACTORY_PATH": ("titaninfra.rl.gym.config", "IF_FACTORY_PATH"),
    "IF_GROUP_REWARD_PATH": ("titaninfra.rl.gym.config", "IF_GROUP_REWARD_PATH"),
    "IF_GYM_VERSION": ("titaninfra.rl.gym.config", "IF_GYM_VERSION"),
    "MULTI_IF_DATASET": ("titaninfra.rl.gym.config", "MULTI_IF_DATASET"),
    "MULTI_IF_LICENSE": ("titaninfra.rl.gym.config", "MULTI_IF_LICENSE"),
    "MULTI_IF_REVISION": ("titaninfra.rl.gym.config", "MULTI_IF_REVISION"),
    "SOURCE_MAX_TURNS": ("titaninfra.rl.gym.config", "SOURCE_MAX_TURNS"),
    "IFGymConfig": ("titaninfra.rl.gym.config", "IFGymConfig"),
    "IFEnvironmentConfig": ("titaninfra.rl.config", "IFEnvironmentConfig"),
    "SUPPORTED_INSTRUCTION_IDS": ("titaninfra.rl.gym.instructions", "SUPPORTED_INSTRUCTION_IDS"),
    "check_instruction": ("titaninfra.rl.gym.instructions", "check_instruction"),
    "RL_GYM_DATASET_PATH": ("titaninfra.rl.gym.config", "RL_GYM_DATASET_PATH"),
    "RL_GYM_FACTORY_PATH": ("titaninfra.rl.gym.config", "RL_GYM_FACTORY_PATH"),
    "RL_GYM_REWARD_FN_PATH": ("titaninfra.rl.gym.config", "RL_GYM_REWARD_FN_PATH"),
    "RLGymDataset": ("titaninfra.rl.gym.dataset", "RLGymDataset"),
    "rl_gym_dataset": ("titaninfra.rl.gym.dataset", "rl_gym_dataset"),
    "if_gym_dataset": ("titaninfra.rl.gym.dataset", "if_gym_dataset"),
    "load_ifeval_rows": ("titaninfra.rl.gym.dataset", "load_ifeval_rows"),
    "load_multi_if_rows": ("titaninfra.rl.gym.dataset", "load_multi_if_rows"),
    "SEARCH_SYSTEM_PROMPT": ("titaninfra.rl.gym.tools", "SEARCH_SYSTEM_PROMPT"),
    "TOOL_MATH_SYSTEM_PROMPT": ("titaninfra.rl.gym.tools", "TOOL_MATH_SYSTEM_PROMPT"),
    "search_qa_messages": ("titaninfra.rl.gym.tools", "search_qa_messages"),
    "tool_math_messages": ("titaninfra.rl.gym.tools", "tool_math_messages"),
    "calculator": ("titaninfra.rl.gym.tools", "calculator"),
    "make_search_tool": ("titaninfra.rl.gym.tools", "make_search_tool"),
    "RLGym": ("titaninfra.rl.gym.environment", "RLGym"),
    "make_rl_gym_environment": ("titaninfra.rl.gym.environment", "make_rl_gym_environment"),
    "IFMessageEnv": ("titaninfra.rl.gym.environment", "IFMessageEnv"),
    "make_if_environment": ("titaninfra.rl.gym.environment", "make_if_environment"),
    "RL_GYM_VERIFIER_VERSION": ("titaninfra.rl.gym.scoring", "RL_GYM_VERIFIER_VERSION"),
    "IF_VERIFIER_VERSION": ("titaninfra.rl.gym.scoring", "IF_VERIFIER_VERSION"),
    "decimal_arithmetic_reward": ("titaninfra.rl.gym.scoring", "decimal_arithmetic_reward"),
    "decimal_exact_reward": ("titaninfra.rl.gym.scoring", "decimal_exact_reward"),
    "rl_gym_reward": ("titaninfra.rl.gym.scoring", "rl_gym_reward"),
    "word_sorting_rank_reward": ("titaninfra.rl.gym.scoring", "word_sorting_rank_reward"),
    "word_sorting_reward": ("titaninfra.rl.gym.scoring", "word_sorting_reward"),
    "word_sorting_score": ("titaninfra.rl.gym.scoring", "word_sorting_score"),
    "if_turn_rewards": ("titaninfra.rl.gym.scoring", "if_turn_rewards"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attribute = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
