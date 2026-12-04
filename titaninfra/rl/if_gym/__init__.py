"""Deterministic instruction-following gym: verifiable IFEval-style tasks for RL."""

from importlib import import_module

_LAZY_EXPORTS = {
    "SUPPORTED_INSTRUCTION_IDS": ("titaninfra.rl.if_gym.instructions", "SUPPORTED_INSTRUCTION_IDS"),
    "check_instruction": ("titaninfra.rl.if_gym.instructions", "check_instruction"),
    "BUILTIN_LICENSE": ("titaninfra.rl.if_gym.config", "BUILTIN_LICENSE"),
    "BUILTIN_SOURCE_DATASET": ("titaninfra.rl.if_gym.config", "BUILTIN_SOURCE_DATASET"),
    "IFEVAL_DATASET": ("titaninfra.rl.if_gym.config", "IFEVAL_DATASET"),
    "IFEVAL_LICENSE": ("titaninfra.rl.if_gym.config", "IFEVAL_LICENSE"),
    "IFEVAL_REVISION": ("titaninfra.rl.if_gym.config", "IFEVAL_REVISION"),
    "IF_DATASET_PATH": ("titaninfra.rl.if_gym.config", "IF_DATASET_PATH"),
    "IF_FACTORY_PATH": ("titaninfra.rl.if_gym.config", "IF_FACTORY_PATH"),
    "IF_GROUP_REWARD_PATH": ("titaninfra.rl.if_gym.config", "IF_GROUP_REWARD_PATH"),
    "IF_GYM_VERSION": ("titaninfra.rl.if_gym.config", "IF_GYM_VERSION"),
    "MULTI_IF_DATASET": ("titaninfra.rl.if_gym.config", "MULTI_IF_DATASET"),
    "MULTI_IF_LICENSE": ("titaninfra.rl.if_gym.config", "MULTI_IF_LICENSE"),
    "MULTI_IF_REVISION": ("titaninfra.rl.if_gym.config", "MULTI_IF_REVISION"),
    "IFGymConfig": ("titaninfra.rl.if_gym.config", "IFGymConfig"),
    "IFEnvironmentConfig": ("titaninfra.rl.config", "IFEnvironmentConfig"),
    "if_gym_dataset": ("titaninfra.rl.if_gym.dataset", "if_gym_dataset"),
    "load_ifeval_rows": ("titaninfra.rl.if_gym.dataset", "load_ifeval_rows"),
    "load_multi_if_rows": ("titaninfra.rl.if_gym.dataset", "load_multi_if_rows"),
    "IFMessageEnv": ("titaninfra.rl.if_gym.environment", "IFMessageEnv"),
    "make_environment": ("titaninfra.rl.if_gym.environment", "make_environment"),
    "VERIFIER_VERSION": ("titaninfra.rl.if_gym.scoring", "VERIFIER_VERSION"),
    "if_turn_rewards": ("titaninfra.rl.if_gym.scoring", "if_turn_rewards"),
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
