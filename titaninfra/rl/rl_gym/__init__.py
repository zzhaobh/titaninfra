"""Small, deterministic, project-owned task gym for message-centric RL."""

from importlib import import_module

_LAZY_EXPORTS = {
    "ArithmeticConfig": ("titaninfra.rl.rl_gym.config", "ArithmeticConfig"),
    "DecimalArithmeticConfig": ("titaninfra.rl.rl_gym.config", "DecimalArithmeticConfig"),
    "LegCountingConfig": ("titaninfra.rl.rl_gym.config", "LegCountingConfig"),
    "RLGymConfig": ("titaninfra.rl.rl_gym.config", "RLGymConfig"),
    "RLGymEnvironmentConfig": ("titaninfra.rl.config", "RLGymEnvironmentConfig"),
    "SearchConfig": ("titaninfra.rl.rl_gym.config", "SearchConfig"),
    "SearchTaskConfig": ("titaninfra.rl.rl_gym.config", "SearchTaskConfig"),
    "WordSortingConfig": ("titaninfra.rl.rl_gym.config", "WordSortingConfig"),
    "RLGymDataset": ("titaninfra.rl.rl_gym.dataset", "RLGymDataset"),
    "rl_gym_dataset": ("titaninfra.rl.rl_gym.dataset", "rl_gym_dataset"),
    "RLGym": ("titaninfra.rl.rl_gym.environment", "RLGym"),
    "make_environment": ("titaninfra.rl.rl_gym.environment", "make_environment"),
    "VERIFIER_VERSION": ("titaninfra.rl.rl_gym.scoring", "VERIFIER_VERSION"),
    "decimal_arithmetic_reward": ("titaninfra.rl.rl_gym.scoring", "decimal_arithmetic_reward"),
    "decimal_exact_reward": ("titaninfra.rl.rl_gym.scoring", "decimal_exact_reward"),
    "rl_gym_reward": ("titaninfra.rl.rl_gym.scoring", "rl_gym_reward"),
    "word_sorting_rank_reward": ("titaninfra.rl.rl_gym.scoring", "word_sorting_rank_reward"),
    "word_sorting_reward": ("titaninfra.rl.rl_gym.scoring", "word_sorting_reward"),
    "word_sorting_score": ("titaninfra.rl.rl_gym.scoring", "word_sorting_score"),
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
