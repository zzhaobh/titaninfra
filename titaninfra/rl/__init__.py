"""TitanInfra RL domain package.

Pure-Python domain records and configuration for RL training. Domain modules
must not import Monarch, vLLM, TorchStore, torch or any external RL
framework. Public names load lazily so importing a lightweight submodule
does not import the full stack.
"""

from importlib import import_module

_LAZY_EXPORTS = {
    "AsyncConfig": ("titaninfra.rl.config", "AsyncConfig"),
    "ActorEnvironmentConfig": ("titaninfra.rl.config", "ActorEnvironmentConfig"),
    "VLLMConfig": ("titaninfra.rl.backends.vllm.config", "VLLMConfig"),
    "CompositeRubricConfig": ("titaninfra.rl.config", "CompositeRubricConfig"),
    "CISPOConfig": ("titaninfra.rl.config", "CISPOConfig"),
    "CriticConfig": ("titaninfra.rl.config", "CriticConfig"),
    "DAPOConfig": ("titaninfra.rl.config", "DAPOConfig"),
    "DPPOConfig": ("titaninfra.rl.config", "DPPOConfig"),
    "DrGRPOConfig": ("titaninfra.rl.config", "DrGRPOConfig"),
    "GSPOConfig": ("titaninfra.rl.config", "GSPOConfig"),
    "IcePopConfig": ("titaninfra.rl.config", "IcePopConfig"),
    "DiagnosticsConfig": ("titaninfra.rl.config", "DiagnosticsConfig"),
    "RolloutParityConfig": ("titaninfra.rl.config", "RolloutParityConfig"),
    "EvaluationConfig": ("titaninfra.rl.config", "EvaluationConfig"),
    "ExpertReplayConfig": ("titaninfra.rl.config", "ExpertReplayConfig"),
    "FunctionRubricConfig": ("titaninfra.rl.config", "FunctionRubricConfig"),
    "GRPOConfig": ("titaninfra.rl.config", "GRPOConfig"),
    "LengthPenaltyConfig": ("titaninfra.rl.config", "LengthPenaltyConfig"),
    "GroupTermConfig": ("titaninfra.rl.config", "GroupTermConfig"),
    "IFEnvironmentConfig": ("titaninfra.rl.config", "IFEnvironmentConfig"),
    "IFGymConfig": ("titaninfra.rl.gym.config", "IFGymConfig"),
    "MessageEnvironmentConfig": ("titaninfra.rl.config", "MessageEnvironmentConfig"),
    "Inkling2MTPConfig": ("titaninfra.rl.config", "Inkling2MTPConfig"),
    "MonarchConfig": ("titaninfra.rl.config", "MonarchConfig"),
    "PipelinedConfig": ("titaninfra.rl.config", "PipelinedConfig"),
    "PPOConfig": ("titaninfra.rl.config", "PPOConfig"),
    "TISConfig": ("titaninfra.rl.config", "TISConfig"),
    "RendererConfig": ("titaninfra.rl.config", "RendererConfig"),
    "RewardTermConfig": ("titaninfra.rl.config", "RewardTermConfig"),
    "RLConfig": ("titaninfra.rl.config", "RLConfig"),
    "RLGymConfig": ("titaninfra.rl.gym.config", "RLGymConfig"),
    "RLGymEnvironmentConfig": ("titaninfra.rl.config", "RLGymEnvironmentConfig"),
    "RolloutConfig": ("titaninfra.rl.config", "RolloutConfig"),
    "RolloutTestConfig": ("titaninfra.rl.config", "RolloutTestConfig"),
    "PromptFilterConfig": ("titaninfra.rl.config", "PromptFilterConfig"),
    "PromptFilterResourcesConfig": ("titaninfra.rl.config", "PromptFilterResourcesConfig"),
    "ScheduleMode": ("titaninfra.rl.config", "ScheduleMode"),
    "StabilityConfig": ("titaninfra.rl.config", "StabilityConfig"),
    "StructuredOutputConfig": ("titaninfra.rl.backends.vllm.config", "StructuredOutputConfig"),
    "SyncConfig": ("titaninfra.rl.config", "SyncConfig"),
    "VLLMWeightConfig": ("titaninfra.rl.config", "VLLMWeightConfig"),
    "FunctionEnvConfig": ("titaninfra.rl.environments.function", "FunctionEnvConfig"),
    "RoutedExpertsArtifact": ("titaninfra.rl.expert_replay", "RoutedExpertsArtifact"),
    "decode_routed_experts": ("titaninfra.rl.expert_replay", "decode_routed_experts"),
    "RLResult": ("titaninfra.rl.trainer", "RLResult"),
    "RLTrainer": ("titaninfra.rl.trainer", "RLTrainer"),
}

__all__ = [
    "AsyncConfig",
    "ActorEnvironmentConfig",
    "CISPOConfig",
    "CompositeRubricConfig",
    "CriticConfig",
    "DAPOConfig",
    "DPPOConfig",
    "DrGRPOConfig",
    "GSPOConfig",
    "IcePopConfig",
    "DiagnosticsConfig",
    "RolloutParityConfig",
    "EvaluationConfig",
    "ExpertReplayConfig",
    "FunctionEnvConfig",
    "FunctionRubricConfig",
    "GRPOConfig",
    "LengthPenaltyConfig",
    "GroupTermConfig",
    "IFEnvironmentConfig",
    "IFGymConfig",
    "MessageEnvironmentConfig",
    "Inkling2MTPConfig",
    "MonarchConfig",
    "PipelinedConfig",
    "PPOConfig",
    "TISConfig",
    "RLConfig",
    "RLGymConfig",
    "RLGymEnvironmentConfig",
    "RLResult",
    "RLTrainer",
    "RendererConfig",
    "RewardTermConfig",
    "RolloutConfig",
    "RolloutTestConfig",
    "PromptFilterConfig",
    "PromptFilterResourcesConfig",
    "RoutedExpertsArtifact",
    "ScheduleMode",
    "StabilityConfig",
    "StructuredOutputConfig",
    "SyncConfig",
    "VLLMConfig",
    "VLLMWeightConfig",
    "decode_routed_experts",
]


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
