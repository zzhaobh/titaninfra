"""Check the shared RL activation request and bind the direct training engine."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

from titaninfra.config import FusedSwiGLU, KernelConfig, ModelConfig, RLConfig, TrainConfig
from titaninfra.config._decoder import decoder_shape
from titaninfra.config._kernels import fused_swiglu_targets, validate_kernel_selection
from titaninfra.config._pipeline import validate_rl_mesh
from titaninfra.config.rl import _validate_rl_vision_training
from titaninfra.planning.kernel_overrides import resolve_kernel_overrides
from titaninfra.planning.mesh import Mesh
from titaninfra.planning.verification import verify_engine_mesh

if TYPE_CHECKING:
    from torchtitan.config.configurable import Configurable
    from torchtitan.training_engine import TrainingEngine


def requested_swiglu_depth(config: RLConfig) -> int:
    """Validate the same component and model for both roles before resolving either mesh."""
    model = config.model
    if not isinstance(model, ModelConfig) or type(model.kernels) is not KernelConfig:
        raise ValueError("Expected a validated model with typed kernel settings")
    choices = model.kernels.overrides
    if not choices:
        return 0
    if (
        not isinstance(config, RLConfig)
        or not isinstance(config.train, TrainConfig)
        or not config.train.receives_rollouts
    ):
        raise ValueError("RL kernel overrides require a rollout-bound trainer configuration")
    if len(choices) != 1 or type(choices[0]) is not FusedSwiGLU or choices[0].name != "fused_swiglu":
        raise ValueError("RL model.kernels requires one typed FusedSwiGLU request")
    validate_kernel_selection(model, config.train)
    _validate_rl_vision_training(model, config.train)
    if config.algorithm.expert_replay.enabled or config.generator.image_inputs or config.mtp is not None:
        raise ValueError("RL FusedSwiGLU requires dense text without expert replay, image inputs or MTP")
    if model.dtype != "bf16" or model.lora_rank is not None:
        raise ValueError("RL FusedSwiGLU requires BF16 dense projections without LoRA")
    if (model.tp, model.cp, model.pp, model.ep) != (1, 1, 1, 1):
        raise ValueError("RL FusedSwiGLU requires TP=CP=PP=EP=1")
    return len(fused_swiglu_targets(model))


def _trainer_mesh(config: RLConfig) -> Mesh | None:
    """Resolve automatic data sharding from the trainer allocation alone."""
    if not requested_swiglu_depth(config):
        return None
    return Mesh(**validate_rl_mesh(config))


def _check_dimensions(model: ModelConfig, spec: Configurable.Config) -> None:
    # Different dense flavors can have the same number of activation paths.
    shape = decoder_shape(model)
    if (
        shape is None
        or spec.dim != shape.dim
        or len(spec.layers) != shape.layers
        or any(layer.feed_forward.w13.out_features != shape.ffn for layer in spec.layers)
    ):
        raise ValueError(f"Unexpected RL projection dimensions for {model.name}")


def bind_trainer_kernels(config: RLConfig, model_spec: Configurable.Config) -> Configurable.Config:
    """Apply the common override once to the fully transformed trainer tree, before build."""
    mesh = _trainer_mesh(config)
    if mesh is None:
        return model_spec
    trainer_model = config.model.model_copy(update={"dp_shard": mesh.dp_shard}, deep=True)
    from titaninfra.kernels.overrides import apply_kernel_overrides

    bound = apply_kernel_overrides(trainer_model, model_spec)
    _check_dimensions(trainer_model, bound)
    return bound


def verify_trainer_kernels(
    config: RLConfig,
    engine: TrainingEngine,
    *,
    rank: int,
    before_restore: dict[str, object] | None = None,
) -> dict[str, object] | None:
    """Read the live trainer before and after weight loading, even with monitoring off."""
    prior = getattr(engine, "kernel_override_receipt", None)
    mesh = _trainer_mesh(config)
    if mesh is None:
        if prior is not None or before_restore is not None:
            raise ValueError("Unexpected trainer kernel receipt without model.kernels")
        return None

    verify_engine_mesh(mesh, engine.parallelism_context, rank=rank)
    _check_dimensions(config.model, engine.model_config)
    from titaninfra.engine.kernel_binding import observe_kernel_overrides

    observed = observe_kernel_overrides(engine, rank=rank)
    (resolution,) = resolve_kernel_overrides(config.model, rank=rank, receipt=observed)
    if resolution.status != "verified" or not resolution.observed:
        raise ValueError("Incomplete trainer kernel bindings")
    # Monarch assigns a single ordered CUDA mask to the whole trainer mesh.
    if resolution.observed[0].device != f"cuda:{rank}":
        raise ValueError(f"Expected trainer kernel bindings on cuda:{rank}")
    if (prior is not None and prior != observed) or (before_restore is not None and prior != before_restore):
        raise ValueError("RL kernel binding changed after checkpoint restore")
    # TitanInfraTrainingEngine.load_checkpoint checks this exact receipt itself.
    # Keep the engine's baseline independent of mutable monitoring output.
    if prior is None:
        engine.kernel_override_receipt = deepcopy(observed)
    return observed
