"""Bind the pure preflight decisions to the trainer and generator configurations."""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

from titaninfra.config._rl_numerics import ResolvedNumerics, resolve_numerics
from titaninfra.config.gpu import resolve_generator_slots

if TYPE_CHECKING:
    from titaninfra.config import RLConfig, RLGeneratorConfig, VLLMConfig


def resolve_generator_replica(config: RLConfig, index: int) -> VLLMConfig:
    """Derive one replica's client config from the recipe's base URL."""
    generator = config.generator_for_replica(index)
    parts = urlsplit(generator.base_url)
    if parts.port is None:
        raise ValueError(
            "generator.base_url must carry an explicit port for the runtime's "
            f"default server spec, got {generator.base_url!r}"
        )
    port = parts.port + index
    if port > 65535:
        raise ValueError(f"generator replica port {port} exceeds 65535")
    netloc = f"{parts.netloc.rsplit(':', 1)[0]}:{port}"
    base_url = urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    resources = config.resources
    max_num_seqs = resolve_generator_slots(resources, generator, replicas=resources.generator_gpus)
    return generator.model_copy(update={"base_url": base_url, "max_num_seqs": max_num_seqs})


def verify_replica_fields(expected: VLLMConfig, replica: VLLMConfig) -> None:
    """Reject a different endpoint, serving budget or sampling point before startup."""
    if type(replica) is not type(expected):
        raise ValueError("Generator requires the resolved VLLMConfig")
    for name in type(expected).model_fields:
        original, actual = getattr(expected, name), getattr(replica, name)
        if type(actual) is not type(original) or actual != original:
            raise ValueError(f"Generator {name} differs from the resolved replica")


def verify_qwen3_worker(config: RLConfig) -> None:
    """Historical recipes are readable without an executable chat renderer."""
    if config.model.name != "qwen3/0.6B":
        return
    if config.renderer.family != "qwen3":
        raise ValueError("Qwen3-0.6B workers require the explicit qwen3 chat renderer")
    verify_generator_sampling(resolve_numerics(config), config.generator)


def trainer_precision(config: RLConfig) -> dict[str, str]:
    """TorchTitan names its master storage dtype and forward param_dtype separately."""
    settings = resolve_numerics(config)
    return {
        "dtype": settings.master_dtype,
        "param_dtype": settings.compute_dtype,
        "reduce_dtype": settings.reduction_dtype,
    }


def verify_generator_sampling(settings: ResolvedNumerics, replica: VLLMConfig | RLGeneratorConfig) -> None:
    """Compare base settings before per-request seed and length derivation."""
    # A replica-local grammar would change the support of the recorded actions.
    if replica.structured_outputs is not None:
        raise ValueError("Generator structured_outputs requires grammar-mask replay during RL training")
    for name in ("temperature", "top_p", "top_k", "max_tokens", "seed", "stop_token_ids"):
        expected = getattr(settings, name)
        actual = getattr(replica, name)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"Generator {name} differs from the RL recipe")
    repetition = replica.repetition_detection
    if (repetition.sampling_params() if repetition is not None else None) != (
        dict(settings.repetition_detection) if settings.repetition_detection is not None else None
    ):
        raise ValueError("Generator repetition_detection differs from the RL recipe")
