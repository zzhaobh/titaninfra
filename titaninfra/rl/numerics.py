"""Bind the pure preflight decisions to the trainer and generator configurations."""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

from titaninfra.config._decoder import rl_worker
from titaninfra.config._rl_numerics import (
    ResolvedAttention,
    ResolvedNumerics,
    requires_worker_renderer,
    resolve_attention,
    resolve_numerics,
    resolve_renderer_family,
)
from titaninfra.config.gpu import resolve_generator_slots

if TYPE_CHECKING:
    from titaninfra.config import RLConfig, RLGeneratorConfig, VLLMConfig


def resolve_generator_replica(config: RLConfig, index: int) -> VLLMConfig:
    """Derive one replica's client config from the recipe's base URL."""
    generator = config.generator_for_replica(index)
    verify_generator_attention(resolve_attention(config), generator)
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


def verify_qwen3_worker(config: RLConfig, settings: ResolvedNumerics | None = None) -> None:
    """Historical recipes are readable without an executable chat renderer."""
    if not rl_worker(config.model).qwen3_chat:
        return
    if config.renderer.family != "qwen3":
        raise ValueError("Qwen3-0.6B workers require the explicit qwen3 chat renderer")
    resolve_renderer_family(config)
    verify_generator_sampling(settings or resolve_numerics(config), config.generator)


def verify_worker_numerics(config: RLConfig, replicas: tuple[VLLMConfig, ...] = ()) -> ResolvedNumerics:
    """Bind the recipe before setup, then check each actual publication target."""
    settings = resolve_numerics(config)
    if rl_worker(config.model).qwen3_chat:
        verify_qwen3_worker(config, settings)
    else:
        # Engine-only probes can inspect a historical recipe without constructing an actor.
        # Each actor still needs a verified template before rendering any prompt.
        if requires_worker_renderer(config):
            resolve_renderer_family(config)
        verify_generator_sampling(settings, config.generator)
    for replica in replicas:
        verify_generator_sampling(settings, replica)
    return settings


def trainer_precision(config: RLConfig) -> dict[str, str]:
    """TorchTitan names its master storage dtype and forward param_dtype separately."""
    return resolve_numerics(config).trainer_precision


def verify_generator_attention(attention: ResolvedAttention, replica: VLLMConfig | RLGeneratorConfig) -> None:
    """Check KV, image and speculative settings without pinning vLLM to the trainer's backend."""
    for name in (
        "image_inputs",
        "enable_prefix_caching",
        "enforce_eager",
        "inkling2_r3_cache_isolation",
        "inkling2_single_decode_split",
        "inkling2_dspark",
        "inkling2_dspark_verify_cap",
    ):
        expected, actual = getattr(attention, name), getattr(replica, name)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"Generator {name} differs from the RL recipe")


def verify_generator_sampling(settings: ResolvedNumerics, replica: VLLMConfig | RLGeneratorConfig) -> None:
    """Compare base settings before per-request seed and length derivation."""
    verify_generator_attention(settings.attention, replica)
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
