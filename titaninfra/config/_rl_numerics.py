"""RL numerical intent before worker, checkpoint or renderer binding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from titaninfra.config import RLConfig


@dataclass(frozen=True, slots=True)
class ResolvedNumerics:
    """Configured defaults and model rules, never observations or an admission decision.

    Forward dtypes describe the trainer's text decoder. None leaves the choice
    to the implementation. The managed generator's dtype is a launch argument
    only. FSDP preserves model-selected parameter dtypes independently of
    the default compute dtype. The HF export can also override the default
    transfer dtype per tensor.
    """

    model_name: str
    kernel_overrides: tuple[str, ...]
    master_dtype: str
    reduction_dtype: str
    compute_mode: str
    compute_dtype: str
    residual_dtype: str | None
    residual_add_dtype: str | None
    norm_accumulation_dtype: str | None
    logits_dtype: str | None
    logprob_dtype: str
    generator_dtype: str | None
    transfer_backend: str
    transfer_dtype: str
    match_inkling2_hf_export_dtypes: bool

    # Base seed and response budget precede request-specific derivation and limits.
    temperature: float
    top_p: float
    top_k: int
    max_tokens: int
    seed: int
    logprobs_mode: str
    repetition_detection: tuple[tuple[str, int], ...] | None
    renderer_family: str
    stop_token_ids: tuple[int, ...]
    pending: tuple[str, ...] = (
        "trainer_cast_points",
        "generator_cast_points",
        "preserved_parameter_dtypes",
        "transfer_tensor_dtypes",
        "sampling_processors",
        "sampling_support",
        "stop_rules",
    )


def resolve_numerics(config: RLConfig) -> ResolvedNumerics:
    """Read a validated recipe without loading a model or importing either backend."""
    model, weights, rollout, generator = config.model, config.weights, config.rollout, config.generator
    overrides = tuple(choice.name for choice in model.kernels.overrides)
    mini = model.name == "inkling2_loop/Mini"
    # The managed launcher pins these two paths. A packed Mini action snapshot
    # can also select BF16, but its vocabulary metadata is absent at preflight.
    pinned = (model.family == "qwen3" and overrides == ("fused_swiglu",)) or (
        mini and generator.inkling2_dspark is not None
    )
    repetition = rollout.repetition_detection
    return ResolvedNumerics(
        model_name=model.name,
        kernel_overrides=overrides,
        master_dtype=model.torchtitan_param_dtype(),
        reduction_dtype=model.torchtitan_reduce_dtype(),
        compute_mode=model.dtype,
        compute_dtype=model.torchtitan_dtype(),
        # Inkling2RMSNorm and the residual add return to the input dtype.
        # Inkling2LMHead promotes the projection before its softcap.
        residual_dtype=None,
        residual_add_dtype="float32" if mini else None,
        norm_accumulation_dtype="float32" if mini else None,
        logits_dtype="float32" if mini else None,
        logprob_dtype="float32",  # TorchTitan compute_logprobs, after temperature scaling.
        generator_dtype="bfloat16" if pinned else None,
        transfer_backend=weights.backend,
        transfer_dtype=weights.transfer_dtype,
        match_inkling2_hf_export_dtypes=weights.match_inkling2_hf_export_dtypes,
        logprobs_mode=rollout.logprobs_mode,
        repetition_detection=tuple(repetition.sampling_params().items()) if repetition is not None else None,
        renderer_family=config.renderer.family,
        stop_token_ids=generator.stop_token_ids,
        **rollout.sampling_params(),
    )
