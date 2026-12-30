"""RL numerical intent before worker, checkpoint or renderer binding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._decoder import rl_worker

if TYPE_CHECKING:
    from titaninfra.config import RLConfig


_MODEL_TEMPLATE_FAMILIES = {
    "deepseek_v3": "deepseek_v3",
    "deepseek_v4": "deepseek_v4",
    "qwen3_5": "qwen3_5",
    "qwen3": "qwen3",
    "kimi_k2_7": "kimi_vl",
    "inkling2_loop": "inkling2_loop",
    "kimi_vl": "kimi_vl",
}


def requires_worker_renderer(config: RLConfig) -> bool:
    """Keep the default placeholder readable for historical engine-only recipes.

    An explicit nondefault template always needs a matching adapter. Managed
    rollout actors check their real template even for the historical default.
    """
    expected = _MODEL_TEMPLATE_FAMILIES.get(config.model.family)
    return config.renderer.family != "kimi_vl" or expected not in (None, "qwen3") or rl_worker(config.model).qwen3_chat


def validate_renderer_family(model_family: str, selected: str) -> str:
    expected = _MODEL_TEMPLATE_FAMILIES.get(model_family)
    if expected is None:
        raise NotImplementedError(f"no pure-Python template mapping for model family {model_family!r}")
    if selected != expected:
        raise ValueError(
            f"renderer.family={selected!r} does not match model family {model_family!r}; expected {expected!r}"
        )
    return selected


def resolve_renderer_family(config: RLConfig) -> str:
    """Check a worker request separately from reading a historical recipe."""
    from .rl import _reject_unverified_rl_image_budget

    _reject_unverified_rl_image_budget(config.renderer)
    selected = validate_renderer_family(config.model.family, config.renderer.family)
    if selected == "qwen3" and (not rl_worker(config.model).qwen3_chat or config.generator.image_inputs):
        raise ValueError("Qwen3 chat requires text-only qwen3/0.6B")
    return selected


@dataclass(frozen=True, slots=True)
class ResolvedAttention:
    """Decoder intent shared by preflight and the two managed RL roles.

    vLLM dispatches per forward. A cached query can even execute a prefill
    kernel. Prefix sharing across requests is independent of the decode KV
    cache. No configured value below establishes which kernel ran.
    """

    trainer_backend: str
    attn_mask_type: str
    packed_trim_alignment: int | None
    native_qk_clip: bool
    muon_qk_clip_tau: float | None
    expert_replay: bool
    image_inputs: bool
    enable_prefix_caching: bool
    enforce_eager: bool
    inkling2_r3_cache_isolation: bool
    inkling2_single_decode_split: bool
    inkling2_dspark: str | None
    inkling2_dspark_verify_cap: int | None

    @property
    def pending(self) -> tuple[str, ...]:
        phases = ("trainer", "prefill", "cached_decode")
        return (*phases, "target_verification") if self.inkling2_dspark is not None else phases


def resolve_attention(config: RLConfig) -> ResolvedAttention:
    """Resolve the validated recipe before either role loads weights."""
    from .optimizer import MuonAdamWConfig

    model, generator, optimizer = config.model, config.generator, config.train.optimizer
    # The Mini decoder owns its relative score bias, sink LSE, recurrent
    # cache visits and local/full windows even with no component overrides.
    if model.family == "inkling2_loop" and model.attn_backend != "flex":
        raise ValueError("Inkling 2 RL requires model.attn_backend='flex'")
    # TorchTitan's Kimi QK-Clip consumes per-head attention maxima in its
    # optimizer hook. The separate Muon Q/K weight-norm option cannot supply them.
    native_qk_clip = model.family == "kimi_k2_7"
    if native_qk_clip and model.attn_backend != "flex":
        raise ValueError("Kimi QK-Clip requires model.attn_backend='flex' to retain per-head maxima")
    return ResolvedAttention(
        trainer_backend=model.attn_backend,
        attn_mask_type=model.attn_mask_type,
        packed_trim_alignment=config.packed_trim_alignment,
        native_qk_clip=native_qk_clip,
        muon_qk_clip_tau=optimizer.muon_qk_clip_tau if isinstance(optimizer, MuonAdamWConfig) else None,
        expert_replay=config.algorithm.expert_replay.enabled,
        image_inputs=generator.image_inputs,
        enable_prefix_caching=generator.enable_prefix_caching,
        enforce_eager=generator.enforce_eager,
        inkling2_r3_cache_isolation=generator.inkling2_r3_cache_isolation,
        inkling2_single_decode_split=generator.inkling2_single_decode_split,
        inkling2_dspark=generator.inkling2_dspark,
        inkling2_dspark_verify_cap=generator.inkling2_dspark_verify_cap,
    )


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
    attention: ResolvedAttention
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
    weight_export: str | None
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

    @property
    def mini_base(self) -> bool:
        """Only the screened Mini Base route permits Mini image inputs."""
        return self.model_name == "inkling2_loop/Mini" and self.attention.image_inputs

    @property
    def trainer_precision(self) -> dict[str, str]:
        """TorchTitan names master storage and forward parameter dtypes separately."""
        return {"dtype": self.master_dtype, "param_dtype": self.compute_dtype, "reduce_dtype": self.reduction_dtype}


def resolve_numerics(config: RLConfig) -> ResolvedNumerics:
    """Read a validated recipe without loading a model or importing either backend."""
    model, weights, rollout, generator = config.model, config.weights, config.rollout, config.generator
    overrides = tuple(choice.name for choice in model.kernels.overrides)
    mini = model.name == "inkling2_loop/Mini"
    # The managed launcher pins these paths. A packed Mini action snapshot
    # can also select BF16, but its vocabulary metadata is absent at preflight.
    pinned = (model.family == "qwen3" and overrides == ("fused_swiglu",)) or (
        mini and (generator.image_inputs or generator.inkling2_dspark is not None)
    )
    repetition = rollout.repetition_detection
    return ResolvedNumerics(
        model_name=model.name,
        kernel_overrides=overrides,
        attention=resolve_attention(config),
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
        weight_export=rl_worker(model).weight_export,
        transfer_backend=weights.backend,
        transfer_dtype=weights.transfer_dtype,
        match_inkling2_hf_export_dtypes=weights.match_inkling2_hf_export_dtypes,
        logprobs_mode=rollout.logprobs_mode,
        repetition_detection=tuple(repetition.sampling_params().items()) if repetition is not None else None,
        renderer_family=config.renderer.family,
        stop_token_ids=generator.stop_token_ids,
        **rollout.sampling_params(),
    )
