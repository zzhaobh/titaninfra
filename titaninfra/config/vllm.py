"""Configuration for the narrow native-vLLM HTTP backend.

Validated with pydantic like the other RL configs, but exposing no vLLM types:
``policy_version`` is the trainer-side integer recorded on completions, while
``expected_weight_version`` is the optional server-side weight version label
verified against per-token ``weight_versions`` spans in generate responses.
"""

from __future__ import annotations

import json
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from titaninfra.config._base import ConfigModel
from titaninfra.config.repetition import RepetitionDetectionConfig

# The rollout sampler and trainer must use the same positive temperature.
# The trainer recomputes logprobs from temperature-scaled logits. Keep the
# shared default independent of model-specific generation_config.json files.
DEFAULT_ROLLOUT_TEMPERATURE = 0.5
# vLLM 0.35 SamplingParams raises smaller positive values to 1e-2 and
# rejects values above 2. A trainer scoring the original value would drift.
MIN_ROLLOUT_TEMPERATURE = 0.01
MAX_ROLLOUT_TEMPERATURE = 2.0

_ALLOWED_SCHEMES = ("http", "https")
_DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_SERVER_MAX_MODEL_LEN = 2048
"""Context used by the built-in server launcher when the recipe leaves it unset."""


class StructuredOutputConfig(ConfigModel):
    """One evaluation-only constraint on the behavior policy.

    Decoding truncates support to S(h) and renormalizes: b_G = 1[a in S(h)] * q / Z.
    An unmasked target need not be absolutely continuous with respect to b_G;
    TIS, PPO clipping and R3 cannot recover missing support. RL training requires
    trainer replay of the same grammar mask and masked logsumexp normalization.
    """

    model_config = ConfigDict(frozen=True)

    json_schema: dict[str, Any] | str | None = None
    regex: str | None = None
    choice: tuple[str, ...] | None = None
    grammar: str | None = None
    disable_any_whitespace: bool = Field(default=False, strict=True)
    disable_additional_properties: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def _validate_constraint(self) -> StructuredOutputConfig:
        constraints = (self.json_schema, self.regex, self.choice, self.grammar)
        if sum(value is not None for value in constraints) != 1:
            raise ValueError("set exactly one of json_schema, regex, choice or grammar")
        if any(isinstance(value, str) and not value for value in constraints):
            raise ValueError("constraint strings must be non-empty")
        if self.choice is not None and (not self.choice or not all(self.choice)):
            raise ValueError("choice requires one or more non-empty strings")
        if isinstance(self.json_schema, dict):
            try:
                json.dumps(self.json_schema, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("json_schema must be JSON serializable with finite numbers") from exc
        return self

    def to_sampling_param(self) -> dict[str, Any]:
        """Build the minimal vLLM StructuredOutputsParams wire object."""
        if self.json_schema is not None:
            params: dict[str, Any] = {"json": self.json_schema}
        elif self.regex is not None:
            params = {"regex": self.regex}
        elif self.choice is not None:
            params = {"choice": list(self.choice)}
        else:
            params = {"grammar": self.grammar}
        if self.disable_any_whitespace:
            params["disable_any_whitespace"] = True
        if self.disable_additional_properties:
            params["disable_additional_properties"] = True
        return params


class SpeculativeDecodingConfig(ConfigModel):
    """Opt into speculation independently of prediction-head or draft training.

    A static Mini draft comes from the verified factory snapshot even when a
    separate draft trains. Online publication requires an updating decoder
    and full target verification. Omit this request to disable speculation.
    """

    model_config = ConfigDict(frozen=True)

    source: Literal["static", "online"] = "static"
    method: Literal["mtp", "dspark"] | None = Field(default=None, exclude_if=lambda value: value is None)
    verify_cap: int | None = Field(default=None, strict=True, ge=1, le=7, exclude_if=lambda value: value is None)
    joint_verification: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    warm_target_pair_sha256: str | None = Field(
        default=None,
        strict=True,
        pattern=r"^[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def _require_online_publication(self) -> SpeculativeDecodingConfig:
        if self.source != "online" and (self.joint_verification or self.warm_target_pair_sha256 is not None):
            raise ValueError("joint_verification and warm_target_pair_sha256 require source='online'")
        return self


_LEGACY_SPECULATIVE_FIELDS = (
    "inkling2_dspark",
    "inkling2_dspark_verify_cap",
    "inkling2_joint_verification",
    "inkling2_warm_target_pair_sha256",
)


class _GeneratorSettings(ConfigModel):
    """Narrow client configuration for native vLLM 0.35.0 scale-out servers.

    ``structured_outputs`` is for controlled standalone evaluation and experiments
    only. RLConfig rejects it for production training until grammar replay exists.
    """

    model_config = ConfigDict(frozen=True)

    repetition_detection: RepetitionDetectionConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    base_url: str
    """Root URL of the generate server, e.g. ``http://127.0.0.1:8000``."""

    request_timeout_seconds: float | None = Field(default=_DEFAULT_HTTP_TIMEOUT_SECONDS, gt=0, allow_inf_nan=False)
    """Per-request HTTP timeout; ``None`` disables the socket deadline.

    A rollout is bounded by its token budget, not by wall-clock time: a
    thinking model can spend thousands of tokens on one request, so the
    default deadline is only a safety for non-rollout callers. Rollout
    recipes set it to ``None`` and let ``max_response_tokens`` bound the
    generation.
    """

    weight_request_timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    """Timeout for the weight-management endpoints (checksum / compare / reset).

    ``None`` reuses the control timeout. A full-model checksum walks
    every parameter tensor, so it takes far longer than a generation request;
    the default generation timeout aborts a healthy server mid-checksum and
    surfaces as an opaque ``VLLMTransportError: ... timed out``.
    """

    @property
    def control_timeout_seconds(self) -> float:
        """Keep control RPCs bounded when a token-limited rollout disables its socket deadline."""
        return self.request_timeout_seconds or self.weight_request_timeout_seconds or _DEFAULT_HTTP_TIMEOUT_SECONDS

    @property
    def abort_timeout_seconds(self) -> float:
        """Never inherit a multi-minute checksum budget for aborting an unbounded generation."""
        return self.request_timeout_seconds or min(self.control_timeout_seconds, _DEFAULT_HTTP_TIMEOUT_SECONDS)

    max_tokens: int = Field(
        default=256,
        strict=True,
        ge=1,
        description=(
            "Default generated-token limit per request, sent as sampling_params.max_tokens. "
            "Requires a positive integer. The caller may override it per request. Prompt plus output "
            "must fit the actual server context. RL recipes derive this budget from max_response_tokens."
        ),
    )
    max_model_len: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        description=(
            "Server context capacity in tokens, including prompt and response. "
            "A positive integer is forwarded as --max-model-len by the built-in launcher. "
            f"None uses {DEFAULT_SERVER_MAX_MODEL_LEN} tokens in that launcher and leaves the context "
            "of an externally managed server untouched. The model and server determine the practical upper bound."
        ),
    )
    max_num_seqs: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        description=(
            "Maximum sequence slots per vLLM replica, as a positive integer. None derives the limit "
            "by rounding total rollout concurrency divided by replica count up in the built-in launcher. "
            "An explicit value is sent as --max-num-seqs and is bounded in practice by the server's memory budget."
        ),
    )
    max_num_batched_tokens: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        description=(
            "Token budget for prefill and decode combined in one engine iteration, as a positive integer. "
            "None retains vLLM's server default. An explicit value is forwarded as --max-num-batched-tokens "
            "and must cover the effective sequence-slot limit in a managed RL server. "
            "This budget controls scheduling work and is separate from context capacity."
        ),
    )
    enforce_eager: bool = Field(
        default=True,
        strict=True,
        description=(
            "Force eager execution when true (the default). False permits the vLLM build's normal "
            "compilation and CUDA graph capture. CUDA graph sleep offload requires false."
        ),
    )
    enable_flashinfer_autotune: bool | None = Field(
        default=None,
        strict=True,
        exclude_if=lambda value: value is None,
        description=(
            "Benchmark FlashInfer kernels during managed vLLM warmup on supported devices. "
            "None leaves the engine's optimization level in control. False skips the search, "
            "which can change steady-state throughput and numerical results."
        ),
    )
    async_scheduling: bool = Field(
        default=False,
        strict=True,
        description=(
            "Overlap scheduler work and GPU execution where the engine supports it. "
            "Defaults to false. The built-in launcher passes the chosen state explicitly and bypasses vLLM auto mode."
        ),
    )
    image_inputs: bool = Field(
        default=False,
        strict=True,
        description="Enable native vLLM image content parts for a supported renderer and model. Defaults to false.",
    )
    enable_prefix_caching: bool = Field(
        default=False,
        strict=True,
        description=(
            "Reuse matching prompt KV within the same policy. Standalone clients default to false. "
            "RLConfig enables this for routed-expert replay when omitted. Explicit false conflicts with R3. "
            "Managed RL invalidates the cache at a weight commit."
        ),
    )

    speculative: SpeculativeDecodingConfig | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Opt into a verified vLLM draft. Omission keeps ordinary target-only decoding.",
    )

    inkling2_dspark: Literal["factory", "online"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Use seven greedy Mini DSpark proposals and standard target rejection. None disables speculation. "
            "'factory' keeps the original BF16 draft. 'online' verifies the trained BF16 draft at each "
            "policy commit and can start with a pinned SFT draft. Requires eager synchronous scheduling, "
            "prefix caching and level-1 sleep. Online mode also requires RLConfig.mtp and full target checksums."
        ),
    )

    inkling2_single_decode_split: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: not value,
        description=(
            "Experimental vLLM 0.35.0 SM90 BF16 Mini target attention. Force positive decode split counts to one "
            "on all 24 target layers, preserving the native prefill and fallback plan. Requires eager synchronous "
            "TP1 with R3 and level-1 sleep. Apply to both baseline and speculative arms. Changing the reduction "
            "path can change logprobs, routes and generation, and may cost throughput. False keeps vLLM defaults."
        ),
    )

    inkling2_dspark_verify_cap: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=7,
        exclude_if=lambda value: value is None,
        description=(
            "Maximum draft tokens to verify per request across all replica batch sizes (1 to 7). "
            "None keeps vLLM's native seven-token schedule. Requires factory or online Mini DSpark. "
            "Reducing this may improve target score and routing parity at the cost of decode throughput. "
            "The draft architecture, seven training depths and standard rejection sampler are unchanged."
        ),
    )

    inkling2_joint_verification: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: not value,
        description=(
            "True runs one complete target checksum scan and the draft install on the same paused TP1 worker. "
            "This also covers SFT startup, where the worker verifies the independently pinned target pair before "
            "writing any draft parameters. The controller verifies the full returned inventory and all replica "
            "receipts. False (default) keeps the independent second scan. Only available for online DSpark "
            "with full checksums. Pinned mode overlaps copying and hashing with two 1–64 MiB host buffers "
            "per worker (16 MiB each by default)."
        ),
    )

    inkling2_warm_target_pair_sha256: str | None = Field(
        default=None,
        strict=True,
        pattern=r"^[0-9a-f]{64}$",
        exclude_if=lambda value: value is None,
        description=(
            "Independently calibrated SHA-256 binding the full converted HF snapshot and the complete "
            "vLLM born target checksum inventory. Required for online Mini DSpark with an SFT warm start."
        ),
    )

    temperature: float = Field(default=DEFAULT_ROLLOUT_TEMPERATURE, gt=0, allow_inf_nan=False)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    top_k: int = Field(default=0, strict=True, ge=0)
    """Training requires positive temperature. ``top_k=0`` disables top-k filtering."""

    structured_outputs: StructuredOutputConfig | None = None

    seed: int | None = Field(default=None, strict=True, ge=0)
    """Per-request sampling seed, controlled by the recipe's rollout seed.

    When set, the generate client derives a stable per-request seed from the
    request id mixed with this value, so one request id always reproduces the
    same sampling stream while distinct sibling request ids (rollout group
    members) diverge. ``None`` (the default) omits ``sampling_params.seed``
    from the wire entirely and leaves seeding to the server.
    """

    policy_version: int = Field(default=0, strict=True, ge=0)
    """Trainer-side version stamped on produced ``Completion`` records."""

    expected_weight_version: str | None = Field(default=None, min_length=1)
    """Server-side weight version every sampled token must carry, or ``None``.

    When set, generate responses must carry contiguous ``weight_versions``
    spans covering all output tokens and matching this label; any mismatch,
    gap or absence raises ``VLLMVersionMismatchError`` (generation with
    mismatched weights is forbidden, never silently accepted).

    Version discipline (confirmed against the real server's ``/weight_info``,
    which returns ``{'weight_version': 'default'}`` for a fresh engine): a new
    server starts at ``'default'``, paired with ``policy_version=0``; after
    swapping in trainer version ``N`` call ``finish_update(str(N))`` and
    rebuild the generate client with ``expected_weight_version=str(N)`` and
    ``policy_version=N``.
    """

    cache_salt: str | None = Field(default=None, min_length=1, max_length=1024)
    """Optional prefix-cache salt forwarded as ``GenerateRequest.cache_salt``."""

    inkling2_r3_cache_isolation: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: not value,
        description=(
            "Use a fresh cache salt per native single-turn Inkling-2-Mini R3 request and require a zero "
            "cached-token receipt. Prefix caching remains enabled for routed-expert capture."
        ),
    )

    stop_token_ids: tuple[int, ...] = ()
    """Extra stop token ids merged into ``sampling_params.stop_token_ids``.

    Needed when the server generation_config only lists EOS but the chat
    template ends turns with another token (Kimi: EOS=163585 vs
    <|im_end|>=163586). Sent on the wire only when non-empty.
    """

    @model_validator(mode="after")
    def _validate_explicit_capacity(self) -> _GeneratorSettings:
        if self.max_num_seqs is not None:
            self.check_token_budget(self.max_num_seqs)
        return self

    def check_token_budget(self, slots: int) -> None:
        """Each active sequence needs at least one token in the engine iteration."""
        if self.max_num_batched_tokens is not None and self.max_num_batched_tokens < slots:
            raise ValueError(
                f"generator.max_num_batched_tokens={self.max_num_batched_tokens} must cover "
                f"the effective per-replica generator.max_num_seqs={slots}"
            )

    @model_validator(mode="after")
    def _resolve_speculation(self) -> _GeneratorSettings:
        """Bind the sole qualified worker path before placement and publication checks."""
        if "speculative" in self.model_fields_set:
            conflicts = self.model_fields_set.intersection(_LEGACY_SPECULATIVE_FIELDS)
            if conflicts:
                raise ValueError(f"generator.speculative conflicts with legacy fields {sorted(conflicts)}")
        request = self.speculative
        if request is None:
            return self
        if request.method == "mtp":
            raise ValueError("generator.speculative method='mtp' has no verified vLLM worker")
        # RLConfig still verifies the Mini layout, R3 and the update contract.
        # These mirrors must never become independent inputs on a validated edit.
        object.__setattr__(self, "inkling2_dspark", "factory" if request.source == "static" else "online")
        object.__setattr__(self, "inkling2_dspark_verify_cap", request.verify_cap)
        object.__setattr__(self, "inkling2_joint_verification", request.joint_verification)
        object.__setattr__(self, "inkling2_warm_target_pair_sha256", request.warm_target_pair_sha256)
        return self

    def legacy_speculative_fields(self) -> dict[str, Any]:
        """Project active worker settings for fingerprints written before typed requests."""
        return {
            name: value
            for name in _LEGACY_SPECULATIVE_FIELDS
            if (value := getattr(self, name)) is not None and value is not False
        }

    @model_serializer(mode="wrap")
    def _serialize_generator(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        data = handler(self)
        # The compile cache explicitly projects only worker settings by their
        # original names. Full manifests retain exactly one request.
        if self.speculative is not None and (info.include is None or "speculative" in info.include):
            for name in _LEGACY_SPECULATIVE_FIELDS:
                data.pop(name, None)
        return data

    @model_validator(mode="after")
    def _validate_r3_cache_isolation(self):
        if self.inkling2_r3_cache_isolation and (
            not self.enable_prefix_caching or self.cache_salt is not None
        ):
            raise ValueError(
                "generator.inkling2_r3_cache_isolation=True requires generator.enable_prefix_caching=True "
                "and generator.cache_salt=None"
            )
        return self

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        candidate = value.strip().rstrip("/")
        try:
            parts = urlsplit(candidate)
        except ValueError as exc:
            raise ValueError(f"base_url is not a valid URL: {exc}") from exc
        if parts.scheme not in _ALLOWED_SCHEMES:
            raise ValueError(
                f"base_url must use http:// or https://, got {value!r}"
            )
        if not parts.hostname:
            raise ValueError(f"base_url has no host: {value!r}")
        try:
            port = parts.port
        except ValueError as exc:
            raise ValueError(f"base_url has an invalid port: {value!r}") from exc
        if port == 0:
            raise ValueError("base_url requires a port between 1 and 65535 when specified")
        return candidate

    @field_validator("stop_token_ids", mode="before")
    @classmethod
    def _validate_stop_token_ids(cls, value: Any) -> tuple[int, ...]:
        # mode="before": pydantic's lax coercion would silently turn numeric
        # strings into ints; token ids must be actual integers.
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise ValueError(
                f"stop_token_ids must be a sequence of integers, got {value!r}"
            )
        if any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in value):
            raise ValueError(
                f"stop_token_ids must contain non-negative integers only, got {value!r}"
            )
        return tuple(value)


class RLGeneratorConfig(_GeneratorSettings):
    """Rollout sampling and server settings. The RL resource placement owns GPU budgets and sleep."""


class VLLMConfig(_GeneratorSettings):
    """Standalone vLLM client or the resolved settings of one RL serving replica."""

    gpu_memory_utilization: float = Field(
        default=0.85,
        gt=0,
        lt=1,
        allow_inf_nan=False,
        description=(
            "Target fraction of GPU memory for an exclusive vLLM replica, strictly between 0 and 1. "
            "Defaults to 0.85. vLLM budgets model and runtime memory before allocating KV cache. "
            "In RL, the GPU placement selects the budget for each replica."
        ),
    )
    enable_sleep_mode: bool = Field(
        default=False,
        strict=True,
        description=(
            "Enable native vLLM sleep and wake support. Defaults to false. "
            "Co-located sleep scheduling and sleep_mode_offload_cudagraph require it."
        ),
    )
    sleep_level: Literal[1, 2] = Field(
        default=1,
        description=(
            "Native sleep level, either integer 1 or 2. Level 1 (default) backs up weights to host memory "
            "and discards the KV cache. Level 2 discards model weights as well and requires a complete reload. "
            "Co-located level 2 is experimental and requires Mini factory DSpark with explicit retention "
            "of visual.* and draft.* and complete dense target verification."
        ),
    )
    sleep_preserve_parameter_names: list[str] = Field(
        default_factory=list,
        description=(
            "Parameter-name globs excluded from the server's mandatory resend set. Defaults to an empty list. "
            "List frozen inference weights, such as a vision tower, when the trainer sends only trainable weights."
        ),
    )
    sleep_mode_offload_cudagraph: bool = Field(
        default=False,
        strict=True,
        description=(
            "Back up CUDA graph memory in host memory during sleep and restore it on wake. "
            "Defaults to false. Requires enable_sleep_mode=true and enforce_eager=false. "
            "Trades lower sleeping GPU residency for host memory and wake-copy time."
        ),
    )

    @model_validator(mode="after")
    def _validate_cudagraph_sleep_offload(self):
        if self.sleep_mode_offload_cudagraph:
            if not self.enable_sleep_mode:
                raise ValueError(
                    "sleep_mode_offload_cudagraph requires enable_sleep_mode=True"
                )
            if self.enforce_eager:
                raise ValueError(
                    "sleep_mode_offload_cudagraph requires CUDA graphs (enforce_eager=False)"
                )
        return self

    @property
    def factory_sleep_retention(self) -> bool:
        """The two scopes omitted from Mini's dense target update."""
        return (
            self.sleep_level == 2 and self.inkling2_dspark == "factory"
            and self.sleep_preserve_parameter_names == ["visual.*", "draft.*"]
        )

    @model_validator(mode="after")
    def _validate_factory_dspark(self):
        if self.inkling2_dspark_verify_cap is not None and self.inkling2_dspark is None:
            raise ValueError("generator.inkling2_dspark_verify_cap requires Mini DSpark")
        if self.inkling2_joint_verification and self.inkling2_dspark != "online":
            raise ValueError("generator.inkling2_joint_verification requires online DSpark")
        if self.inkling2_warm_target_pair_sha256 is not None and self.inkling2_dspark != "online":
            raise ValueError("generator.inkling2_warm_target_pair_sha256 requires online DSpark")
        if (self.inkling2_dspark is not None or self.inkling2_single_decode_split) and (
            not self.enforce_eager
            or self.async_scheduling
            or not self.enable_prefix_caching
            or not self.enable_sleep_mode
            or (self.sleep_level != 1 and not self.factory_sleep_retention)
        ):
            raise ValueError(
                f"generator.{'inkling2_dspark' if self.inkling2_dspark else 'inkling2_single_decode_split'} "
                "requires eager execution, synchronous vLLM scheduling, "
                "prefix caching and level-1 sleep or factory level-2 retention of visual.* and draft.*"
            )
        return self

    @field_validator("sleep_level", mode="before")
    @classmethod
    def _validate_sleep_level(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value not in (1, 2):
            raise ValueError(f"sleep_level must be integer 1 or 2, got {value!r}")
        return value

    @field_validator("gpu_memory_utilization", mode="before")
    @classmethod
    def _reject_bool_for_memory_fraction(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"gpu_memory_utilization must be a number, got {value!r}")
        return value
