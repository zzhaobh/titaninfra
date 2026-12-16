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

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ALLOWED_SCHEMES = ("http", "https")
DEFAULT_SERVER_MAX_MODEL_LEN = 2048
"""Context used by the built-in server launcher when the recipe leaves it unset."""


class StructuredOutputConfig(BaseModel):
    """One evaluation-only constraint on the behavior policy.

    Decoding truncates support to S(h) and renormalizes: b_G = 1[a in S(h)] * q / Z.
    An unmasked target need not be absolutely continuous with respect to b_G;
    TIS, PPO clipping and R3 cannot recover missing support. RL training requires
    trainer replay of the same grammar mask and masked logsumexp normalization.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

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


class VLLMConfig(BaseModel):
    """Narrow client configuration for native vLLM 0.33.1 scale-out servers.

    ``structured_outputs`` is for controlled standalone evaluation and experiments
    only. RLConfig rejects it for production training until grammar replay exists.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str
    """Root URL of the generate server, e.g. ``http://127.0.0.1:8000``."""

    request_timeout_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    """Timeout for a single HTTP request, including the body read."""

    max_tokens: int = Field(default=256, ge=1)
    """Default per-request output token budget (``sampling_params.max_tokens``)."""

    max_model_len: int | None = Field(default=None, strict=True, ge=1)
    """vLLM server context length the recipe targets (prompt + response budget).

    ``None`` keeps standalone-client compatibility: the client sends no
    server-launch option. The built-in Monarch server launcher uses
    ``DEFAULT_SERVER_MAX_MODEL_LEN`` in that case, and root recipe validation
    checks the full prompt + response budget against the same effective value.
    An explicit value is forwarded to ``vllm serve --max-model-len``.
    """

    gpu_memory_utilization: float = Field(
        default=0.85, gt=0, lt=1, allow_inf_nan=False
    )
    """Fraction of GPU memory targeted by an exclusive vLLM replica."""

    enable_sleep_mode: bool = Field(default=False, strict=True)
    """Mount usable native sleep behavior; required for co-located scheduling."""

    sleep_level: Literal[1, 2] = 1
    """Level 1 restores the complete model from CPU before the NCCL update.

    Level 2 remains a standalone client option, but is forbidden for the current
    co-located recipe because its partial LM publish cannot restore frozen
    inference-only weights discarded by level 2.
    """

    sleep_mode_offload_cudagraph: bool = Field(default=False, strict=True)
    """Back up CUDA graph memory on the host during sleep and restore it on wake.

    Requires native sleep and CUDA graphs. This trades pinned host memory and
    wake-copy time for lower GPU residency while a co-located trainer runs.
    """

    max_num_seqs: int | None = Field(default=None, strict=True, ge=1)
    """Engine sequence slots per replica; None derives them from client concurrency."""

    max_num_batched_tokens: int | None = Field(default=None, strict=True, ge=1)
    """Per-iteration prefill/decode token budget; None keeps the server default."""

    enforce_eager: bool = Field(default=True, strict=True)
    """True keeps baseline eager; False enables normal server compile/graphs."""

    async_scheduling: bool = Field(default=False, strict=True)
    """True enables and False explicitly disables async CPU/GPU scheduling overlap.

    The server is never left at its auto default: on the pinned build an
    omitted option may enable async scheduling, which would make a configured
    False silently mean something different.
    """

    image_inputs: bool = Field(default=False, strict=True)
    """Enable Kimi-VL images through vLLM 0.33.1 native content_parts."""

    enable_prefix_caching: bool = Field(default=False, strict=True)
    """Reuse same-version prompt KV; every current commit still clears the cache."""

    temperature: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    top_k: int = Field(default=0, ge=0)
    """Sampling parameters; ``temperature=0`` is greedy, ``top_k=0`` disables."""

    structured_outputs: StructuredOutputConfig | None = None

    seed: int | None = Field(default=None, strict=True, ge=0)
    """Per-request sampling seed, controlled by the recipe's rollout seed.

    When set, the generate client derives a stable per-request seed from the
    request id mixed with this value, so one request id always reproduces the
    same sampling stream while distinct sibling request ids (rollout group
    members) diverge. ``None`` (the default) omits ``sampling_params.seed``
    from the wire entirely and leaves seeding to the server.
    """

    policy_version: int = Field(default=0, ge=0)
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

    stop_token_ids: tuple[int, ...] = ()
    """Extra stop token ids merged into ``sampling_params.stop_token_ids``.

    Needed when the server generation_config only lists EOS but the chat
    template ends turns with another token (Kimi: EOS=163585 vs
    <|im_end|>=163586). Sent on the wire only when non-empty.
    """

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
            _ = parts.port
        except ValueError as exc:
            raise ValueError(f"base_url has an invalid port: {value!r}") from exc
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
