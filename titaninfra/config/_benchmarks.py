"""Private validation and measurement settings for the Mini and RL benchmarks."""

from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from titaninfra.config._base import ConfigModel

REPLICAS = 8
UPDATES = 8
CHECKPOINT_INTERVALS = (4, 8)
ChecksumMode = Literal["stock", "pinned"]
_DEFAULT_INDEX = 3
_DEFAULT_TOKENS = 960

# Slot 2 is reserved for the length control in each eight-sibling group.
_VISION_R3_SLOTS = (0, 1, 3, 4, 5, 6, 7)


class BenchmarkConfig(ConfigModel):
    model_config = ConfigDict(frozen=True)

    per_card: int = Field(strict=True, ge=1, description="vLLM sequence slots and outstanding client requests per GPU.")
    cuda_graphs: bool = Field(
        default=False,
        strict=True,
        description="Capture full uniform-decode CUDA graphs without torch.compile. Defaults to eager.",
    )
    dspark: bool = Field(
        default=False,
        strict=True,
        description="Use the original fixed-width Inkling Mini DSpark head with eager BF16 target and R3.",
    )
    single_decode_split: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: not value,
        description=(
            "Use one positive split on every Mini target attention layer. Eager vLLM 0.35.0 on SM90 only. "
            "Hold fixed across greedy off, factory and trained arms. Requires per-worker counter evidence."
        ),
    )
    dspark_verify_cap: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=7,
        exclude_if=lambda value: value is None,
        description="Optional greedy DSpark verification cap per draft. Still propose up to seven tokens.",
    )
    greedy_target: bool = Field(
        default=False, strict=True, description="Benchmark-only temperature-zero target with one sequence per GPU."
    )
    prompts: int = Field(
        default_factory=lambda data: 16 if data["greedy_target"] else 64,
        strict=True,
        ge=REPLICAS,
        le=512,
        description="Source-ordered prompts. Sampled benchmarks use 33–512.",
    )
    max_num_batched_tokens: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        description="Optional vLLM per-iteration token budget. None retains its default.",
    )
    gpu_memory_utilization: float = Field(
        default=0.85,
        strict=True,
        gt=0,
        lt=1,
        allow_inf_nan=False,
        description="Common GPU memory fraction for standalone replicas.",
    )
    scrape_interval: float = Field(
        default=1.0,
        strict=True,
        ge=0.1,
        allow_inf_nan=False,
        description="Per-replica metric scrape period in seconds.",
    )
    base_port: int = Field(
        default=18091, strict=True, ge=1, le=65528, description="First of eight local vLLM HTTP ports."
    )

    @model_validator(mode="after")
    def validate_arm(self):
        if self.dspark_verify_cap is not None and not (self.dspark and self.greedy_target):
            raise ValueError(
                f"dspark_verify_cap={self.dspark_verify_cap} requires --dspark and --greedy-target "
                f"(got dspark={self.dspark}, greedy_target={self.greedy_target})"
            )
        if self.single_decode_split and self.cuda_graphs:
            raise ValueError("single_decode_split requires eager execution with cuda_graphs=False")
        if self.dspark and self.cuda_graphs:
            raise ValueError("Validate DSpark with the eager target by setting cuda_graphs=False when dspark=True")
        if self.greedy_target:
            if self.per_card != 1 or self.prompts not in (REPLICAS, 2 * REPLICAS) or self.cuda_graphs:
                raise ValueError(
                    "greedy_target requires eager execution, per_card=1 and 8 or 16 prompts "
                    f"(got cuda_graphs={self.cuda_graphs}, per_card={self.per_card}, prompts={self.prompts})"
                )
        elif self.per_card not in (8, 16) or self.prompts < 33:
            raise ValueError(
                "sampled arms require per_card=8 or 16 and at least 33 prompts "
                f"(got greedy_target={self.greedy_target}, per_card={self.per_card}, prompts={self.prompts})"
            )
        if self.max_num_batched_tokens is not None and self.max_num_batched_tokens < self.per_card:
            raise ValueError(
                f"max_num_batched_tokens must cover per-card sequence slots "
                f"(got max_num_batched_tokens={self.max_num_batched_tokens}, per_card={self.per_card})"
            )
        return self


class ExperimentControls(ConfigModel):
    model_config = ConfigDict(frozen=True, strict=True)

    # Every arm uses the same save and verification schedule. A final-only
    # comparison gives up the intermediate recovery point in all four runs.
    checkpoint_interval: int = Field(
        default=4,
        description=(
            "Save every 4 or 8 effective updates. At 4, save versions 4 and 8. At 8, save only version 8 "
            "and restart an interrupted trial from its initial state."
        ),
        json_schema_extra={"enum": list(CHECKPOINT_INTERVALS)},
    )
    factory_draft: bool = Field(
        default=False,
        description=(
            "Use the same verified static factory DSpark on every rollout worker in all four trials. "
            "False uses target-only generation. Both modes leave the private optimizer disabled."
        ),
    )

    isolate_r3_cache: bool = Field(
        default=False,
        exclude_if=lambda value: not value,
        description=(
            "Isolate every R3 request with a fresh vLLM cache salt in all four trials. Require zero native "
            "prefix hits per request. This retains prefix caching for R3 and gives up shared prefill reuse."
        ),
    )
    full_checksum_mode: ChecksumMode = Field(
        default="stock",
        exclude_if=lambda value: value == "stock",
        description=(
            "Use stock vLLM or pinned host staging for the same complete per-replica SHA-256 readback "
            "in all four trials. The global rollout capacity remains the only arm-specific setting."
        ),
    )

    @field_validator("checkpoint_interval")
    @classmethod
    def _allowed_interval(cls, interval: int) -> int:
        if interval not in CHECKPOINT_INTERVALS:
            raise ValueError("checkpoint_interval must be 4 or 8")
        return interval

    @property
    def checkpoint_versions(self) -> tuple[int, ...]:
        return tuple(range(self.checkpoint_interval, UPDATES + 1, self.checkpoint_interval))


class TraceConfig(ConfigModel):
    """Single-request native vLLM diagnostic. No change to serving defaults."""

    model_config = ConfigDict(strict=True, frozen=True)

    index: int = Field(default=_DEFAULT_INDEX, ge=0, description="Zero-based archived greedy request index.")
    tokens: int = Field(
        default=_DEFAULT_TOKENS, ge=2, lt=8192, description="Forced tokens before EOS. Prompt plus trace must fit 8192."
    )
    page_size: int = Field(
        default=64,
        description="Requested KV page size in tokens (16, 32, 64 or 128). Record the resolved block separately.",
    )
    enable_cumem_allocator: bool = Field(
        default=False, description="Use vLLM CuMem for model weights without enabling sleep. Default uses PyTorch."
    )

    single_decode_split: bool = Field(
        default=False, description="Diagnostic only. Force positive target decode split counts to one."
    )

    @field_validator("page_size")
    @classmethod
    def _supported_page_size(cls, size: int) -> int:
        if size not in (16, 32, 64, 128):
            raise ValueError("Use a KV page size of 16, 32, 64 or 128")
        return size


class VisionR3Capacity(ConfigModel):
    """Bound concurrent groups in the private vision route-replay probe."""

    model_config = ConfigDict(strict=True, frozen=True)

    groups_per_replica: Literal[1, 2, 4] = Field(
        default=1, description="Concurrent complete sibling groups in each frozen replica window."
    )
    max_num_seqs: Literal[8, 16, 32] = Field(
        default=8, description="vLLM sequence capacity with eight slots per active sibling group."
    )
    max_num_batched_tokens: Literal[4096, 8192, 16384] = Field(
        default=4096, description="vLLM per-iteration prefill/decode token budget."
    )

    @field_validator("groups_per_replica", "max_num_seqs", "max_num_batched_tokens", mode="before")
    @classmethod
    def integer_limits(cls, value):
        if type(value) is not int:
            raise ValueError("vision R3 capacity must be configured with integer values")
        return value

    @model_validator(mode="after")
    def enough_sequences(self):
        required = (len(_VISION_R3_SLOTS) + 1) * self.groups_per_replica
        if self.max_num_seqs < required:
            raise ValueError(
                "sequence capacity must cover all eight slots in every concurrent sibling group "
                f"(groups_per_replica={self.groups_per_replica} requires max_num_seqs>={required}, "
                f"got {self.max_num_seqs})"
            )
        return self


class PrecisionThresholds(ConfigModel):
    """Absolute logprob errors are nonnegative; fractions lie in [0, 1]."""

    model_config = ConfigDict(strict=True, frozen=True)

    mae: float = Field(ge=0)
    over_0_1_fraction: float = Field(ge=0, le=1)
    max_abs: float = Field(ge=0)
    outside_clip_fraction: float = Field(ge=0, le=1)


class StatisticalThresholds(ConfigModel):
    """Unclipped policy mismatch thresholds for fresh, same-version comparisons."""

    model_config = ConfigDict(strict=True, frozen=True)

    mae: float = Field(ge=0)
    k3_kl: float = Field(ge=0)
    ess_fraction: float = Field(gt=0, le=1)
    outside_clip_fraction: float = Field(ge=0, le=1)


class ImageR3PrecisionConfig(ConfigModel):
    """Green allows controlled updates; yellow allows diagnostics only."""

    model_config = ConfigDict(strict=True, frozen=True)

    # Keep the old constructor and archived profiles reproducible. The checked-in
    # JSON selects the statistical profile explicitly for new controlled runs.
    green: StatisticalThresholds | PrecisionThresholds = PrecisionThresholds(
        mae=0.01, over_0_1_fraction=0.02, max_abs=0.2, outside_clip_fraction=0.001
    )
    yellow: StatisticalThresholds | PrecisionThresholds = PrecisionThresholds(
        mae=0.03, over_0_1_fraction=0.05, max_abs=0.5, outside_clip_fraction=0.01
    )

    @model_validator(mode="after")
    def ordered_limits(self):
        if type(self.green) is not type(self.yellow):
            raise ValueError(
                "both grades must use the same precision profile "
                f"(got green={type(self.green).__name__}, yellow={type(self.yellow).__name__})"
            )
        for name, limit in self.green.model_dump().items():
            warning_limit = getattr(self.yellow, name)
            if name == "ess_fraction":
                if limit < warning_limit:
                    raise ValueError(f"green.ess_fraction={limit} must be >= yellow.ess_fraction={warning_limit}")
            elif limit > warning_limit:
                raise ValueError(f"green.{name}={limit} must be <= yellow.{name}={warning_limit}")
        return self


class DecodeThroughputConfig(ConfigModel):
    model_config = ConfigDict(frozen=True)

    sustained_seconds: float = Field(
        default=15.0,
        strict=True,
        ge=0.001,
        allow_inf_nan=False,
        description="Minimum uninterrupted high-load span and width of a comparison window, in seconds.",
    )
    max_scrape_gap_seconds: float = Field(
        default=8.0,
        strict=True,
        gt=0,
        allow_inf_nan=False,
        description="Largest elapsed time allowed between adjacent fresh counter reads, in seconds.",
    )
    min_running_per_replica: int = Field(
        default=4,
        strict=True,
        ge=1,
        description="Minimum running requests at both ends of an interval for every replica being measured.",
    )
    min_waiting_per_replica: int = Field(
        default=1,
        strict=True,
        ge=1,
        description="Minimum waiting requests at both ends of an interval for a no-progress diagnostic.",
    )
    low_throughput_ratio: float = Field(
        default=0.5,
        strict=True,
        gt=0,
        lt=1,
        allow_inf_nan=False,
        description="Flag sustained positive decode throughput below this fraction of matched baseline p50.",
    )
    minimum_baseline_windows: int = Field(
        default=3,
        strict=True,
        ge=1,
        description="Minimum count of matched, positive-throughput reference windows for a low-rate diagnostic.",
    )
