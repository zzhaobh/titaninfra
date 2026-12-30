"""Typed controls for block metrics, profiling and RL diagnostics."""

import re
from typing import Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from titaninfra.config._base import ConfigModel


class BlockMetricsConfig(ConfigModel):
    model_config = ConfigDict(frozen=True, strict=True)
    enabled: bool = False
    loss: bool = True
    token_counts: bool = True
    accuracy: Literal[False] = False
    entropy: Literal[False] = False

    @field_validator("accuracy", "entropy", mode="before")
    @classmethod
    def _unsupported_metrics(cls, value: object) -> object:
        if value is not False:
            raise ValueError("Block accuracy and entropy are unsupported. Leave both set to False.")
        return value


class RolloutParityConfig(ConfigModel):
    """Per-rank checks over a packed step. Report records native limits without gating finite differences."""

    model_config = ConfigDict(frozen=True, strict=True)

    mode: Literal["off", "native", "bitwise", "report"] = "off"
    max_ulp: float = Field(default=1073741824.0, ge=0)
    max_mean_abs_diff: float = Field(default=0.05, ge=0)
    abs_tolerance: float = Field(default=0.1, ge=0)
    max_exceed_fraction: float = Field(default=0.1, ge=0, le=1)


class MetricQueueConfig(ConfigModel):
    """Limits per RL scalar sink, including the payload currently being sent."""

    model_config = ConfigDict(frozen=True, strict=True)

    max_items: int = Field(default=64, ge=1, description="Maximum outstanding scalar batches per sink.")
    max_bytes: int = Field(default=1048576, ge=1, description="Maximum outstanding encoded payload bytes per sink.")
    timeout_seconds: float = Field(default=10.0, gt=0, description="Maximum admission or shutdown wait per sink.")


def parse_step_range(value: str) -> tuple[int, int]:
    """Parse an inclusive range of absolute, one-based update steps."""
    match = re.fullmatch(r"([1-9][0-9]*):([1-9][0-9]*)", value)
    if match is None:
        raise ValueError("expected an absolute step range FIRST:LAST with positive integers")
    first, last = map(int, match.groups())
    if last < first:
        raise ValueError("the last capture step must be at least the first")
    return first, last


class ProfilingConfig(ConfigModel):
    """Independent Kineto and CUDA allocator diagnostics, plus Grain Nsight capture."""

    model_config = ConfigDict(frozen=True, strict=True)

    kineto: bool = Field(
        default=False,
        description="Collect torch.profiler traces for debugging. Leave disabled in production.",
    )
    profile_freq: int = Field(
        default=100,
        ge=1,
        description="Steps per profiler cycle, including wait, warmup and active phases.",
    )
    profile_active: int = Field(
        default=2,
        ge=1,
        description=(
            "Consecutive steps to trace. Two steps can show the microbatch pipeline during gradient accumulation."
        ),
    )
    profile_warmup: int = Field(
        default=3,
        ge=0,
        description="Profiler warmup steps to exclude initial torch.compile work from traces.",
    )
    profile_skip_first: int = Field(
        default=5,
        ge=0,
        description="Initial steps to skip so traces exclude NCCL initialization and DeepEP all-to-all startup.",
    )
    profile_export_dir: str = Field(
        default="profile_traces",
        min_length=1,
        description="Trace output directory relative to dump_folder.",
    )
    memory_snapshot: bool = Field(
        default=False,
        description="Capture memory snapshots to diagnose out-of-memory failures. This generates substantial I/O.",
    )
    profile_with_stack: bool = Field(
        default=False,
        description="Record Python call stacks to locate bottlenecks. This can add about 20% overhead.",
    )
    profile_with_flops: bool = Field(
        default=True,
        description=(
            "Estimate floating-point operations for matrix multiplications and convolutions to measure kernel "
            "utilization."
        ),
    )
    nsys_range: str | None = Field(
        default=None, description="Inclusive Grain Nsight Systems capture range FIRST:LAST in one-based updates."
    )
    nsys_moe: bool = Field(default=False, description="Add MoE markers during Grain Nsight Systems capture.")

    @field_validator("nsys_range")
    @classmethod
    def _validate_range(cls, value: str | None) -> str | None:
        if value is not None:
            parse_step_range(value)
        return value

    @model_validator(mode="after")
    def _profile_cycle(self) -> Self:
        if self.kineto and self.profile_freq < self.profile_warmup + self.profile_active:
            raise ValueError(
                f"profile_freq={self.profile_freq} must cover profile_warmup={self.profile_warmup} "
                f"plus profile_active={self.profile_active} updates"
            )
        if self.kineto and self.nsys_range is not None:
            raise ValueError("kineto and nsys_range cannot capture the same run")
        return self


class RLDiagnosticsConfig(ConfigModel):
    """Optional RL probes and artifacts. Required sample and update records are independent."""

    model_config = ConfigDict(frozen=True, strict=True)

    block_metrics: bool = Field(default=False, description="Report per-block counts for RL updates.")
    metric_queue: MetricQueueConfig | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Opt in to ordered background RL scalar export. The local journal stays synchronous.",
    )
    record_rollouts: bool = Field(default=False, strict=True)
    rollout_parquet: bool = Field(default=False, strict=True)
    spec_decode_metrics: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda enabled: not enabled,
        description="Request DSpark acceptance counters for each recorded generation.",
    )
    rollout_lance: bool = Field(
        default=False, strict=True, exclude_if=lambda enabled: not enabled,
        description="Save replayable rollout turns, training masks and inline image payloads to a local Lance archive.",
    )
    rollout_lance_queue_size: int = Field(
        default=8, strict=True, ge=1, exclude_if=lambda size: size == 8,
        description="Maximum number of pending Lance draws. A full queue records a gap instead of blocking training.",
    )
    rollout_parquet_prompt_mode: Literal["full", "delta"] = "full"
    rollout_parquet_queue_size: int = Field(default=8, strict=True, ge=1)

    @property
    def needs_rollout_groups(self) -> bool:
        return self.record_rollouts or self.rollout_parquet or self.rollout_lance

    weight_ulp_sample_size: int = Field(default=1024, strict=True, ge=1)
    """Deterministic per-tensor sample budget for served-weight ULP metrics."""
    parity: RolloutParityConfig = Field(default_factory=RolloutParityConfig)
    inkling2_forward_probe: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda enabled: not enabled,
        description=(
            "Optional deterministic Mini GRPO + MTP diagnostic, off by default. For the first microbatch "
            "of each update hash input and Flex mask tensors, first-layer R3 routes and scores, and up to "
            "128 hidden rows per stage through layer 4. Uses pinned host copies and stream synchronization. "
            "Sampled hidden digests locate divergence but cannot establish full-tensor equality."
        ),
    )
    inkling2_router_probe: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda enabled: not enabled,
        description=(
            "Optional first-layer Mini MoE diagnostics. Requires inkling2_forward_probe. "
            "In the first microbatch of each update, copy complete layer-0 attention and router inputs, "
            "gate weights, logits and scores for hashing on the host. Compare valid rows and padding "
            "separately. Pinned host memory and copy time grow with the local packed token count."
        ),
    )
    inkling2_mix_probe: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda enabled: not enabled,
        description=(
            "Optional deterministic Mini layer-0 block-mix diagnostics. Requires inkling2_router_probe. "
            "Hash the first microbatch's full residual input, short convolution and mixture operands "
            "before the FFN norm. This adds pinned host copies proportional to tokens times hidden size. "
            "Use only for paired replay diagnosis. Leave false for throughput measurements."
        ),
    )
    inkling2_mtp_loss_probe: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda enabled: not enabled,
        description=(
            "Independently recompute DSpark cross entropy with chunked FP64 logsumexp for acceptance tests. "
            "Requires Mini RL draft training. Adds synchronization and two reductions per update. "
            "The normal mtp/loss curve is automatic and does not use this probe."
        ),
    )
    inkling2_muon_runtime_probe: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda enabled: not enabled,
        description=(
            "Record the effective Inductor deterministic option of the first matrix and batched expert "
            "Newton-Schulz calls per update in the Mini EP8 MTP replay comparison. No tensor copies."
        ),
    )
    inkling2_muon_expert_probe: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda enabled: not enabled,
        description=(
            "Optional layer-0 local W13/W2 Muon update stage digests for deterministic Mini GRPO with MTP, "
            "R3 and inkling2_forward_probe. Requires BF16 Newton-Schulz without gather mode. "
            "Device-to-host copies add diagnostic overhead. Leave disabled for performance measurements."
        ),
    )
    packed_extent_shadow: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda enabled: not enabled,
        description=(
            "Default false. Observe host GRPO padding widths without TIS (TP/CP/PP=1). "
            "DP rank zero scans the full packed grid on a background thread. This costs host CPU "
            "and can temporarily retain one batch. Training tensors and sequence widths are unchanged."
        ),
    )
    logprob_ulp: bool = Field(default=False, strict=True)
    """Recompute per-token logprobs from existing logits for ULP diagnostics."""
    record_gae_evidence: bool = Field(default=False, strict=True)
    """Persist the actor-critic per-rank GAE evidence npz per committed update.

    Off by default: an ordinary actor-critic run writes no ``gae_evidence/``
    records (the scalar ``critic/explained_variance`` / ``value_loss/*``
    metrics stay always-on). When enabled, each committed gae-arm update
    persists one compressed ``step-{N}-rank-{R}.npz`` under
    ``{ckpt_root}/gae_evidence/`` carrying the span identities, pre-update
    behavior values and written-back GAE targets — O(tokens) per admitted
    sample per update, so long-run recipes must budget the disk growth.
    Acceptance harnesses that independently recompute GAE enable it
    explicitly. Critic-free arms never produce these records regardless of
    the switch."""
