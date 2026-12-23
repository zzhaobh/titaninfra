from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_serializer

from titaninfra.monitoring.config import ResourceMonitorConfig


class BlockMetricsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    enabled: bool = False
    loss: bool = True
    token_counts: bool = True
    accuracy: Literal[False] = False
    entropy: Literal[False] = False


class RolloutParityConfig(BaseModel):
    """Per-rank limits over a full packed step; bitwise ignores native limits."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    mode: Literal["off", "native", "bitwise"] = "off"
    max_ulp: float = Field(default=1073741824.0, ge=0)
    max_mean_abs_diff: float = Field(default=0.05, ge=0)
    abs_tolerance: float = Field(default=0.1, ge=0)
    max_exceed_fraction: float = Field(default=0.1, ge=0, le=1)


class MetricQueueConfig(BaseModel):
    """Limits per RL scalar sink, including the payload currently being sent."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    max_items: int = Field(default=64, ge=1, description="Maximum outstanding scalar batches per sink.")
    max_bytes: int = Field(default=1048576, ge=1, description="Maximum outstanding encoded payload bytes per sink.")
    timeout_seconds: float = Field(default=10.0, gt=0, description="Maximum admission or shutdown wait per sink.")


class DiagnosticsConfig(BaseModel):
    """Switches for optional heavy diagnostics artifacts.

    ``record_rollouts`` gates only the complete raw rollout JSONL dump.
    Training scalar metrics and sample identity are always recorded and can
    never be switched off through this config. The default (``False``) keeps
    the legacy no-rollout-artifact behavior.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    block_metrics: StrictBool | BlockMetricsConfig = False
    resources: ResourceMonitorConfig = Field(default_factory=ResourceMonitorConfig)
    enable_sv_entropy_monitor: bool = Field(
        default=False,
        description=(
            "启用奇异值熵监控。\n"
            "低频采样 Muon 管理的 2D 权重矩阵，在 CPU 上计算 SVD 熵，\n"
            "上报 sv_entropy/ namespace 指标到 WandB。\n"
            "熵趋近 1.0 表示权重矩阵接近正交（Muon 目标），趋近 0 表示低秩塌缩。"
        ),
    )
    sv_entropy_interval: int = Field(
        default=100,
        ge=1,
        description=(
            "奇异值熵采样间隔（每 N 个训练步计算一次）。推荐 50-200。\n必须能被 log_interval 整除（否则永远不会触发）。"
        ),
    )
    sv_entropy_max_layers: int = Field(
        default=4,
        ge=1,
        description="每次采样的最大层数（从 Muon 参数中随机选取），控制 CPU 开销",
    )

    enable_moe_health_monitor: bool = Field(
        default=False,
        description=(
            "启用 MoE 专家负载健康度监控。\n"
            "开启后通过 forward hook 采集每层 tokens_per_expert 分布，\n"
            "上报 moe/ namespace 指标到 WandB（负载 CV、死 expert 比例等）。\n"
            "开销极低（每层每步 ~0.5μs），但默认关闭以避免非 MoE 模型的无效 hook。"
        ),
    )
    moe_health_ep_reduce_interval: int = Field(
        default=0,
        ge=0,
        description=(
            "EP 全局统计频率（每 N 个训练步 reduce 一次到 rank-0 计算全局指标）。\n"
            "必须能被 log_interval 整除（否则永远不会触发）。\n"
            "0 = 禁用全局统计（方案C local-only）。推荐 50。\n"
            "需要 enable_moe_health_monitor=True 且 EP > 1 才生效。"
        ),
    )
    enable_profiling: bool = Field(
        default=False,
        description="启用 torch.profiler 采集。生产训练关闭；开发调试打开。",
    )
    profile_freq: int = Field(
        default=100,
        ge=1,
        description="每 N 步采集一次 trace cycle（cycle = wait + warmup + active）。",
    )
    profile_active: int = Field(
        default=2,
        ge=1,
        description="连续采集步数。2 步可看 GAS 内 microbatch pipeline。",
    )
    profile_warmup: int = Field(
        default=3,
        ge=0,
        description="预热步数。排除 torch.compile JIT 编译噪声。",
    )
    profile_skip_first: int = Field(
        default=5,
        ge=0,
        description="跳过前 N 步。排除 NCCL init + DeepEP AllToAll startup。",
    )
    profile_export_dir: str = Field(
        default="profile_traces",
        description="trace 导出子目录（相对于 dump_folder）。",
    )
    profile_memory: bool = Field(
        default=False,
        description="启用 memory snapshot。重度 I/O，仅诊断 OOM 时使用。",
    )
    profile_with_stack: bool = Field(
        default=False,
        description="记录 Python callstack。+20% overhead，仅定位 Python 瓶颈时开。",
    )
    profile_with_flops: bool = Field(
        default=True,
        description="估算 FLOPS（GEMM + Conv）。零 overhead，可直接算 kernel 级 MFU。",
    )

    metric_queue: MetricQueueConfig | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Opt in to ordered background RL scalar export. The local journal stays synchronous.",
    )
    record_rollouts: bool = Field(default=False, strict=True)
    rollout_parquet: bool = Field(default=False, strict=True)
    rollout_parquet_prompt_mode: Literal["full", "delta"] = "full"
    rollout_parquet_queue_size: int = Field(default=8, strict=True, ge=1)

    @property
    def needs_rollout_groups(self) -> bool:
        return self.record_rollouts or self.rollout_parquet

    """Persist the full raw rollout JSONL; metrics and sample identity stay
    always-on regardless of this switch."""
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

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        for key in TRAIN_OPTIONS | {
            "resources",
            "block_metrics",
            "rollout_parquet",
            "rollout_parquet_queue_size",
            "rollout_parquet_prompt_mode",
        }:
            if key not in self.model_fields_set:
                data.pop(key, None)
        return data


TRAIN_OPTIONS = frozenset(
    [
        "enable_sv_entropy_monitor",
        "sv_entropy_interval",
        "sv_entropy_max_layers",
        "enable_moe_health_monitor",
        "moe_health_ep_reduce_interval",
        "enable_profiling",
        "profile_freq",
        "profile_active",
        "profile_warmup",
        "profile_skip_first",
        "profile_export_dir",
        "profile_memory",
        "profile_with_stack",
        "profile_with_flops",
    ]
)
RL_OPTIONS = DiagnosticsConfig.model_fields.keys() - TRAIN_OPTIONS - {"resources", "block_metrics"}
