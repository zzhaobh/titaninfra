"""Optimizer, scheduler, runtime, and checkpoint configuration.

TrainConfig is shared by Pretrain, SFT, and CPT. Optimizer and scheduler fields
must be explicit, and warmup_steps or warmup_ratio must be chosen explicitly."""

import math
import re
import warnings
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from titaninfra.config.diagnostics import RL_OPTIONS, TRAIN_OPTIONS, BlockMetricsConfig, DiagnosticsConfig
from titaninfra.config.vision_training import VisionTrainingConfig
from titaninfra.monitoring.config import LoggingConfig

_SCHEDULE_FIELDS = {"log_interval", "ckpt_interval", "enable_first_step_checkpoint", "keep_latest_k"}

RETIRED_DATA_OPTIONS = frozenset({"predownload", "shuffle_block_size", "shuffle_algo", "epoch_size_margin"})

_MUON_REQUIRED_FIELDS = (
    "muon_lr",
    "muon_momentum",
    "muon_nesterov",
    "muon_ns_steps",
    "muon_weight_decay",
    "muon_min_ndim_size",
    "muon_scale_factor",
    "muon_ns_dtype",
    "muon_gather_mode",
    "muon_include_router",
)


class MoEBiasSchedule(BaseModel):
    """Mo ebias schedule configuration and behavior."""

    calibration_steps: int = Field(
        default=0,
        ge=0,
        description=(
            "冷启动校准步数。0 = 不启用。\n"
            "校准期间所有参数 lr=0（不更新），expert_bias 以加速 γ 收敛。\n"
            "推荐：bias 冷启动用 100-200 步（γ×50 时约 20-50 步即可收敛）。"
        ),
    )
    calibration_multiplier: float = Field(
        default=50.0,
        gt=0,
        description=(
            "校准期间 γ (load_balance_coeff) 的加速倍率。\n"
            "γ_calibration = moe_load_balance_coeff × calibration_multiplier。\n"
            "默认 50× → γ=0.05，约 20-50 步收敛。领域迁移推荐 5-10×。"
        ),
    )
    freeze_after: int | None = Field(
        default=None,
        ge=1,
        description=(
            "≥ 此训练步停止更新 expert_bias（γ→0，硬截断）。1-based。\n"
            "recipe 自行 token→step 换算（如 DeepSeek-V3 末 500B token）。\n"
            "None = 全程更新（DCP resume 续训无需设置）。"
        ),
    )

from titaninfra.config.data import StreamConfig  # noqa: E402 — placed below MoEBiasSchedule to avoid circular import
from titaninfra.data.budget import DEFAULT_DEVICE_MEMORY_BUDGET  # noqa: E402 — same deferred data imports


class _TrainLogging(LoggingConfig):
    """Keep run identity editable, but update resource settings through diagnostics."""

    def __setattr__(self, name, value):
        if name == "save_weights":
            raise AttributeError("update logging.save_weights via TrainConfig.model_copy")
        if name == "resources":
            raise AttributeError("update diagnostics.resources via TrainConfig.model_copy")
        super().__setattr__(name, value)


class TrainConfig(BaseModel):
    """Training, input scheduling, validation and checkpoint configuration."""

    model_config = ConfigDict(extra="ignore")

    diagnostics: DiagnosticsConfig = Field(default_factory=DiagnosticsConfig, frozen=True)
    data_backend: Literal["grain", "in_memory"] = Field(
        default="grain",
        description="Ordinary training input scheduling: Grain budgets or in-memory packed rows. Both use TorchTitan.",
    )
    grain_budget_policy: Literal["exact", "cumulative"] = Field(
        default="exact", description="Grain input budget: exact per step or nearest cumulative whole-row prefix"
    )
    grain_trim_alignment: int | None = Field(
        default=None,
        strict=True,
        ge=128,
        multiple_of=128,
        description=(
            "Mini Grain SFT only. Round each microbatch's longest valid DP row up to this many tokens "
            "and omit only the shared padding suffix during model execution. Use a multiple of 128 that "
            "divides seq_len and is divisible by loss_num_chunks. Requires one row per rank, chunked "
            "AdamW training and block-causal FlexAttention. None preserves the planned width. "
            "The budget and loss denominator stay fixed. Changed shapes may change floating-point results."
        ),
    )
    grain_end_policy: Literal["strict", "drop_last", "infinite", "cycle"] = Field(
        default="strict", description="Grain 全局尾批策略：严格对齐、丢弃有限尾批、按指定步数跨轮续读或逐流循环"
    )
    grain_max_bytes: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Grain 单个窗口可读取的原始字节上限（None/0 = 按数据自动）。\n"
            "自动策略：含多模态流时 32 GiB，纯文本时 1 GiB。\n"
            "这是坏行保险丝，不是内存控制器：在途窗口数由 prefetch_depth 独立限制，"
            "预算不再按 depth 分摊，因此调整预取深度不会改变窗口上限。\n"
            "真实训练场景内存充足，默认值偏保守；显式设置可放大窗口、减少 admission 拒绝。"
        ),
    )
    grain_max_pixels: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Grain 单个窗口可占用的解码像素上限（None/0 = 按数据自动）。\n"
            "自动策略：含多模态流时 1 Gi 像素，纯文本时 64 Mi 像素。\n"
            "与 grain_max_bytes 同为窗口级保险丝，不受 prefetch_depth 影响。"
        ),
    )
    grain_device_memory_budget: int = Field(
        default=DEFAULT_DEVICE_MEMORY_BUDGET,
        ge=1,
        description=(
            "单个 rank 本步 local batches 进入 GPU 显存的字节上限（独立于管道预算）。\n"
            "按真实占用核算：vision patch 的 float32 字节 + token 张量字节。\n"
            "默认 256 MiB：基于 Honey 300 行/400 图 fixture 在 seq_len=2048 的实测"
            "（最大单条 packed 序列 6596 patch ≈ 20.3 MB；4 行 microbatch ≈ 81 MB）。\n"
            "管道预算（grain_max_bytes / grain_max_pixels）只负责坏行保险丝，"
            "不能承担 OOM 防护，因此两者必须分开配置。"
        ),
    )
    logging: LoggingConfig = Field(default_factory=LoggingConfig, frozen=True)
    use_torchtitan_npu: bool = Field(
        default=False, description="Enable the experimental TorchTitan-NPU runtime."
    )
    torchtitan_overrides: list[str] = Field(
        default_factory=list, description="TorchTitan override factory paths (module.function)."
    )

    local_batch_size: int = Field(
        ..., ge=1,
        description=(
            "Required microbatch size per GPU, at least 1. In packed RL the local token capacity is "
            "local_batch_size times seq_len before the per-document and context limits."
        ),
    )
    global_batch_size: int = Field(
        ..., ge=-1,
        description=(
            "全局批量，-1 按初始数据并行度和每卡批量自动确定。"
            "Grain 将解析后的批量乘以 seq_len 作为每步真实输入 token 预算，恢复时沿用保存的预算。"
        ),
    )
    seq_len: int = Field(
        ..., ge=1,
        description=(
            "Required positive training width in tokens. In RL this must fit the full prompt and response, "
            "including any larger environment context, and be divisible by algorithm.num_loss_chunks."
        ),
    )
    steps: int = Field(
        default=100, ge=1,
        description="Optimizer steps. Required for proportion. Grain derives choose/repeat, in_memory derives repeat.",
    )

    optimizer_name: Literal["AdamW", "MuonAdamW", "DistMuon"] = Field(
        ...,
        description=(
            "优化器类型。\n"
            "- 'AdamW': AdamW with decoupled weight decay\n"
            "- 'MuonAdamW': 混合优化器（Muon for 2D linear params + AdamW for rest）\n"
            "- 'DistMuon': 分布式 Muon（FlexShard 重分布 + Newton-Schulz；"
            "K3 with TP=1, or the explicit Mini Grain text SFT candidate on HSDP 2x4 and EP4)."
        ),
    )
    lr: float = Field(..., gt=0, description="学习率（AdamW 部分，MuonAdamW 模式下用于 non-2D params）")
    beta1: float = Field(..., ge=0, le=1, description="Adam beta1（一阶矩衰减率）")
    beta2: float = Field(..., ge=0, le=1, description="Adam beta2（二阶矩衰减率）")
    eps: float = Field(..., gt=0, description="Adam epsilon（数值稳定性）")
    weight_decay: float = Field(..., ge=0, description="权重衰减")
    optimizer_implementation: Literal[
        "fused", "foreach", "for-loop", "fused_opt_states_bf16"
    ] = Field(
        default="fused",
        description=(
            "优化器实现方式（仅 Adam/AdamW 部分）。\n"
            "- 'fused': CUDA 融合实现（最快，推荐）；优化器状态精度跟随参数 dtype\n"
            "- 'foreach': 水平融合实现（较快）\n"
            "- 'for-loop': 默认实现（最慢）\n"
            "- 'fused_opt_states_bf16': fp32 参数 + bf16 优化器状态（省 ~1/3 优化器显存，"
            "DeepSeek-V3 671B 同款）。**前提：参数必须是 fp32**（即 mixed_precision，"
            "ModelConfig.dtype 决定计算精度，参数 master copy 始终 fp32）。"
            "若参数本身是 bf16，此选项退化为纯 bf16、无效果。"
        ),
    )
    optimizer_state_dtype: Literal["fp32", "bf16"] = Field(
        ...,
        description=(
            "Adam/AdamW 优化器状态(exp_avg/exp_avg_sq)存储精度。\n"
            "- fp32（默认，标准）：动量/方差全精度。\n"
            "- bf16：省 ~1/3 优化器显存（DeepSeek-V3 671B 同款）。**要求 "
            "ModelConfig.param_dtype=fp32**（否则 params+states 全 bf16 = 退化纯 bf16、"
            "无效，会被校验拒绝）。内部翻译为 optimizer_implementation='fused_opt_states_bf16'，"
            "仅 Adam/AdamW 支持。"
        ),
    )

    adamw_moment_cpu_offload_fraction: float = Field(
        default=0.0,
        strict=True,
        ge=0,
        le=1,
        allow_inf_nan=False,
        exclude_if=lambda value: value == 0,
        description=(
            "Grain fused AdamW only. Fraction of each optimizer's local exp_avg and exp_avg_sq bytes "
            "to place in pinned CPU memory, from 0 (disabled) to 1 (all). Whole parameters can round "
            "the fraction up. The fused kernel still runs on the GPU and accesses those moments over "
            "the host link. Use the smallest fraction that fits and allow for pinned host memory. "
            "Requires CUDA or ROCm parameters. Incompatible with FSDP CPU offload."
        ),
    )

    muon_lr: float = Field(
        default=0.02, gt=0,
        description="Muon 学习率（2D linear params），通常比 AdamW lr 高 10-100x",
    )
    muon_momentum: float = Field(
        default=0.95, ge=0, lt=1,
        description="Muon 动量衰减因子（EMA beta）",
    )
    muon_nesterov: bool = Field(
        default=True,
        description="Muon 是否使用 Nesterov 动量",
    )
    muon_ns_steps: int = Field(
        default=5, ge=1, le=20,
        description="Newton-Schulz 迭代次数（5 通常足够收敛）",
    )
    dist_muon_ns_backend: Literal["titaninfra", "torchtitan"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Mini text Grain SFT DistMuon only. Omit to preserve the existing TitanInfra quintic recipe. "
            "'titaninfra' uses the optimized direction. 'torchtitan' selects the pinned native Newton–Schulz "
            "reference and requires eager BF16 with dist_muon_compile_ns=False. Both require full logical "
            "matrices after redistribution. Resume with the same backend."
        ),
    )
    dist_muon_compile_ns: bool | None = Field(
        default=None,
        strict=True,
        exclude_if=lambda value: value is None,
        description=(
            "Experimental TitanInfra DistMuon for Mini Grain text SFT only. Explicitly choose False for eager "
            "or True for compiled quintic NS. Both use complete logical matrices, separate W13 gate/up and "
            "AdamW for the remaining parameters. Null keeps existing optimizer selection and checkpoint identity. "
            "Use standard EP8 on DP 1x8 with eager BF16 NS (False), or the legacy HSDP 2x4 EP4 profile. "
            "The two checkpoint layouts are distinct. "
            "Requires optimizer_name='DistMuon', muon_scale_factor=0.2, muon_gather_mode=True, "
            "muon_min_ndim_size=4096, muon_include_router=False and freeze_params=['vision_encoder']."
        ),
    )
    muon_ns_inductor_deterministic: bool | None = Field(
        default=None,
        strict=True,
        exclude_if=lambda value: value is None,
        description=(
            "For MuonAdamW or compiled Mini DistMuon, pin Inductor's deterministic option per Newton–Schulz kernel. "
            "True requests deterministic compilation. False explicitly disables it. "
            "None keeps the historical compiler behavior and checkpoint identity. "
            "Use the same value in training, offline replay and resumption."
        ),
    )
    muon_weight_decay: float = Field(
        default=0.0, ge=0,
        description="Muon 解耦权重衰减系数",
    )
    muon_min_ndim_size: int = Field(
        default=4096, ge=1,
        description="2D 参数最小 numel 阈值，低于此值的小矩阵使用 AdamW",
    )
    muon_include_router: bool = Field(
        default=False,
        description=(
            "是否让 MoE router/gate 走 Muon（默认 False = 走 AdamW）。\n"
            "- False（默认）：router gate 走 AdamW（KellerJordan 小模型经验：\n"
            "  正交化会扰乱 softmax routing）。\n"
            "- True：router gate 走 Muon。Moonlight（arXiv 2502.16982）实测大模型\n"
            "  上 router 走 Muon 的 SVD-entropy 更高（更新更多样）→ 对 MoE 有益。\n"
            "  仅在 16B+ MoE 上验证过；小模型慎开。"
        ),
    )
    muon_ns_dtype: Literal["bf16", "fp32"] = Field(
        default="bf16",
        description=(
            "Newton-Schulz 迭代的计算精度。\n"
            "- 'bf16'（默认）：BFloat16，与 PyTorch 官方和 NVIDIA 实现一致\n"
            "- 'fp32'：Float32，更高精度但更慢"
        ),
    )
    muon_scale_factor: float = Field(
        default=1.0, gt=0,
        description=(
            "Muon 更新缩放因子，乘以 sqrt(max(m,n))。\n"
            "- 1.0（默认）：KellerJordan 原始设定，搭配 muon_lr=0.02\n"
            "- 0.2：Moonlight/Kimi K2 设定，可共享 AdamW 学习率"
        ),
    )
    muon_gather_mode: bool = Field(
        default=False,
        description=(
            "Mini DistMuon requires True for complete matrices. FlexShard redistributes each dense matrix to "
            "its owner and preserves whole expert projections. The following switch applies to legacy MuonAdamW.\n"
            "是否对 2D 权重（router/attention/dense）做精确全矩阵 Newton-Schulz。\n"
            "- False（默认）：per-shard NS（BlockMuon 近似），零行为变更。\n"
            "- True：FSDP 维 all-gather 还原全矩阵做精确 NS，再切回。\n"
            "  3D expert 由 skip-guard 跳过（EP 下整专家分布已精确）。\n"
            "  额外显存峰值 <0.1%（瞬时、逐参数、不累积）。\n"
            "  见 docs/superpowers/specs/2026-06-16-muon-gather-mode-design.md。"
        ),
    )
    muon_qk_clip_tau: float | None = Field(
        default=None, gt=0,
        description=(
            "QK-Clip 阈值 τ（仅 MuonAdamW 模式）。None = 禁用。\n"
            "每步 optimizer.step 后检查 Q/K 权重的最大注意力 logit，\n"
            "超过 τ 时按 head 缩放 Q/K 权重。参考 Kimi K2 QK-Clip。\n"
            "推荐值：30-100。"
        ),
    )

    layer_lr_overrides: dict[str, float] | None = Field(
        default=None,
        description=(
            "为不同层的参数设置独立学习率倍数（相对于 base_lr 的比例）。\n"
            "\n"
            "格式：{\"参数名模式\": 倍数}\n"
            "- 参数名模式：支持部分匹配（如 \"router\" 匹配所有包含 router 的参数）\n"
            "- 倍数：随 LR scheduler 缩放；Inkling Mini 使用 MuonAdamW 时分别乘以 Muon 和 AdamW 的当步 lr\n"
            "\n"
            "示例（将 router 降为 1/10）：\n"
            "  {\"router\": 0.1, \"embed\": 0.01}\n"
        ),
    )
    vision_training: VisionTrainingConfig | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Per-stage backbone and connector controls for a model with declared vision parameters. "
            "Grain message SFT defaults to training both groups. RL requires both groups frozen until "
            "weight publication is verified. A positive finite multiplier scales the scheduled AdamW LR. "
            "Omit this option to preserve the original optimizer and checkpoint layout."
        ),
    )
    freeze_params: list[str] | None = Field(
        default=None,
        description=(
            "冻结指定参数（lr_multiplier=0，参数不更新）。\n"
            "\n"
            "格式：参数名模式列表，支持部分匹配。\n"
            "示例：\n"
            "  [\"router\"]          — 冻结所有 router 参数（SFT 推荐，防止路由分布漂移）\n"
            "  [\"router\", \"embed\"] — 同时冻结 router 和 embedding\n"
        ),
    )

    warmup_steps: int = Field(default=200, ge=0, description="学习率 warmup 步数（与 warmup_ratio 二选一）")
    warmup_ratio: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "Warmup 占总训练步数的比例（与 warmup_steps 二选一）。\n"
            "设值后自动计算 warmup_steps = int(warmup_ratio × steps)，覆盖 warmup_steps。\n"
            "推荐 0.05~0.1"
        ),
    )
    min_lr_ratio: float = Field(..., ge=0, le=1, description="最小学习率比例（相对于初始 lr）")
    lr_decay_type: Literal["cosine", "linear", "sqrt", "constant"] = Field(
        ...,
        description=(
            "LR 衰减类型。\n"
            "- 'cosine': warmup 后余弦衰减到 min_lr_ratio × lr（默认）\n"
            "- 'linear': warmup 后线性衰减\n"
            "- 'sqrt': warmup 后平方根衰减\n"
            "- 'constant': warmup 后保持 lr 不变（LIMO paper 使用此模式）"
        ),
    )
    decay_ratio: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "LR 衰减阶段占总训练步数的比例（Warmup-Stable-Decay 调度）。\n"
            "None（默认）：warmup 后立即进入 cosine decay（标准 cosine 调度）。\n"
            "设值后（如 0.2）：warmup → 稳定期（lr 不变）→ 最后 20% 步数衰减。\n"
            "推荐 CPT 场景使用 0.1~0.3，参考 https://arxiv.org/abs/2404.06395"
        ),
    )
    max_grad_norm: float = Field(
        ..., ge=0, description="Global gradient clipping threshold. Zero clips gradients to zero on TorchTitan v0.5.0."
    )

    chunked_loss: bool = Field(
        default=False,
        description=(
            "是否启用分块交叉熵 loss（显存优化，upstream 原生 ChunkedLossWrapper）。\n"
            "启用后模型最后一段以 _skip_lm_head=True 运行，forward 返回隐藏态 "
            "[B,L,D]，loss 逐段应用 lm_head 并计算 CE，避免一次性物化 [B,L,V] "
            "logits（V≈150K）。峰值 logits 显存降到 1/loss_num_chunks。"
        ),
    )
    loss_num_chunks: int = Field(
        default=1,
        ge=1,
        description=(
            "chunked_loss=True 时沿序列维（L）切分的段数。\n"
            "1（默认）退化为不分块。典型 4~8：段数越多峰值显存越低但 kernel "
            "启动开销略增。仅 chunked_loss=True 时生效。"
        ),
    )
    # === NEFTune（Noisy Embedding Fine-Tuning）===
    neftune_noise_alpha: float | None = Field(
        default=None,
        gt=0,
        description=(
            "NEFTune 噪声强度。None（默认）表示不启用。\n"
            "训练时在 embedding 输出上注入均匀噪声 α/√(L×d)，缓解 SFT 过拟合。\n"
            "推荐值 5~15，参考 https://arxiv.org/abs/2310.05914"
        ),
    )

    # === Checkpoint ===
    ckpt_subdir: str = Field(
        default="checkpoints",
        description="Checkpoint 子目录名（相对于 dump_folder，实际路径为 dump_folder/ckpt_subdir/step-N）",
    )
    ckpt_interval: int = Field(default=500, ge=1, description="每隔多少步保存一次 checkpoint")
    grain_checkpoint_hash_workers: int = Field(
        default=4,
        strict=True,
        ge=1,
        le=8,
        exclude_if=lambda value: value == 4,
        description=(
            "Concurrent SHA-256 readers for Grain full checkpoint shards. Integer 1–8, default 4, "
            "capped by the shard count. Changes I/O and CPU concurrency only, with the same checkpoint "
            "files, commit barrier and resume recipe."
        ),
    )
    resume_from: str | None = Field(
        default=None,
        description=(
            "从指定 checkpoint 路径断点续训。\n"
            "支持两种用法：\n"
            "1. 断点续训（推荐）：不设置，自动从 dump_folder/ckpt_subdir 加载最新\n"
            "2. Checkpoint 迁移：设置 resume_from 指向其他路径的 checkpoint"
        ),
    )
    initial_load_path: str | None = Field(
        default=None,
        description=(
            "显式初始权重路径，优先于 Trainer 的 hf_ckpt_path。"
            "支持 HF 目录、DCP checkpoint 根目录或具体 step-N；"
            "LoRA 必须提供包含 BASE 权重的 checkpoint。"
        ),
    )
    initial_load_in_hf: bool = Field(
        default=False,
        description=(
            "initial_load_path 是否为 HF safetensors；DCP 保持 False。"
            "仅用于显式 initial_load_path，hf_ckpt_path 仍自动识别格式。"
        ),
    )
    initial_load_model_only: bool | None = Field(
        default=None,
        description=(
            "初始加载是否只恢复模型。None 保持旧行为：HF 为 True，DCP 为 False。"
            "LoRA 必须为 True，避免把 base optimizer 状态载入新优化器。"
        ),
    )
    keep_latest_k: int = Field(
        default=3,
        ge=0,
        description=(
            "保留最近的 k 个 checkpoint，自动清理旧的。\n"
            "0 表示保留所有。不能设置为 1。"
        ),
    )
    exclude_from_loading: list[str] = Field(
        default_factory=list,
        description=(
            "从 checkpoint 加载时排除的状态键列表。\n"
            "可选值：'optimizer', 'lr_scheduler', 'dataloader', 'train_state'。"
        ),
    )

    @property
    def ascend_smoke(self) -> bool:
        return (
            self.data_backend == "grain"
            and self.use_torchtitan_npu
            and self.torchtitan_overrides == ["torchtitan_npu.override.common.rope.workaround"]
            and self.freeze_params == ["vision_encoder"]
            and (self.optimizer_name, self.optimizer_implementation) == ("AdamW", "for-loop")
            and (self.steps, self.seq_len, self.local_batch_size, self.global_batch_size) == (2, 64, 1, 2)
            and self.grain_budget_policy == "exact"
            and self.grain_end_policy == "cycle"
            and not (self.val_streams or self.chunked_loss or self.moe_bias_schedule or self.layer_lr_overrides)
        )

    @field_validator("exclude_from_loading", mode="before")
    @classmethod
    def _parse_exclude_from_loading(cls, v):
        """Parse and normalize the input."""
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return v

    async_checkpoint: str = Field(
        default="disabled",
        description="异步 checkpoint 写入模式：'disabled'（同步）, 'async'（异步）, 'async_with_pinned_mem'",
    )
    last_save_model_only: bool = Field(
        default=False,
        description="训练结束时是否只保存 model weights（不含 optimizer 状态）",
    )
    last_save_in_hf: bool = Field(
        default=False,
        description=(
            "训练结束时是否额外把最终权重导出为 HF safetensors（可直接推理）。\n"
            "torchtitan 约束：要求 last_save_model_only=True 且 dump_folder 为本地路径。\n"
            "开启后无需再单独跑 convert.py。"
        ),
    )
    export_dtype: str = Field(
        default="float32",
        description="last_save_in_hf 导出的权重精度：'float16' / 'bfloat16' / 'float32'。",
    )
    enable_first_step_checkpoint: bool = Field(
        default=False,
        description=(
            "是否在 step 1 就保存一次 checkpoint。\n"
            "用于长跑前验证 checkpoint 路径/存储可写，避免跑几小时才发现存不了盘。"
        ),
    )
    seed: int | None = Field(
        default=None,
        description=(
            "全局训练 RNG 基础种子（torchtitan DebugConfig.seed）。\n"
            "None 表示不固定种子。设定后模型初始化/数据打乱等可复现。\n"
            "注意：与 shuffle_seed（数据流打乱种子）是不同层级的种子。"
        ),
    )

    deterministic_training: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description="Enable TorchTitan's strict deterministic training algorithms. Requires an explicit training seed.",
    )

    log_interval: int = Field(default=10, ge=1, description="每隔多少步打印一次日志")
    dump_folder: str = Field(default="./outputs", description="训练产物保存目录")

    task_name: str | None = Field(
        default=None,
        description="任务名称，用作 checkpoint 和输出目录的后缀。None 时使用默认名称",
    )

    comm_init_timeout_seconds: int = Field(
        default=3600,
        gt=0,
        description="进程组初始化超时（秒）。透传到 torchtitan CommConfig.init_timeout_seconds。",
    )
    comm_train_timeout_seconds: int = Field(
        default=3600,
        gt=0,
        description=(
            "训练期集合通信 PG 超时（秒）。透传到 torchtitan CommConfig.train_timeout_seconds，"
            "覆盖 launcher 的 NCCL_TIMEOUT。256-rank 首步含 compile 需 ≥1800；默认 3600。"
        ),
    )

    shuffle: bool = Field(default=False, description="是否打乱各流内的记录顺序")
    shuffle_seed: int = Field(
        default=9176, description="数据种子；Grain 即使关闭 shuffle 也用它确定打包行的混流顺序"
    )
    num_workers: int = Field(default=1, ge=0, description="DataLoader worker 进程数（0=主进程）")
    persistent_workers: bool = Field(
        default=False,
        description="是否跨 epoch 保持 worker 进程存活（仅在 num_workers > 0 时有效）",
    )
    pin_memory: bool = Field(
        default=True,
        description="将数据复制到 CUDA pinned memory，加速 CPU→GPU 传输。GPU 训练默认启用。",
    )
    prefetch_factor: int | None = Field(
        default=None,
        ge=1,
        description="每个 worker 预取的批次数（仅在 num_workers > 0 时有效）",
    )
    prefetch_depth: int = Field(
        default=2,
        ge=1,
        le=64,
        description=(
            "Grain 数据管道预取深度：每个 rank 同时提交给 worker 的任务/文档窗口数。\n"
            "默认 2（与 GrainLoader.Config.prefetch 原默认一致），范围 1~64。\n"
            "显式设置时优先于 prefetch_factor；未显式设置时沿用 prefetch_factor，\n"
            "否则使用默认 2。内存与像素预算按 2×depth 分摊，增大可掩盖 decode/tokenize 延迟。"
        ),
    )
    multimodal_worker_cpu_ratio: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "多模态图片解码任务与 tokenization 任务的绑定 CPU 核数比例。\n"
            "调度按 CPU 任务类型而非 stream 划分：任何 stream 的 tokenization 任务\n"
            "（文本渲染、模板/label 构造、文本 pack）进 tokenization 池，任何 stream 的\n"
            "图片/视频解码任务（preprocess_image）进多模态解码池；任务来自哪个 stream\n"
            "不影响算力分配。纯文本 stream 只产生 tokenization 任务，可拆分的 VLM stream\n"
            "同时产生两类任务并在样本级汇合，输出与串行路径逐位相同；不可拆分多模态路径\n"
            "（结构化 interleaved、kimi_vl _kimi_chat）保持整 job 走多模态池。\n"
            "默认 1.0；rank 同时有 tokenization 与解码任务时按 ratio 切分 CPU 域：\n"
            "multimodal_cores = floor(rank_cores × ratio / (1 + ratio))，其余给 tokenization。\n"
            "例如 4 卡 84 核自动每个 rank 21 核，ratio=1.0 → tokenization 11 核 / 解码 10 核，\n"
            "ratio=2.0 → tokenization 7 核 / 解码 14 核。\n"
            "纯文本 rank 使用全部核心；仅含不可拆分多模态流的 rank 使用全部核心。\n"
            "所有多模态解码任务共享同一多模态解码池，绑核域互不重叠。"
        ),
    )
    worker_cpu_cores: int | None = Field(
        default=None,
        ge=1,
        description=(
            "显式覆盖每个 rank（每 GPU）数据 worker 绑定的 CPU 核数。\n"
            "None（默认）：自动按 host 可用 CPU 核数 ÷ 同机 dp rank / GPU 数推算；\n"
            "显式设置时各 rank 仍按互不重叠的连续切片分配，\n"
            "要求 worker_cpu_cores × 同机 dp rank 数 ≤ 可用 CPU 核数，\n"
            "且 Grain 路径需满足 num_workers ≤ worker_cpu_cores（否则报错，不静默超订）；\n"
            "各任务池实际进程数按 min(num_workers, 池绑核数) 裁剪并逐 worker 绑定互不重叠核子束。"
        ),
    )
    image_decode_workers: int | None = Field(
        default=None,
        ge=1,
        description=(
            "多模态图 decode 线程池大小（仅旧文档迭代器/通用 token 路径生效）。\n"
            "None → min(8, cpu-2)。torchvision decode/resize 释 GIL，8 线程实测 7× 加速。\n"
            "Grain 路径的图片解码在 Workers 进程池中执行，由 num_workers、\n"
            "multimodal_worker_cpu_ratio、worker_cpu_cores 与 prefetch_depth 控制。\n"
            "纯文本训练忽略此字段。"
        ),
    )
    image_decode_prefetch: int | None = Field(
        default=None,
        ge=1,
        description=(
            "多模态图 decode future 队列深度（仅旧文档迭代器路径生效）。\n"
            "None → 2×image_decode_workers。Grain 路径预取深度见 prefetch_depth。\n"
            "纯文本训练忽略。"
        ),
    )
    fsdp_gas_no_sync: bool = Field(
        default=False,
        description=(
            "兼容旧配置。TorchTitan 0.5 在启用 DP replica 时自动仅在最后一个梯度累积组"
            "做跨 replica all-reduce。该字段不改变同步时机，也不关闭分片组内的 reduce-scatter。"
        ),
    )
    skip_corrupted_samples: bool = Field(
        default=True,
        description="是否跳过损坏样本（True = 跳过并 warn，False = raise）",
    )
    max_consecutive_errors: int = Field(
        default=10,
        ge=1,
        description="连续错误上限，超过后终止训练",
    )

    val_streams: list[StreamConfig] | None = Field(
        default=None,
        description="验证集的 StreamConfig 列表，使用训练所选的数据后端和独立的验证游标。",
    )
    eval_freq: int = Field(default=500, ge=1, description="每隔多少步做一次 eval")
    eval_steps: int = Field(
        default=-1,
        description="每次 eval 跑多少步。val_streams 模式必须设正数。",
    )

    # === Tokenizer ===
    tokenizer_path: str | None = Field(
        default=None,
        description="Tokenizer 路径。None 时需配合 hf_ckpt_path 传入 Trainer",
    )

    enable_wandb: bool = Field(default=False, description="是否启用 Weights & Biases 日志记录")
    wandb_project: str | None = Field(default=None, description="WandB 项目名")
    wandb_entity: str | None = Field(default=None, description="WandB 团队名")
    wandb_run_name: str | None = Field(default=None, description="WandB 运行名称")
    wandb_run_id: str | None = Field(default=None, description="WandB 运行 ID（用于恢复运行）")
    wandb_tags: str | None = Field(default=None, description="WandB 标签（逗号分隔）")
    wandb_notes: str | None = Field(default=None, description="WandB 运行备注")
    wandb_mode: str | None = Field(
        default="offline",
        description="WandB 模式：offline, dryrun, online",
    )

    moe_bias_schedule: MoEBiasSchedule | None = Field(
        default=None,
        description=(
            "MoE bias 生命周期调度（校准 + 末期冻结）。\n"
            "Continue pretrain / 领域迁移时校准让 expert_bias 冷启动收敛；\n"
            "训练末期 freeze_after 冻结 bias 贴近推理固定路由。\n"
            "None = 不启用。"
        ),
    )

    @property
    def block_metrics(self):
        value = self.diagnostics.block_metrics
        return BlockMetricsConfig(enabled=value) if isinstance(value, bool) else value

    def __getattr__(self, name):
        if name in TRAIN_OPTIONS:
            return getattr(self.diagnostics, name)
        return super().__getattr__(name)

    def model_copy(self, *, update=None, deep=False):
        # Pydantic's default copy trusts raw values. These options also bind
        # optimizer ownership and the checkpoint recipe, including when a
        # dependent setting changes but the option itself stays fixed.
        validated_fields = TRAIN_OPTIONS | {
            "data_backend", "optimizer_name", "diagnostics", "block_metrics", "logging", "deterministic_training",
            "last_save_model_only", "last_save_in_hf",
            "vision_training", "muon_ns_inductor_deterministic", "dist_muon_compile_ns", "grain_trim_alignment",
            "adamw_moment_cpu_offload_fraction", "dist_muon_ns_backend",
        }
        if self.logging.scheduled:
            validated_fields |= _SCHEDULE_FIELDS
        if self.logging.archive_project is not None:
            validated_fields |= {"enable_wandb", "wandb_mode", "wandb_project"}
        if self.adamw_moment_cpu_offload_fraction:
            validated_fields |= {"data_backend", "optimizer_name", "optimizer_implementation", "use_torchtitan_npu"}
        if self.grain_trim_alignment is not None:
            validated_fields |= {
                "data_backend", "seq_len", "local_batch_size", "optimizer_name", "chunked_loss", "loss_num_chunks"
            }
        if self.dist_muon_compile_ns is not None:
            validated_fields |= {
                "data_backend", "optimizer_name", "freeze_params", "muon_qk_clip_tau", *_MUON_REQUIRED_FIELDS
            }
        if self.vision_training is not None:
            validated_fields |= {"data_backend", "freeze_params", "optimizer_name"}
        if self.muon_ns_inductor_deterministic is not None:
            validated_fields |= {"optimizer_name"}
        if self.deterministic_training:
            validated_fields = validated_fields | {"seed"}
        if not update or not (update.keys() & validated_fields):
            return super().model_copy(update=update, deep=deep)
        data = {k: getattr(self,k) for k in self.model_fields_set}
        data["diagnostics"] = self.diagnostics.model_dump(exclude_unset=True)
        data["logging"] = self.logging.model_dump(exclude={"resources"})
        if self.logging.scheduled:
            # A full resolved recipe carries legacy mirrors for replay tools.
            # Do not let those mirrors block a nested override after reload.
            controls = data["logging"].get("checkpoint", {})
            if "enabled" in controls or "save_weights" not in self.logging.model_fields_set:
                data["logging"].pop("save_weights", None)
            if "interval" in data["logging"].get("metrics", {}):
                data.pop("log_interval", None)
            for field, key in (("interval", "ckpt_interval"), ("save_first", "enable_first_step_checkpoint"),
                               ("keep_latest_k", "keep_latest_k")):
                if field in controls:
                    data.pop(key, None)
            if isinstance(update.get("logging"), dict):
                from titaninfra.monitoring.schedule import _merge

                update = {**update, "logging": _merge(data["logging"], update["logging"])}
        if "diagnostics" not in update:
            for key in update.keys() & (TRAIN_OPTIONS | {"block_metrics"}):
                data.get("diagnostics", {}).pop(key, None)
            if "logging" in update:
                incoming = LoggingConfig.model_validate(update["logging"])
                if "resources" in incoming.model_fields_set:
                    data["diagnostics"].pop("resources", None)
        copied = type(self).model_validate(data | update)
        return copied.model_copy(deep=True) if deep else copied

    @model_serializer(mode="wrap")
    def _serialize_recipe(self, handler, info):
        values = handler(self)
        if "diagnostics" in values:
            for field in RL_OPTIONS:
                values["diagnostics"].pop(field, None)
        if "logging" in values:
            values["logging"].pop("resources", None)
        sensitive = {"steps", "warmup_steps", "warmup_ratio"}
        if self.logging.scheduled:
            # Keep the full resolved recipe replayable as TrainConfig. In
            # particular, do not enable independent dispatch for checkpoint-only
            # recipes, and keep sparse exports suitable for nested overrides.
            filtered = info.exclude_unset or info.exclude_defaults or info.exclude or info.include
            if "logging" in values and not filtered:
                from titaninfra.monitoring.schedule import resolve_schedule

                resolved = resolve_schedule(self).model_dump(mode=info.mode)
                for key in resolved.keys() & values["logging"].keys():
                    values["logging"][key] = resolved[key]
        if self.grain_trim_alignment is None:
            values.pop("grain_trim_alignment", None)
        for key in sensitive - self.model_fields_set:
            values.pop(key, None)
        return values

    @property
    def grain_phased(self) -> bool:
        return (
            self.data_backend == "grain"
            and self.grain_budget_policy == "cumulative"
            and self.grain_end_policy == "strict"
            and "steps" not in self.model_fields_set
            and getattr(self.moe_bias_schedule, "calibration_steps", 0) > 0
        )

    @model_validator(mode="before")
    @classmethod
    def _handle_legacy_fields(cls, values):
        """Handle legacy fields."""
        if isinstance(values, dict):
            stale = values.keys() & RETIRED_DATA_OPTIONS
            if stale:
                raise ValueError(f"retired data options are not supported: {sorted(stale)}")
            values = dict(values)
            # Older recipes named the in-memory loader after the shared engine.
            if values.get("data_backend") == "torchtitan":
                values["data_backend"] = "in_memory"
            diagnostics = values.get("diagnostics", {})
            if isinstance(diagnostics, DiagnosticsConfig):
                diagnostics = diagnostics.model_dump(exclude_unset=True)
            if not isinstance(diagnostics, dict):
                raise ValueError("expected diagnostics configuration")
            diagnostics = dict(diagnostics)
            legacy = {k: values.pop(k) for k in values.keys() & (TRAIN_OPTIONS | {"block_metrics"})}
            log = LoggingConfig.model_validate(values.get("logging", {}))
            if "resources" in log.model_fields_set:
                legacy["resources"] = log.resources
            if "resources" in legacy and "resources" in diagnostics:
                if DiagnosticsConfig(resources=diagnostics["resources"]).resources != legacy.pop("resources"):
                    raise ValueError("conflicting diagnostics.resources and logging.resources")
            if duplicate := legacy.keys() & diagnostics.keys():
                raise ValueError(f"duplicate diagnostics: {sorted(duplicate)}")
            if log.scheduled:
                for key in _SCHEDULE_FIELDS & values.keys():
                    expected = bool if key == "enable_first_step_checkpoint" else int
                    if type(values[key]) is not expected:
                        raise ValueError(f"invalid schedule input {key}")
                for key, value in (diagnostics | legacy).items():
                    if key in {"enable_sv_entropy_monitor", "enable_moe_health_monitor"} and type(value) is not bool:
                        raise ValueError(f"invalid schedule input {key}")
                    if key in {"sv_entropy_interval", "sv_entropy_max_layers", "moe_health_ep_reduce_interval"}:
                        if type(value) is not int:
                            raise ValueError(f"invalid schedule input {key}")
            diag = DiagnosticsConfig.model_validate(diagnostics | legacy)
            defaults = DiagnosticsConfig()
            if any(getattr(diag, k) != getattr(defaults, k) for k in RL_OPTIONS):
                raise ValueError("RL diagnostics belong on RLConfig")
            values["diagnostics"] = diag
            inputs = log.model_dump(exclude={"resources"})
            if log.scheduled and "save_weights" in log.model_fields_set:
                inputs["save_weights"] = log.save_weights
            values["logging"] = _TrainLogging(**inputs, resources=diag.resources)
            # ckpt_dir → ckpt_subdir
            if "ckpt_dir" in values and "ckpt_subdir" not in values:
                values["ckpt_subdir"] = values.pop("ckpt_dir")
        return values

    @field_validator("layer_lr_overrides", mode="before")
    @classmethod
    def _validate_layer_lr_override_keys(cls, value):
        if not isinstance(value, dict):
            return value
        for pattern, multiplier in value.items():
            if not isinstance(pattern, str) or not pattern.strip():
                raise ValueError("layer_lr_overrides requires nonempty parameter patterns")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid layer_lr_overrides pattern {pattern!r}: {exc}") from exc
            if type(multiplier) not in (int, float) or not math.isfinite(multiplier) or multiplier < 0:
                raise ValueError("layer_lr_overrides multipliers must be finite nonnegative numbers")
        return value

    @model_validator(mode="after")
    def _validate_train_config(self) -> "TrainConfig":
        """Validate the supplied configuration."""
        explicit = self.model_fields_set

        if self.logging.archive_project is not None:
            # Keep legacy consumers on the same resolved settings without making
            # derived defaults explicit inputs to subsequent model_copy calls.
            mirrors = {"wandb_project": self.logging.archive_project}
            if self.logging.wandb is not None:
                mirrors.update(enable_wandb=self.logging.wandb.enabled, wandb_mode=self.logging.wandb.mode)
            for key, value in mirrors.items():
                current = getattr(self, key)
                if key in explicit and current is not None and current != value:
                    raise ValueError(f"conflicting logging configuration and {key}")
                object.__setattr__(self, key, value)

        if self.logging.scheduled:
            from titaninfra.monitoring.schedule import apply_schedule

            apply_schedule(self)
            if (self.logging.checkpoint is not None and not self.logging.checkpoint.save_last
                    and (self.last_save_model_only or self.last_save_in_hf)):
                raise ValueError("save_last=False conflicts with explicit final checkpoint export")

        if not self.logging.save_weights and (self.last_save_model_only or self.last_save_in_hf):
            raise ValueError("logging.save_weights=False conflicts with explicit final checkpoint export")

        if self.adamw_moment_cpu_offload_fraction and (
            self.data_backend != "grain"
            or self.optimizer_name != "AdamW"
            or self.optimizer_implementation not in ("fused", "fused_opt_states_bf16")
            or self.use_torchtitan_npu
        ):
            raise ValueError("adamw_moment_cpu_offload_fraction requires fused Grain AdamW on CUDA or ROCm")

        if self.vision_training is not None:
            if self.vision_training.backbone is None and self.vision_training.connector is None:
                raise ValueError("vision_training requires a backbone or connector rule")
            if self.data_backend == "grain" and (self.freeze_params or self.optimizer_name != "AdamW"):
                raise ValueError("Grain vision_training requires AdamW and cannot combine with freeze_params")
        if self.deterministic_training and self.seed is None:
            raise ValueError("deterministic_training requires a training seed")
        if self.block_metrics.enabled and (
            self.data_backend != "grain" or not (self.block_metrics.loss or self.block_metrics.token_counts)
        ):
            raise ValueError("block_metrics requires Grain and at least one metric")
        if (alignment := self.grain_trim_alignment) is not None:
            if (
                self.data_backend != "grain"
                or self.optimizer_name != "AdamW"
                or self.local_batch_size != 1
                or not self.chunked_loss
            ):
                raise ValueError("grain_trim_alignment requires Grain AdamW, local_batch_size=1 and chunked_loss")
            if self.seq_len % alignment or alignment % self.loss_num_chunks:
                raise ValueError("grain_trim_alignment must divide seq_len and be divisible by loss_num_chunks")
        if self.grain_end_policy == "cycle" and (
            self.data_backend != "grain" or "steps" not in explicit or self.grain_budget_policy != "exact"
        ):
            raise ValueError("cycle requires data_backend='grain', explicit steps and exact budgets")
        if self.grain_budget_policy == "cumulative":
            if self.data_backend != "grain":
                raise ValueError("grain_budget_policy='cumulative' requires data_backend='grain'")
            if self.grain_end_policy == "drop_last":
                raise ValueError("cumulative requires grain_end_policy='strict' or 'infinite'")
            if self.moe_bias_schedule and self.moe_bias_schedule.calibration_steps and not self.grain_phased:
                raise ValueError("cumulative requires zero calibration_steps")
        if self.global_batch_size == 0:
            raise ValueError("global_batch_size must be positive or -1")
        mini_dist = self.dist_muon_compile_ns is not None
        if self.dist_muon_ns_backend is not None and not mini_dist:
            raise ValueError("dist_muon_ns_backend requires an explicit Mini dist_muon_compile_ns setting")
        if self.dist_muon_ns_backend == "torchtitan" and (
            self.dist_muon_compile_ns or self.muon_ns_dtype != "bf16" or self.muon_ns_inductor_deterministic is not None
        ):
            raise ValueError("the torchtitan DistMuon reference requires eager BF16 Newton-Schulz")
        if mini_dist:
            if self.optimizer_name != "DistMuon" or self.data_backend != "grain":
                raise ValueError("dist_muon_compile_ns requires the Mini Grain DistMuon candidate")
            missing = set(_MUON_REQUIRED_FIELDS) - explicit
            if missing:
                raise ValueError(f"Mini DistMuon requires explicit Muon settings: {sorted(missing)}")
            if (
                self.muon_scale_factor != 0.2 or not self.muon_gather_mode or self.muon_include_router
                or self.muon_min_ndim_size != 4096 or self.muon_qk_clip_tau is not None
                or tuple(self.freeze_params or ()) != ("vision_encoder",) or self.vision_training is not None
                or self.muon_momentum >= 1 or not all(map(math.isfinite, (self.muon_lr, self.muon_weight_decay)))
            ):
                raise ValueError(
                    "Mini DistMuon needs full matrices, scale 0.2, threshold 4096, finite rates, momentum below 1, "
                    "AdamW routers, no QK clipping and exactly freeze_params=['vision_encoder']"
                )
            if not self.dist_muon_compile_ns and self.muon_ns_inductor_deterministic is not None:
                raise ValueError("muon_ns_inductor_deterministic requires compiled Mini DistMuon")
        if self.data_backend == "grain":
            if self.optimizer_name not in ("AdamW", "MuonAdamW") and not mini_dist:
                raise ValueError("Grain requires AdamW or MuonAdamW or explicit Mini DistMuon settings")
            if self.async_checkpoint != "disabled" or self.last_save_model_only or self.last_save_in_hf:
                raise ValueError("Grain requires synchronous full checkpoints")
            if self.chunked_loss and (self.local_batch_size * self.seq_len) % self.loss_num_chunks:
                raise ValueError("Grain chunked_loss: local_batch_size * seq_len must be divisible by loss_num_chunks")
            if self.exclude_from_loading or (self.torchtitan_overrides and not self.ascend_smoke):
                raise ValueError("Grain requires full checkpoint state; only the Ascend smoke RoPE override is allowed")
            if self.val_streams is not None and self.eval_steps <= 0:
                raise ValueError("Grain requires positive eval_steps")
            if self.worker_cpu_cores is not None and self.num_workers > self.worker_cpu_cores:
                raise ValueError("Grain num_workers must not exceed worker_cpu_cores")
        elif "grain_end_policy" in explicit and self.grain_end_policy != "strict":
            raise ValueError("grain_end_policy requires data_backend='grain'")
        warmup_steps_set = "warmup_steps" in explicit
        warmup_ratio_set = "warmup_ratio" in explicit and self.warmup_ratio is not None
        if not warmup_steps_set and not warmup_ratio_set:
            raise ValueError(
                "必须显式指定 warmup_steps 或 warmup_ratio 之一（算法复现规格无隐藏 default）。\n"
                "  - warmup_steps=N    绝对步数\n"
                "  - warmup_ratio=0.05 占总步数比例（优先于 warmup_steps）"
            )
        if warmup_steps_set and warmup_ratio_set:
            warnings.warn(
                f"同时显式指定了 warmup_ratio={self.warmup_ratio} 和 "
                f"warmup_steps={self.warmup_steps}。\n"
                "warmup_ratio 优先，warmup_steps 将被覆盖。",
                UserWarning,
                stacklevel=2,
            )

        if self.muon_ns_inductor_deterministic is not None and self.optimizer_name != "MuonAdamW" and not mini_dist:
            raise ValueError("muon_ns_inductor_deterministic requires optimizer_name='MuonAdamW'")
        if self.optimizer_name == "MuonAdamW":
            missing = [f for f in _MUON_REQUIRED_FIELDS if f not in explicit]
            if missing:
                raise ValueError(
                    "optimizer_name='MuonAdamW' 要求显式写出全部 Muon 算法字段"
                    "（算法复现规格无隐藏 default）。缺少：\n"
                    f"  {', '.join(missing)}\n"
                    "请在 TrainConfig 中显式赋值，即使采用与默认相同的值。"
                )

        if self.keep_latest_k == 1:
            raise ValueError(
                "keep_latest_k=1 无效：TorchTitan 至少需要保留 2 个 checkpoint。\n"
                "请设置 keep_latest_k >= 2，或设置 0 保留全部。"
            )

        if self.last_save_in_hf:
            if not self.last_save_model_only:
                raise ValueError(
                    "last_save_in_hf=True 要求 last_save_model_only=True"
                    "（HF safetensors 导出只含 model 权重，不含 optimizer 状态）。"
                )
        if self.export_dtype not in ("float16", "bfloat16", "float32"):
            raise ValueError(
                f"export_dtype={self.export_dtype!r} 无效，"
                "只支持 'float16' / 'bfloat16' / 'float32'。"
            )

        if self.val_streams is not None and self.eval_steps == -1:
            raise ValueError(
                "val_streams 模式必须设置 eval_steps > 0。\n"
                "建议：eval_steps=10~50"
            )

        if (
            self.logging.metrics is None and self.logging.diagnostics is None
            and self.enable_sv_entropy_monitor
            and self.sv_entropy_interval % self.log_interval != 0
        ):
            raise ValueError(
                f"sv_entropy_interval={self.sv_entropy_interval} 不能被 "
                f"log_interval={self.log_interval} 整除。\n"
                "collect() 只在 log_interval 步被调用，不整除会导致 SV entropy 永远不触发。"
            )

        if (
            self.logging.metrics is None and self.logging.diagnostics is None
            and self.moe_health_ep_reduce_interval > 0
            and self.moe_health_ep_reduce_interval % self.log_interval != 0
        ):
            raise ValueError(
                f"moe_health_ep_reduce_interval={self.moe_health_ep_reduce_interval} "
                f"不能被 log_interval={self.log_interval} 整除。\n"
                "collect() 只在 log_interval 步被调用，不整除会导致 EP reduce 永远不触发。"
            )

        return self



def resolve_prefetch_depth(train_config: "TrainConfig") -> int:
    """Resolve Grain worker prefetch depth from explicit config fields."""
    if "prefetch_depth" in train_config.model_fields_set:
        depth = train_config.prefetch_depth
    elif train_config.prefetch_factor is not None:
        depth = train_config.prefetch_factor
    else:
        depth = train_config.prefetch_depth
    if type(depth) is not int or not 1 <= depth <= 64:
        raise ValueError("prefetch depth must be an integer in [1, 64]")
    return depth


def resolve_warmup_steps(
    train_config: "TrainConfig",
    total_steps: int,
) -> int:
    """Resolve warmup steps."""
    if train_config.warmup_ratio is not None:
        resolved = int(train_config.warmup_ratio * total_steps)
        import logging
        logging.getLogger(__name__).info(
            f"warmup_ratio={train_config.warmup_ratio} × total_steps={total_steps} "
            f"→ warmup_steps={resolved}"
        )
        return resolved
    return train_config.warmup_steps
