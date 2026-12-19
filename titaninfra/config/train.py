"""Optimizer, scheduler, runtime, and checkpoint configuration.

TrainConfig is shared by Pretrain, SFT, and CPT. Optimizer and scheduler fields
must be explicit, and warmup_steps or warmup_ratio must be chosen explicitly."""

import warnings
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from titaninfra.config.diagnostics import RL_OPTIONS, TRAIN_OPTIONS, BlockMetricsConfig, DiagnosticsConfig
from titaninfra.monitoring.config import LoggingConfig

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


class _TrainLogging(LoggingConfig):
    """Keep run identity editable, but update resource settings through diagnostics."""

    def __setattr__(self, name, value):
        if name == "resources":
            raise AttributeError("update diagnostics.resources via TrainConfig.model_copy")
        super().__setattr__(name, value)


class TrainConfig(BaseModel):
    """Training, input scheduling, validation and checkpoint configuration."""

    model_config = ConfigDict(extra="ignore")

    diagnostics: DiagnosticsConfig = Field(default_factory=DiagnosticsConfig, frozen=True)
    data_backend: Literal["grain"] = Field(
        default="grain", description="数据后端：Grain（按真实输入 token 调度文本和对话）"
    )
    grain_budget_policy: Literal["exact", "cumulative"] = Field(
        default="exact", description="Grain input budget: exact per step or nearest cumulative whole-row prefix"
    )
    grain_end_policy: Literal["strict", "drop_last", "infinite", "cycle"] = Field(
        default="strict", description="Grain 全局尾批策略：严格对齐、丢弃有限尾批、按指定步数跨轮续读或逐流循环"
    )
    logging: LoggingConfig = Field(default_factory=LoggingConfig, frozen=True)
    use_torchtitan_npu: bool = Field(
        default=False, description="Enable the experimental TorchTitan-NPU runtime."
    )
    torchtitan_overrides: list[str] = Field(
        default_factory=list, description="TorchTitan override factory paths (module.function)."
    )

    local_batch_size: int = Field(..., ge=1, description="每个 GPU 的 micro batch size")
    global_batch_size: int = Field(
        ..., ge=-1,
        description=(
            "全局批量，-1 按初始数据并行度和每卡批量自动确定。"
            "Grain 将解析后的批量乘以 seq_len 作为每步真实输入 token 预算，恢复时沿用保存的预算。"
        ),
    )
    seq_len: int = Field(..., ge=1, description="训练序列长度")
    steps: int = Field(default=100, ge=1, description="总训练步数（proportion 模式必填，choose/repeat 自动推导）")

    optimizer_name: Literal["Adam", "AdamW", "MuonAdamW", "DistMuon"] = Field(
        ...,
        description=(
            "优化器类型。\n"
            "- 'Adam' / 'AdamW': 标准 Adam/AdamW\n"
            "- 'MuonAdamW': 混合优化器（Muon for 2D linear params + AdamW for rest）\n"
            "- 'DistMuon': 分布式 Muon（FlexShard 重分布 + Newton-Schulz；"
            "当前支持 kimi_k3 且 tp=1，按 FQN 声明 compute layout，兼容 DeepEP EP/EDP 分片）"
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
            "- 倍数：该层实际 lr = base_lr × 倍数，跟随 LR scheduler 正确缩放\n"
            "\n"
            "示例（将 router 降为 1/10）：\n"
            "  {\"router\": 0.1, \"embed\": 0.01}\n"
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
    max_grad_norm: float = Field(..., ge=0, description="梯度裁剪阈值（0 表示不裁剪）")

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
    image_decode_workers: int | None = Field(
        default=None,
        ge=1,
        description=(
            "多模态 pretrain 专用：Grain 文档迭代器内部图 decode 线程池大小。\n"
            "None → min(8, cpu-2)。torchvision decode/resize 释 GIL，8 线程实测 7× 加速。\n"
            "不影响 DataLoader worker（num_workers 铁律仍为 1，避免多流 epoch barrier 死锁）。\n"
            "纯文本训练忽略此字段。"
        ),
    )
    image_decode_prefetch: int | None = Field(
        default=None,
        ge=1,
        description=(
            "多模态 pretrain 专用：图 decode future 队列深度（背压上限）。\n"
            "None → 2×image_decode_workers。纯文本训练忽略。"
        ),
    )
    fsdp_gas_no_sync: bool = Field(
        default=False,
        description=(
            "GAS 梯度累积期间跳过 HSDP 跨机 all-reduce（仅最后一个 microbatch 同步）。\n"
            "用 FSDP2 set_requires_all_reduce：保留机内 reduce-scatter（梯度 sharded，显存零增长），\n"
            "只省跨机 all-reduce（IB，GAS 里最贵的通信）。省 (GAS-1)/GAS 跨机梯度通信。\n"
            "默认 False（每 microbatch 都 all-reduce，现状）。仅非 PP + GAS>1 生效。\n"
            "设计：docs/superpowers/specs/2026-06-30-fsdp2-fwd-bwd-overlap-design.md §3.2"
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
        if not update or not (update.keys() & (TRAIN_OPTIONS | {"diagnostics", "block_metrics", "logging"})):
            return super().model_copy(update=update, deep=deep)
        data = {k: getattr(self,k) for k in self.model_fields_set}
        data["diagnostics"] = self.diagnostics.model_dump(exclude_unset=True)
        data["logging"] = self.logging.model_dump(exclude={"resources"})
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
    def _serialize_recipe(self, handler):
        values = handler(self)
        if "diagnostics" in values:
            for field in RL_OPTIONS:
                values["diagnostics"].pop(field, None)
        if "logging" in values:
            values["logging"].pop("resources", None)
        sensitive = {"steps", "warmup_steps", "warmup_ratio"}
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
            diag = DiagnosticsConfig.model_validate(diagnostics | legacy)
            defaults = DiagnosticsConfig()
            if any(getattr(diag, k) != getattr(defaults, k) for k in RL_OPTIONS):
                raise ValueError("RL diagnostics belong on RLConfig")
            values["diagnostics"] = diag
            values["logging"] = _TrainLogging(**log.model_dump(exclude={"resources"}), resources=diag.resources)
            # ckpt_dir → ckpt_subdir
            if "ckpt_dir" in values and "ckpt_subdir" not in values:
                values["ckpt_subdir"] = values.pop("ckpt_dir")
        return values

    @model_validator(mode="after")
    def _validate_train_config(self) -> "TrainConfig":
        """Validate the supplied configuration."""
        explicit = self.model_fields_set

        if self.block_metrics.enabled and (
            self.data_backend != "grain" or not (self.block_metrics.loss or self.block_metrics.token_counts)
        ):
            raise ValueError("block_metrics requires Grain and at least one metric")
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
        if self.data_backend == "grain":
            if self.optimizer_name not in ("AdamW", "MuonAdamW"):
                raise ValueError("Grain requires AdamW or MuonAdamW")
            if self.async_checkpoint != "disabled" or self.last_save_model_only or self.last_save_in_hf:
                raise ValueError("Grain requires synchronous full checkpoints")
            if self.chunked_loss and (self.local_batch_size * self.seq_len) % self.loss_num_chunks:
                raise ValueError("Grain chunked_loss: local_batch_size * seq_len must be divisible by loss_num_chunks")
            if self.exclude_from_loading or (self.torchtitan_overrides and not self.ascend_smoke):
                raise ValueError("Grain requires full checkpoint state; only the Ascend smoke RoPE override is allowed")
            if self.val_streams is not None and self.eval_steps <= 0:
                raise ValueError("Grain requires positive eval_steps")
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
            self.enable_sv_entropy_monitor
            and self.sv_entropy_interval % self.log_interval != 0
        ):
            raise ValueError(
                f"sv_entropy_interval={self.sv_entropy_interval} 不能被 "
                f"log_interval={self.log_interval} 整除。\n"
                "collect() 只在 log_interval 步被调用，不整除会导致 SV entropy 永远不触发。"
            )

        if (
            self.moe_health_ep_reduce_interval > 0
            and self.moe_health_ep_reduce_interval % self.log_interval != 0
        ):
            raise ValueError(
                f"moe_health_ep_reduce_interval={self.moe_health_ep_reduce_interval} "
                f"不能被 log_interval={self.log_interval} 整除。\n"
                "collect() 只在 log_interval 步被调用，不整除会导致 EP reduce 永远不触发。"
            )

        return self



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
