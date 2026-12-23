"""Model architecture, attention, precision, and parallel-strategy configuration.

ModelConfig selects a family/flavor and maps it to TorchTitan model and
parallelism configs. Attention supports Flex and family-specific varlen
backends, with causal or packed block-causal masking. Algorithm-defining
fields have no hidden defaults so recipes are reproducible."""

import warnings
from typing import Literal

from pydantic import BaseModel, Field, model_validator

_KNOWN_MOE_PATTERNS = [
    "A3B", "A22B",       # Qwen3-30B-A3B、Qwen3-235B-A22B
    "A4B",               # Gemma4-26B-A4B
    "MoE", "moe",
    "ixtral",            # Mixtral
    "DeepSeek-V3",
    "deepseek_v3",
    "deepseek_v4",       # titaninfra V4 family
    "gpt_oss",
    "inkling2_loop",
    "gemma4",            # titaninfra Gemma4 MoE
]


class ModelConfig(BaseModel):
    """Model selection and distributed/attention/precision settings.

Required algorithm fields are dtype, param_dtype, attn_backend,
attn_mask_type, ac_mode, and compile. Parallel degrees default to non-enabled
except dp_shard=-1 for automatic FSDP sharding."""

    name: str = Field(
        ...,
        description="Registered model name in 'family/flavor' form, such as 'kimi_k2_7/Kimi-VL-A3B'.",
    )

    dp_shard: int = Field(
        default=-1,
        description="FSDP shard count. Use -1 to shard across all available data-parallel ranks.",
    )
    dp_replicate: int = Field(default=1, description="HSDP or DDP replication degree, usually 1.")

    tp: int = Field(default=1, ge=1, description="Tensor parallelism degree.")
    pp: int = Field(default=1, ge=1, description="Pipeline parallelism degree.")
    cp: int = Field(default=1, ge=1, description="Context parallelism degree for long sequences.")
    ep: int = Field(default=1, ge=1, description="Expert parallelism degree for MoE models.")
    ep_backend: Literal["standard", "deepep", "hybridep"] = Field(
        default="standard",
        description=(
            "Expert communication backend. deepep and hybridep require DeepEP, an H100 or newer GPU and a "
            "hidden size divisible by 256. Use standard for gpt_oss with hidden size 2880."
        ),
    )

    # ============================================================
    # ============================================================
    fsdp_reshard_after_forward: Literal["default", "always", "never"] = Field(
        default="default",
        description=(
            "Control FSDP parameter sharding after the forward pass. 'default' uses the framework policy. "
            "'always' saves memory at the cost of more communication. 'never' keeps full parameters to reduce "
            "communication."
        ),
    )
    fsdp_explicit_prefetch: bool = Field(
        default=False,
        description=(
            "Chain forward and backward FSDP2 prefetches in deepseek_v3 when ep > 1 and pp = 1. This overlaps "
            "communication with computation when host launches lag, at the cost of holding one additional layer "
            "of full parameters. False uses implicit prefetching."
        ),
    )

    # ============================================================
    # ============================================================
    pipeline_parallel_schedule: str = Field(
        default="1F1B",
        description=(
            "Pipeline schedule. Use '1F1B' for standard execution, 'dualpipev' to overlap pipeline and expert "
            "parallelism with pp > 1 and ep > 1, or 'Interleaved1F1B' for virtual pipeline stages."
        ),
    )
    # ============================================================
    # ============================================================
    context_parallel_load_balancer: Literal["headtail", "ptrr"] | None = Field(
        default="ptrr",
        description=(
            "Context parallelism load balancer. Use 'headtail' for SDPA, 'ptrr' for FlexInnerAttention or None "
            "to disable balancing."
        ),
    )

    # ============================================================
    # ============================================================
    enable_async_tensor_parallel: bool = Field(
        default=False,
        description=(
            "Enable asynchronous tensor parallelism. Requires compile=True."
        ),
    )

    # ============================================================
    # ============================================================

    dtype: Literal["bf16", "fp16", "fp32", "mxfp8"] = Field(
        ...,
        description=(
            "Forward and backward compute precision and quantization mode. 'mxfp8' uses a BF16 compute base and "
            "requires Hopper or newer hardware. Set param_dtype separately for master weights. Standard mixed "
            "precision pairs dtype='bf16' with param_dtype='fp32'."
        ),
    )
    param_dtype: Literal["fp32", "bf16"] = Field(
        ...,
        description=(
            "Storage precision of the master weights updated by the optimizer. The default 'fp32' lets small "
            "updates accumulate while FSDP2 casts weights to the compute dtype. With 'bf16' there is no FP32 "
            "copy, so rounding can erase small warmup updates and stall training. Prefer FP32 for long "
            "pretraining runs."
        ),
    )
    ac_mode: Literal["none", "selective", "full", "memory_budget"] = Field(
        ...,
        description=(
            "Required activation checkpointing mode. none retains activations, selective recomputes a subset, "
            "full recomputes complete blocks and memory_budget uses ac_memory_budget in [0, 1] with compilation. "
            "Full recomputation can also repeat expert communication."
        ),
    )
    ac_offload_block_input: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: value is False,
        description=(
            "Offload retained transformer block inputs to pinned host memory in their original dtype. "
            "Requires eager CUDA Grain training with Inkling-2-Mini and full activation rematerialization. "
            "Activation copies trade host memory and bandwidth for device capacity."
        ),
    )
    ac_memory_budget: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Activation checkpointing budget for ac_mode='memory_budget'. Zero minimizes memory through "
            "recomputation, one favors speed and 0.5 balances both. Requires compile=True for the graph "
            "partitioner."
        ),
    )
    compile: bool = Field(..., description="Enable torch.compile.")
    cpu_offload: bool = Field(default=False, description="Offload optimizer states to the CPU.")

    kernel_impls: list[str] = Field(
        default_factory=list,
        description=(
            "Registered operations to replace with custom kernels, for example ['hc_pre', 'hc_post']. An empty "
            "list keeps the PyTorch reference implementations. Unknown names raise an error. Unsupported "
            "hardware falls back to PyTorch."
        ),
    )

    attn_backend: Literal["flex", "varlen"] = Field(
        ...,
        description=(
            "Attention backend. 'flex' supports packing, block_causal masks and context parallelism. 'varlen' "
            "handles variable lengths and is required for Kimi K3 KDA layers. Training gpt_oss with varlen and "
            "attention sink gradients requires FA4 hardware or a PyTorch nightly from 2026-11-25 or later."
        ),
    )
    attn_mask_type: Literal["causal", "block_causal"] = Field(
        ...,
        description=(
            "Use 'causal' to attend within the prefix or 'block_causal' to isolate packed documents and apply "
            "causal attention inside each document."
        ),
    )

    freeze_expert_bias: bool = Field(
        default=False,
        description="Keep the loaded expert selection bias fixed during optimizer updates.",
    )
    freeze_router: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description=(
            "Inkling-2 only. Freeze MoE router gate weights before optimizer construction. "
            "Expert selection bias, message gates and expert projections are separate controls."
        ),
    )
    moe_load_balance_coeff: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Override the expert bias update step size for a family with bias balancing. MoEBalanceSpec selects "
            "the algorithm. None uses the family default. Typical values range from 1e-3 to 1e-2. Families "
            "without bias balancing ignore this setting and issue a warning."
        ),
    )
    moe_top_k: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Number of experts selected per token. None uses the model default, typically 2 or 8. Selecting one "
            "expert concentrates routing. Values from 2 to 8 typically spread the load more evenly. Dense "
            "models ignore this option."
        ),
    )

    moe_aux_loss_coeff: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Override the auxiliary loss weight from the model family. MoEBalanceSpec.aux_scope selects "
            "sequence or global scope. None uses the family default. Typical weights range from 1e-4 to 1e-2. "
            "Can be combined with moe_load_balance_coeff. Families without auxiliary balancing ignore this "
            "setting and issue a warning."
        ),
    )

    lora_rank: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Set a positive rank to freeze base weights and train LoRA adapters. None enables full training. "
            "GroupedLinear requires a multiple of 8. Provide a base checkpoint for the frozen weights."
        ),
    )
    lora_alpha: float = Field(
        default=16.0,
        description=(
            "LoRA scaling numerator. The adapter output is multiplied by lora_alpha / lora_rank. Typical values "
            "range from 16 to 64."
        ),
    )
    lora_target_modules: list[str] | None = Field(
        default=None,
        description=(
            "LoRA targets matched by fully qualified name suffix. None selects all supported projections and an "
            "empty list selects none. For attention and MoE experts, try ['wqkv', 'wo', 'w13', 'w2']."
        ),
    )
    lora_trainable_modules: list[str] = Field(
        default_factory=list,
        description=(
            "Module configuration paths to keep fully trainable with LoRA. For example, ['vision_encoder'] "
            "trains the entire vision tower while applying adapters to the language model."
        ),
    )
    lora_expert_adapter_layout: Literal["per_expert", "shared_outer"] = Field(
        default="per_expert",
        description=(
            "Adapter layout for routed MoE experts. 'per_expert' gives each expert its own A and B factors. "
            "'shared_outer' replicates the model-side factors across EP ranks, sharing A for w13 and B for w2."
        ),
    )

    @model_validator(mode="after")
    def validate_ac_block_input_offload(self) -> "ModelConfig":
        if self.ac_offload_block_input and (
            self.name != "inkling2_loop/Mini" or self.ac_mode != "full" or self.compile or self.cpu_offload
        ):
            raise ValueError("ac_offload_block_input requires eager Mini full remat without FSDP CPU offload")
        return self

    @model_validator(mode="after")
    def validate_ep_config(self) -> "ModelConfig":
        """Validate the supplied configuration."""
        if self.ep > 1 and not self.is_moe_model():
            warnings.warn(
                f"⚠️  配置了 ep={self.ep}，但模型 '{self.name}' 不是 MoE 结构。\n"
                f"   Expert Parallelism 仅对 MoE 模型有效，dense 模型会忽略此配置。",
                UserWarning,
                stacklevel=2,
            )

        if self.ep_backend in ("deepep", "hybridep") and self.ep <= 1:
            original_backend = self.ep_backend
            object.__setattr__(self, "ep_backend", "standard")
            warnings.warn(
                f"⚠️  ep_backend='{original_backend}' 需要 ep>1，但当前 ep={self.ep}。\n"
                f"   已自动降级为 ep_backend='standard'。\n"
                f"   如需使用 {original_backend.upper()}，请设置 ep>1。",
                UserWarning,
                stacklevel=2,
            )

        if self.ep > 1 and self.ep_backend == "standard" and self.is_moe_model():
            warnings.warn(
                f"ℹ️  ep={self.ep} + ep_backend='standard'：使用 NCCL AllToAll 进行专家通信。\n"
                f"   DeepEP 后端可提供更优的通信性能，如硬件支持可设置 ep_backend='deepep'。",
                UserWarning,
                stacklevel=2,
            )

        if self.dp_replicate > 1 and self.ep_backend in ("deepep", "hybridep") and self.ep > 1:
            mode = "HSDP" if self.dp_shard > 1 else "DDP"
            warnings.warn(
                f"ℹ️  多副本 + DeepEP 模式已启用：\n"
                f"   - dp_replicate={self.dp_replicate}（副本数）\n"
                f"   - dp_shard={self.dp_shard}（副本内 FSDP 分片）\n"
                f"   - ep={self.ep}（副本内 EP 度）\n"
                f"   - ep_backend='{self.ep_backend}'（EP 通信后端）\n"
                f"   → 使用 {mode} 进行跨副本梯度同步\n"
                f"   → 每个副本内部使用 DeepEP 进行专家通信",
                UserWarning,
                stacklevel=2,
            )

        return self

    @model_validator(mode="after")
    def validate_memory_budget_config(self) -> "ModelConfig":
        """Validate the supplied configuration."""
        if self.ac_mode == "memory_budget" and not self.compile:
            warnings.warn(
                "⚠️  ac_mode='memory_budget' 需要启用 torch.compile！\n"
                "   memory_budget 模式依赖编译器的分区器来决定最优的激活值保存/重计算策略。\n"
                "   已自动将 compile 从 False 修正为 True。\n"
                "   如果不想启用 compile，请使用 ac_mode='selective' 或 'full'。",
                UserWarning,
                stacklevel=2,
            )
            object.__setattr__(self, "compile", True)
        return self

    @model_validator(mode="after")
    def validate_kernel_impls(self) -> "ModelConfig":
        """Validate the supplied configuration."""
        if self.kernel_impls:
            from titaninfra.kernels import validate_enabled

            validate_enabled(self.kernel_impls)
        return self

    @model_validator(mode="after")
    def validate_param_dtype_master_weights(self) -> "ModelConfig":
        """Validate the supplied configuration."""
        if self.param_dtype == "bf16":
            warnings.warn(
                "⚠️  param_dtype='bf16'：纯低精度训练，无 fp32 master weights。\n"
                "   warmup 期 lr~1e-6 ≪ bf16 ULP(~1e-4) → weight+=update 被 round 掉 →\n"
                "   权重学不动、loss plateau（曾导致 refmoe 20B loss 完全不降）。\n"
                "   长训预训练请用 param_dtype='fp32'（标准混合精度，对齐 Megatron/DeepSeek）。\n"
                "   仅当确认是 SFT/短训且接受精度损失时才用 bf16。",
                UserWarning,
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def validate_dual_pipe_v_config(self) -> "ModelConfig":
        """Validate the supplied configuration."""
        is_dual_pipe_v = (
            self.pipeline_parallel_schedule.lower() == "dualpipev"
            and self.pp > 1
            and self.ep > 1
        )
        if is_dual_pipe_v and self.ac_mode != "none":
            raise ValueError(
                f"❌ DualPipeV + Activation Checkpointing 不兼容！\n"
                f"   当前配置：pipeline_parallel_schedule='dualpipev', ac_mode='{self.ac_mode}'\n"
                f"   解决方案：设置 ac_mode='none' 或改用其他 pipeline_parallel_schedule"
            )

        if self.enable_async_tensor_parallel and not self.compile:
            warnings.warn(
                "⚠️  enable_async_tensor_parallel=True 需要 compile=True！\n"
                "   已自动将 compile 从 False 修正为 True。",
                UserWarning,
                stacklevel=2,
            )
            object.__setattr__(self, "compile", True)

        return self

    @model_validator(mode="after")
    def validate_name(self) -> "ModelConfig":
        """Validate the supplied configuration."""
        if "/" not in self.name:
            raise ValueError(
                f"model name 必须包含 '/'，格式为 'family/flavor'，例如 'qwen3/8B'，当前值：{self.name!r}"
            )
        family, flavor = self.name.split("/", 1)
        if self.freeze_router and family != "inkling2_loop":
            raise ValueError("freeze_router requires an Inkling-2 MoE router")
        if family == "inkling2_loop" and self.moe_load_balance_coeff == 0:
            raise ValueError(
                "inkling2_loop requires moe_load_balance_coeff > 0 to retain the expert bias buffer; "
                "use freeze_expert_bias=True with the default coefficient to disable updates"
            )
        if family == "gpt_oss" and self.tp > 1:
            raise ValueError(
                f"❌ gpt_oss 不支持 tensor parallelism（当前 tp={self.tp}）。\n"
                "   GPT-OSS 仅支持 EP / FSDP / CP；请设置 tp=1 并使用 ep、dp_shard、cp。"
            )
        if family == "gpt_oss" and self.ep > 1 and self.ep_backend in ("deepep", "hybridep"):
            raise ValueError(
                f"❌ gpt_oss 不能使用 ep_backend='{self.ep_backend}'：GPT-OSS 的 "
                "hidden_size 和 expert intermediate_size 均为 2880，"
                "2880 % 256 == 64，不满足 DeepEP combine kernel 的 kHidden % 256 == 0 "
                "硬约束（combine.cuh / hybrid_combine.cuh），GPU 上会以 nvcc 静态断言失败结束。\n"
                "   请改用 ep_backend='standard'（NCCL AllToAll，EP/FSDP/CP 语义一致）。"
            )
        if not family or not flavor:
            raise ValueError(
                f"model name 格式错误，family 和 flavor 都不能为空，当前值：{self.name!r}"
            )
        return self


    def is_moe_model(self) -> bool:
        """Is moe model."""
        return any(pattern in self.name for pattern in _KNOWN_MOE_PATTERNS)


    @property
    def needs_packing(self) -> bool:
        """Needs packing."""
        return self.attn_mask_type == "block_causal"


    def parse_name(self) -> tuple[str, str]:
        """Parse and normalize the input."""
        family, flavor = self.name.split("/", 1)
        return family, flavor

    @property
    def family(self) -> str:
        """Family."""
        return self.name.split("/", 1)[0]

    @property
    def flavor(self) -> str:
        """Flavor."""
        return self.name.split("/", 1)[1]


    def torchtitan_dtype(self) -> str:
        """Torchtitan dtype."""
        mapping = {
            "bf16": "bfloat16",
            "fp16": "float16",
            "fp32": "float32",
            "mxfp8": "bfloat16",
        }
        return mapping[self.dtype]

    def torchtitan_param_dtype(self) -> str:
        """Torchtitan param dtype."""
        return {"fp32": "float32", "bf16": "bfloat16"}[self.param_dtype]

    def to_torchtitan_activation_checkpoint_config(self, *, allow_block_input_offload: bool = False):
        """To torchtitan activation checkpoint config."""
        from torchtitan.distributed.activation_remat import (
            DefaultActivationRematConfig,
            FullActivationRematConfig,
        )

        if self.ac_offload_block_input:
            self.validate_ac_block_input_offload()
            if not allow_block_input_offload:
                raise ValueError("ac_offload_block_input is only supported by ordinary CUDA Grain training")
            from torch_remat import current_saved_tensor_info  # noqa: F401

            return FullActivationRematConfig(offload_block_input=True)
        if self.ac_mode == "none":
            return None
        if self.ac_mode == "selective":
            return DefaultActivationRematConfig()
        if self.ac_mode == "full":
            return FullActivationRematConfig()
        if self.ac_mode == "memory_budget":
            raise ValueError(
                "ac_mode='memory_budget' 在当前 torchtitan 架构下没有等价物："
                "旧的 torch.compile 分区器驱动的自动内存预算搜索（MemoryBudgetAC）"
                "已被删除，新架构改成模型声明具名区域 + glob save/recompute 匹配"
                "（ActivationRematConfig），两者不是同一机制，不能机械改名。"
                "请改用 ac_mode='selective'（映射到 upstream 自己的默认折中策略）"
                "或 ac_mode='full'（重算除模型代码硬写区域外的一切）。"
            )
        raise ValueError(f"未知 ac_mode: {self.ac_mode!r}")

    @property
    def use_mxfp8(self) -> bool:
        """Use mxfp8."""
        return self.dtype == "mxfp8"

    def to_torchtitan_parallelism_config(self):
        """To torchtitan parallelism config."""
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.distributed.context_parallel import (
            HeadTailCPLoadBalancer,
            PTRRFlexAttentionCPLoadBalancer,
        )

        _load_balancer_map = {
            "headtail": HeadTailCPLoadBalancer.Config,
            "ptrr": PTRRFlexAttentionCPLoadBalancer.Config,
        }
        if self.context_parallel_load_balancer is None:
            load_balancer = None
        else:
            load_balancer = _load_balancer_map[self.context_parallel_load_balancer]()

        return ParallelismConfig(
            data_parallel_replicate_degree=self.dp_replicate,
            data_parallel_shard_degree=self.dp_shard,
            tensor_parallel_degree=self.tp,
            pipeline_parallel_degree=self.pp,
            context_parallel_degree=self.cp,
            expert_parallel_degree=self.ep,
            fsdp_reshard_after_forward=self.fsdp_reshard_after_forward,
            fsdp_enable_cpu_offloading=self.cpu_offload,
            pipeline_parallel_schedule=self.pipeline_parallel_schedule,
            context_parallel_load_balancer=load_balancer,
        )
