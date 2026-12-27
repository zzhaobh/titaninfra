"""Model architecture, attention, precision, and parallel-strategy configuration.

ModelConfig selects a family/flavor and maps it to TorchTitan model and
parallelism configs. Attention supports Flex and family-specific varlen
backends, with causal or packed block-causal masking. Algorithm-defining
fields have no hidden defaults so recipes are reproducible."""

import os
import warnings
from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from titaninfra.config._base import ConfigModel
from titaninfra.config._decoder import decoder_shape
from titaninfra.config._execution import declares_multimodal_encoder
from titaninfra.config._kernels import validate_kernel_selection
from titaninfra.config._model_manifest import validate_model_execution
from titaninfra.config._moe_balance import resolve_coefficients
from titaninfra.config._pipeline import validate_context_parallel_model, validate_ep_backend, validate_pipeline_model
from titaninfra.config._regions import region_remat_config, validate_region_model
from titaninfra.config.kernels import KernelConfig

_KNOWN_MOE_PATTERNS = (
    "A3B",
    "A4B",
    "A10B",
    "A17B",
    "A22B",
    "MoE",
    "moe",
    "ixtral",
    "DeepSeek-V3",
    "deepseek_v3",
    "deepseek_v4",
    "kimi_k2_7",
    "kimi_vl",
    "kimi_k3",
    "gpt_oss",
    "inkling2_loop",
    "gemma4",
)


class ModelConfig(ConfigModel):
    """Model selection and distributed/attention/precision settings.

    Required algorithm fields are dtype, param_dtype, attn_backend,
    attn_mask_type, ac_mode, and compile. Parallel degrees default to non-enabled
    except dp_shard=-1 for automatic FSDP sharding."""

    name: str = Field(
        ...,
        description="Registered model name in 'family/flavor' form, such as 'kimi_k2_7/Kimi-VL-A3B'.",
    )

    dp_shard: int = Field(default=-1, description="FSDP shard count. Use -1 for automatic sizing or a positive count.")
    dp_replicate: int = Field(default=1, ge=1, description="Number of data-parallel replicas.")

    tp: int = Field(
        default=1, ge=1, description="Tensor parallelism degree. Keep 1 for Gemma4, GPT-OSS and Inkling-2 Mini."
    )
    pp: int = Field(default=1, ge=1, description="Pipeline parallelism degree.")
    cp: int = Field(default=1, ge=1, description="Context parallelism degree for long sequences.")
    ep: int = Field(default=1, ge=1, description="Expert parallelism degree for MoE models.")
    ep_backend: Literal["standard", "deepep", "hybridep"] = Field(
        default="standard",
        description=(
            "Expert communication backend. Use standard at ep=1 and for Gemma4 and GPT-OSS. "
            "deepep and hybridep require ep>1 and a routed expert input width divisible by 256. "
            "With ep>1, local_batch_size * seq_len must divide evenly across cp * tp even with sequence "
            "parallelism off. deepep uses DeepEP v2 with CUDA and NCCL GIN. Mini routes 2304 features "
            "and uses standard for explicit pre-W2 score exchange. hybridep requires a separate "
            "build providing HybridEPBuffer and indices_to_map."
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
    fsdp_defer_gradient_reduction: bool = Field(
        default=False,
        strict=True,
        description=(
            "Delay FSDP gradient reduction until the final accumulation group. This can save collectives "
            "at the cost of holding unsharded gradients. It is independent of replica synchronization "
            "and cannot be combined with per-group graph replay."
        ),
    )
    fsdp_symm_mem_scope: Literal["all", "dense"] | None = Field(
        default=None,
        description=(
            "Use symmetric memory for all FSDP units, or skip units with direct TorchTitan MoE children "
            "('dense'). Gemma4 uses its own expert module and does not support 'dense'. "
            "Requires supported CUDA communication and SM90 or newer on NVIDIA GPUs. "
            "None uses ordinary collectives."
        ),
    )
    fsdp_unshard_in_current_stream: bool = Field(
        default=False,
        strict=True,
        description=(
            "Issue FSDP all-gathers on the compute stream with the decoder's ordered prefetch chain. "
            "Excludes multimodal encoders and MTP. Compare gather overlap and peak memory on the target model."
        ),
    )
    enable_sequence_parallel: bool = Field(
        default=True,
        strict=True,
        description=(
            "Shard supported activations across tensor-parallel ranks. With TP enabled this saves memory "
            "and requires each microbatch's token count to divide evenly across CP and TP."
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
    num_pp_microbatches: int = Field(
        default=1,
        strict=True,
        ge=1,
        description=(
            "Microbatches in each pipeline schedule invocation. Use one without pipeline parallelism. "
            "More microbatches can reduce pipeline bubbles and increase the minimum global batch."
        ),
    )
    pipeline_parallel_layers_per_stage: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        description="Transformer layers per pipeline stage before edge adjustments. None infers the partition.",
    )
    pipeline_parallel_first_stage_less_layers: int = Field(
        default=1,
        strict=True,
        ge=0,
        description="Layers to subtract from the first pipeline stage to leave capacity for input embeddings.",
    )
    pipeline_parallel_last_stage_less_layers: int = Field(
        default=1,
        strict=True,
        ge=0,
        description="Layers to subtract from the last pipeline stage to leave capacity for the output head.",
    )
    # ============================================================
    # ============================================================
    pipeline_parallel_max_outstanding_sends: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        description="Limit pending sends per rank in a multi-stage schedule. None leaves the send queue uncapped.",
    )
    pp_max_unsharded_active_stages: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        description="Limit simultaneously unsharded pipeline stages per rank to bound parameter memory.",
    )
    pp_num_unshard_lookahead_factor: Literal["auto", "full"] | tuple[Annotated[int, Field(strict=True, ge=1)], ...] = (
        Field(
            default="auto",
            description=(
                "For multi-stage schedules, let the engine choose unshard lookahead, use the full window, "
                "or supply one positive factor per pipeline rank. Earlier all-gathers can overlap computation "
                "without changing eviction or the number of collectives."
            ),
        )
    )
    context_parallel_load_balancer: Literal["headtail", "ptrr"] | None = Field(
        default="ptrr",
        description=(
            "CP load balancing. 'ptrr' distributes FlexAttention work. Use 'headtail' or None for supported "
            "GDN and KDA hybrids. 'headtail' needs two equal token chunks per CP rank. None disables balancing."
        ),
    )

    # ============================================================
    # ============================================================
    reduce_dtype: Literal["fp32", "bf16"] = Field(
        default="fp32",
        description=(
            "FSDP gradient reduction precision, separate from compute and master weights. "
            "BF16 reduces communication volume but rounds gradients more aggressively."
        ),
    )

    # ============================================================
    # ============================================================

    dtype: Literal["bf16", "fp16", "fp32", "mxfp8"] = Field(
        ...,
        description=(
            "Forward and backward compute precision and quantization mode. 'mxfp8' uses a BF16 compute base and "
            "requires SM100 or newer CUDA hardware and compatible torchao kernels. "
            "Set param_dtype separately for master weights. Standard mixed "
            "precision pairs dtype='bf16' with param_dtype='fp32'."
        ),
    )
    param_dtype: Literal["fp32", "bf16"] = Field(
        ...,
        description=(
            "Storage precision of the master weights updated by the optimizer. Choosing 'fp32' lets small "
            "updates accumulate while FSDP2 casts weights to the compute dtype. With 'bf16' there is no FP32 "
            "copy, so rounding can erase small warmup updates and stall training. Prefer FP32 for long "
            "pretraining runs. FP32 compute requires FP32 master weights."
        ),
    )
    ac_mode: Literal["none", "selective", "full"] = Field(
        ...,
        description=(
            "Required activation checkpointing mode. none retains activations, selective recomputes a subset, "
            "and full recomputes complete blocks. Full recomputation can also repeat expert communication."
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
    compile: bool = Field(
        ...,
        strict=True,
        description=(
            "Allow explicit local_compile_regions and retain Mini's optional local compilation when True. "
            "False clears Mini's list. Other families keep their built-in regions when no replacement is "
            "supplied. This setting does not control independently compiled kernels or graph capture."
        ),
    )
    ac_save_regions: tuple[str, ...] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Save only these named regions in selective rematerialization. Excludes ac_recompute_regions.",
    )
    ac_recompute_regions: tuple[str, ...] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Recompute these additional regions under the default selective policy. Excludes ac_save_regions.",
    )
    ac_offload_regions: tuple[str, ...] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Saved activation regions to transfer to host memory during ordinary CUDA Grain training.",
    )
    local_compile_regions: tuple[str, ...] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Choose a nonempty subset of the model's local compilation regions. Requires compile=True.",
    )
    cpu_offload: bool = Field(
        default=False, description="Offload FSDP parameters, gradients and optimizer states to the CPU."
    )

    kernels: KernelConfig = Field(
        default_factory=KernelConfig,
        exclude_if=lambda value: not value.overrides,
        description="Typed component overrides for ordinary training. Leave empty to retain model defaults.",
    )
    kernel_impls: list[str] = Field(
        default_factory=list,
        description=(
            "Custom kernels for ordinary CUDA training. DeepSeek V4 supports hc_pre, hc_post and hc_head. "
            "Kimi-VL (kimi_vl) supports moonvit_rope and moonvit_patch_merge. An empty list keeps native "
            "implementations. Explicit requests require matching modules, dependencies and hardware."
        ),
    )

    attn_backend: Literal["flex", "varlen"] = Field(
        ...,
        description=(
            "Full-attention backend. Standard context-parallel decoders require 'flex'. 'varlen' handles "
            "variable lengths. Kimi K3 uses a separate KDA kernel. Gemma4 and DeepSeek V4 require 'flex'. "
            "Training gpt_oss with varlen and "
            "attention sink gradients requires FA4 hardware or a PyTorch nightly from 2026-11-25 or later."
        ),
    )
    attn_mask_type: Literal["causal", "block_causal"] = Field(
        ...,
        description=(
            "Use 'block_causal' for packed documents and 'causal' for one document per row. Grain checks "
            "this policy against the stream. For packed Qwen3 and Kimi-VL inputs, full_preload resets positions "
            "per document. Selecting 'causal' does not enable attention across those boundaries."
        ),
    )

    freeze_expert_bias: bool = Field(
        default=False,
        description=(
            "Keep the loaded expert selection bias fixed during optimizer updates. "
            "Qwen3, Qwen3.5, GPT-OSS and Gemma4 have no expert selection bias to freeze."
        ),
    )
    freeze_router: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: not value,
        description=(
            "Inkling-2 only. Freeze MoE router gate weights before optimizer construction. "
            "Expert selection bias, message gates and expert projections are separate controls."
        ),
    )
    moe_load_balance_coeff: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Positive expert bias step size for DeepSeek V3/V4 and Inkling-2. None inherits the family default. "
            "Set freeze_expert_bias=True to stop updates. Other built-in families reject explicit coefficients."
        ),
    )
    moe_top_k: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Experts selected per token. Requires an MoE model. None uses the model default, typically 2 or 8. "
            "Selecting one expert concentrates routing. Values from 2 to 8 typically spread the load more "
            "evenly."
        ),
    )

    moe_aux_loss_coeff: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Per-document auxiliary loss weight for DeepSeek V3/V4 in-memory training. "
            "None or zero leaves it disabled. Omit this field in RL. "
            "Other built-in families reject explicit coefficients, including zero."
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
        gt=0,
        description=(
            "LoRA scaling numerator. The adapter output is multiplied by lora_alpha / lora_rank. Typical values "
            "range from 16 to 64."
        ),
    )
    lora_target_modules: list[str] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Match LoRA targets by fully qualified name suffix. None selects all supported projections. Supply "
            "at least one suffix to override the default, for example ['wqkv', 'wo', 'w13', 'w2'] for attention "
            "and MoE experts."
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

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        family, _, flavor = value.partition("/")
        if not family or not flavor or "/" in flavor or family.strip() != family or flavor.strip() != flavor:
            raise ValueError(f"model name={value!r} must have exactly two nonempty parts in family/flavor format")
        return value

    @field_validator("ac_mode", mode="before")
    @classmethod
    def reject_retired_budget_mode(cls, value: object) -> object:
        if value == "memory_budget":
            raise ValueError(
                "ac_mode='memory_budget' used a compiler partitioner removed in TorchTitan 0.5. "
                "The legacy mode required compile=True and is no longer available. Use ac_mode='selective' or 'full'."
            )
        return value

    @classmethod
    def from_manifest(
        cls, fields: Mapping[str, object], *, model_execution: Mapping[str, object] | None = None
    ) -> "ModelConfig":
        """Migrate only inactive defaults. For ambiguous options supply model_execution from the same run.json."""
        data = dict(fields)
        for name in ("fsdp_explicit_prefetch", "enable_async_tensor_parallel"):
            if data.get(name) is False:
                del data[name]
        if data.get("ac_memory_budget") == 0.5:
            del data["ac_memory_budget"]
        model = cls.model_validate(data)
        validate_model_execution(model, fields, model_execution)
        return model

    @model_validator(mode="before")
    @classmethod
    def reject_retired_model_settings(cls, values: object) -> object:
        if isinstance(values, Mapping):
            advice = {
                "fsdp_explicit_prefetch": "TorchTitan chooses the FSDP prefetch chain from the parallel layout.",
                "ac_memory_budget": "TorchTitan 0.5 removed the partitioner. Choose ac_mode='selective' or 'full'.",
                "enable_async_tensor_parallel": "TitanInfra does not install the asynchronous TP transform.",
            }
            errors = [f"Remove model.{key}. {reason}" for key, reason in advice.items() if key in values]
            if errors:
                raise ValueError(" ".join(errors))
        return values

    @field_validator("dp_shard")
    @classmethod
    def validate_shard_degree(cls, value: int) -> int:
        if value != -1 and value < 1:
            raise ValueError(f"dp_shard={value} must be -1 for automatic sizing or a positive integer")
        return value

    @field_validator("pipeline_parallel_schedule")
    @classmethod
    def validate_schedule_name(cls, value: str) -> str:
        if not value or value.strip() != value:
            raise ValueError("pipeline_parallel_schedule requires a nonempty schedule name without surrounding spaces")
        return value

    @field_validator("kernel_impls", "lora_target_modules", "lora_trainable_modules")
    @classmethod
    def validate_module_names(cls, value: list[str] | None) -> list[str] | None:
        if value is not None:
            if any(not name or name.strip() != name for name in value):
                raise ValueError("expected nonempty names without surrounding spaces")
            if len(set(value)) != len(value):
                raise ValueError("duplicate module or kernel names are not allowed")
        return value

    def _overrides_default(self, name: str) -> bool:
        # Resolved manifests include inactive defaults. Reloading one must preserve its behavior.
        if name not in self.model_fields_set:
            return False
        return getattr(self, name) != type(self).model_fields[name].get_default(call_default_factory=True)

    @model_validator(mode="after")
    def validate_lora_config(self) -> "ModelConfig":
        if self.lora_rank is None:
            for name in ("lora_alpha", "lora_target_modules", "lora_trainable_modules", "lora_expert_adapter_layout"):
                if self._overrides_default(name):
                    raise ValueError(f"{name} requires a positive lora_rank, got lora_rank=None")
        if self.lora_expert_adapter_layout == "shared_outer" and not self.is_moe_model():
            raise ValueError(f"lora_expert_adapter_layout='shared_outer' requires MoE experts, got name={self.name!r}")
        return self

    @model_validator(mode="after")
    def validate_ep_config(self) -> "ModelConfig":
        validate_ep_backend(self.ep, self.ep_backend)
        if not self.is_moe_model():
            if self.ep > 1:
                raise ValueError(
                    f"ep={self.ep} requires a MoE model, got dense name={self.name!r}. Set ep=1 for dense models."
                )
            for name in ("moe_top_k", "moe_load_balance_coeff", "moe_aux_loss_coeff", "freeze_expert_bias"):
                if self._overrides_default(name):
                    raise ValueError(
                        f"{name}={getattr(self, name)!r} requires a MoE model, got dense name={self.name!r}"
                    )
        return self

    @model_validator(mode="after")
    def validate_kernel_impls(self) -> "ModelConfig":
        """Validate the model route independently of the launch device."""
        validate_kernel_selection(self)
        return self

    @model_validator(mode="after")
    def validate_dual_pipe_v_config(self) -> "ModelConfig":
        """Validate the supplied configuration."""
        if self.pipeline_parallel_schedule.lower() == "dualpipev":
            if self.pp == 1 or self.ep == 1:
                raise ValueError(
                    f"pipeline_parallel_schedule='dualpipev' requires pp>1 and ep>1, got pp={self.pp}, ep={self.ep}"
                )
            if self.ac_mode != "none":
                raise ValueError(
                    f"pipeline_parallel_schedule='dualpipev' requires ac_mode='none', got ac_mode={self.ac_mode!r}"
                )
        validate_pipeline_model(self)
        return self

    @model_validator(mode="after")
    def validate_family_options(self) -> "ModelConfig":
        family = self.family
        validate_context_parallel_model(self)
        validate_region_model(self)
        if self.cpu_offload and (self.tp > 1 or self.cp > 1):
            raise ValueError(
                f"model.cpu_offload=True requires model.tp=1 and model.cp=1 for CPU shard initialization, "
                f"got tp={self.tp}, cp={self.cp}"
            )
        if self.fsdp_unshard_in_current_stream and (
            family in {"kimi_vl", "kimi_k2_7"} or declares_multimodal_encoder(self)
        ):
            raise ValueError(
                "model.fsdp_unshard_in_current_stream=True requires a decoder without multimodal encoders. "
                f"Set it to False for model.name={self.name!r}."
            )
        if family in {"gemma4", "deepseek_v4"} and self.attn_backend != "flex":
            raise ValueError(
                f"model.name={self.name!r} uses sliding-window FlexAttention. "
                "Set model.attn_backend='flex'."
            )
        if family == "gemma4" and self.ep_backend != "standard":
            raise ValueError(
                f"model.name={self.name!r} uses the standard expert dispatcher. Set model.ep_backend='standard'."
            )
        # Some models inherit a bias without exposing its step size, including Kimi-VL.
        if family in {"gemma4", "qwen3", "qwen3_5", "gpt_oss"} and self.freeze_expert_bias:
            raise ValueError(
                f"model.name={self.name!r} has no expert selection bias. Set model.freeze_expert_bias=False."
            )
        if family == "gemma4" and self.fsdp_symm_mem_scope == "dense":
            raise ValueError(
                f"model.fsdp_symm_mem_scope='dense' cannot identify the custom MoE in model.name={self.name!r}. "
                "Use None for ordinary collectives or 'all' for all FSDP units."
            )
        if family == "gemma4" and self.tp > 1:
            raise ValueError(
                f"model.name={self.name!r} has no tensor-parallel layout for model.tp={self.tp}. "
                "Set model.tp=1. Disabling model.enable_sequence_parallel does not add that layout."
            )
        if self.freeze_router and family != "inkling2_loop":
            raise ValueError("freeze_router requires an Inkling-2 MoE router")
        resolve_coefficients(family, bias_gamma=self.moe_load_balance_coeff, aux_coeff=self.moe_aux_loss_coeff)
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
        return self

    @model_validator(mode="after")
    def validate_compute_precision(self) -> "ModelConfig":
        if self.dtype == "fp32" and self.param_dtype != "fp32":
            raise ValueError(
                "model.dtype='fp32' requires model.param_dtype='fp32'. "
                "Set model.param_dtype='fp32' or use model.dtype='bf16'."
            )
        return self

    @model_validator(mode="after")
    def warn_about_performance_and_precision(self) -> "ModelConfig":
        if self.ep > 1 and self.ep_backend == "standard":
            warnings.warn(
                f"ep={self.ep} with ep_backend='standard' uses NCCL AllToAll for expert communication. "
                "Benchmark alternative backends only on supported models and hardware.",
                UserWarning,
                stacklevel=2,
            )
        if self.dp_replicate > 1 and self.ep_backend != "standard":
            warnings.warn(
                f"dp_replicate={self.dp_replicate}, dp_shard={self.dp_shard}, ep={self.ep}, "
                f"ep_backend={self.ep_backend!r} uses expert communication within each replica "
                "and gradient synchronization across replicas.",
                UserWarning,
                stacklevel=2,
            )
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

    def is_moe_model(self) -> bool:
        """Prefer registered dimensions. A name hint alone cannot authorize a loader or matrix layout."""
        shape = decoder_shape(self)
        if shape is not None:
            return shape.experts > 0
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

    def torchtitan_reduce_dtype(self) -> Literal["float32", "bfloat16"]:
        """Return the gradient reduction dtype used by TorchTitan's FSDP policy."""
        return "float32" if self.reduce_dtype == "fp32" else "bfloat16"

    def torchtitan_seed_axes(self) -> list[str]:
        """CPU initialization needs a distinct stream per shard and identical streams across replicas."""
        return ["pp", "dp_shard"] if self.cpu_offload else ["pp"]

    def to_torchtitan_activation_checkpoint_config(self, *, allow_block_input_offload: bool = False):
        """To torchtitan activation checkpoint config."""
        from torchtitan.distributed.activation_remat import (
            DefaultActivationRematConfig,
            FullActivationRematConfig,
        )

        remat = region_remat_config(self, allow_offload=allow_block_input_offload)
        if remat is not None:
            return remat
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
        raise ValueError(f"未知 ac_mode: {self.ac_mode!r}")

    @property
    def use_mxfp8(self) -> bool:
        """Use mxfp8."""
        return self.dtype == "mxfp8"

    def to_torchtitan_parallelism_config(self):
        """Validate symmetric memory on the device selected for this worker."""
        # An externally restored model must not bypass dispatcher selection at EP1.
        validate_ep_backend(self.ep, self.ep_backend)
        if self.fsdp_symm_mem_scope is not None and "LOCAL_RANK" in os.environ:
            from titaninfra.utils.distributed import symmetric_memory_device

            with symmetric_memory_device():
                return self._build_parallelism_config()
        return self._build_parallelism_config()

    def _build_parallelism_config(self):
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
            fsdp_defer_gradient_reduction=self.fsdp_defer_gradient_reduction,
            fsdp_symm_mem_scope=self.fsdp_symm_mem_scope,
            fsdp_unshard_in_current_stream=self.fsdp_unshard_in_current_stream,
            enable_sequence_parallel=self.enable_sequence_parallel,
            pipeline_parallel_schedule=self.pipeline_parallel_schedule,
            num_pp_microbatches=self.num_pp_microbatches,
            pipeline_parallel_layers_per_stage=self.pipeline_parallel_layers_per_stage,
            pipeline_parallel_first_stage_less_layers=self.pipeline_parallel_first_stage_less_layers,
            pipeline_parallel_last_stage_less_layers=self.pipeline_parallel_last_stage_less_layers,
            pipeline_parallel_max_outstanding_sends=self.pipeline_parallel_max_outstanding_sends,
            pp_max_unsharded_active_stages=self.pp_max_unsharded_active_stages,
            pp_num_unshard_lookahead_factor=self.pp_num_unshard_lookahead_factor,
            context_parallel_load_balancer=load_balancer,
        )
