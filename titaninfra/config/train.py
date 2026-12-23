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
            "Cold-start calibration steps. Zero disables calibration. During calibration all parameter learning "
            "rates are zero while expert bias updates use an accelerated step size. Allow 100 to 200 steps for "
            "a cold start. A 50x multiplier may reduce this to 20 to 50 steps."
        ),
    )
    calibration_multiplier: float = Field(
        default=50.0,
        gt=0,
        description=(
            "Multiplier applied to moe_load_balance_coeff during calibration. The default 50x gives 0.05 for a "
            "base step size of 0.001. For domain adaptation, try 5x to 10x."
        ),
    )
    freeze_after: int | None = Field(
        default=None,
        ge=1,
        description=(
            "First optimizer step at which expert bias updates stop, counting from 1. Convert token budgets to "
            "steps in the recipe. None keeps updating throughout training, including after a DCP resume."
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
        default="strict", description=(
            "Grain end-of-stream policy. Require exact alignment, drop a partial final batch, cycle through "
            "epochs for a fixed step count or repeat each stream independently."
        )
    )
    grain_max_bytes: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Maximum raw input bytes per Grain window. None or zero selects 32 GiB for multimodal streams and 1 "
            "GiB for text only. This limit guards against oversized records. It applies independently to each "
            "window, so increasing prefetch_depth increases the data in flight without shrinking the window."
        ),
    )
    grain_max_pixels: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Maximum decoded pixels per Grain window. None or zero selects 1 Gi pixels for multimodal streams "
            "and 64 Mi pixels for text only. Like grain_max_bytes, this limit is independent of prefetch_depth."
        ),
    )
    grain_device_memory_budget: int = Field(
        default=DEFAULT_DEVICE_MEMORY_BUDGET,
        ge=1,
        description=(
            "Maximum bytes of local batches transferred to the GPU per rank and step, counting FP32 vision "
            "patches and token tensors. The 256 MiB default is separate from the per-window byte and pixel "
            "limits. In the Honey fixture at seq_len=2048, four rows with 6,596 patches each used about 81 MB."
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
            "Global batch size in rows. Use -1 to derive it from the initial data parallelism degree and local "
            "batch size. Grain multiplies the resolved size by seq_len for the input token budget per step and "
            "reuses the saved budget on resume."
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
            "AdamW uses decoupled weight decay. MuonAdamW applies Muon to eligible matrices and AdamW to other "
            "parameters. DistMuon uses FlexShard and Newton-Schulz for K3 with TP=1 or the explicit Mini Grain "
            "text SFT configuration with HSDP 2x4 and EP4."
        ),
    )
    lr: float = Field(
        ..., gt=0,
        description="Base learning rate for AdamW, including non-matrix parameters in MuonAdamW.",
    )
    beta1: float = Field(..., ge=0, le=1, description="Adam decay rate for the first moment.")
    beta2: float = Field(..., ge=0, le=1, description="Adam decay rate for the second moment.")
    eps: float = Field(..., gt=0, description="Adam denominator constant for numerical stability.")
    weight_decay: float = Field(..., ge=0, description="Weight decay coefficient.")
    optimizer_implementation: Literal[
        "fused", "foreach", "for-loop", "fused_opt_states_bf16"
    ] = Field(
        default="fused",
        description=(
            "Adam or AdamW implementation. 'fused' combines CUDA operations with state precision matching the "
            "parameters. 'foreach' batches operations across tensors. 'for-loop' iterates over tensors. "
            "'fused_opt_states_bf16' keeps FP32 parameters and BF16 states to reduce optimizer memory by about "
            "a third."
        ),
    )
    optimizer_state_dtype: Literal["fp32", "bf16"] = Field(
        ...,
        description=(
            "Storage precision for the Adam or AdamW first and second moments. 'fp32' keeps full precision. "
            "'bf16' requires ModelConfig.param_dtype='fp32' and selects fused_opt_states_bf16, saving about a "
            "third of optimizer memory."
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
        description=(
            "Base learning rate for eligible 2D Muon weights. The original Muon scaling convention typically "
            "uses 10 to 100 times the AdamW rate."
        ),
    )
    muon_momentum: float = Field(
        default=0.95, ge=0, lt=1,
        description="Exponential decay factor for Muon momentum.",
    )
    muon_nesterov: bool = Field(
        default=True,
        description="Use Nesterov momentum for Muon.",
    )
    muon_ns_steps: int = Field(
        default=5, ge=1, le=20,
        description="Number of Newton-Schulz iterations. Five is typically sufficient.",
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
        description="Decoupled weight decay coefficient for Muon.",
    )
    muon_min_ndim_size: int = Field(
        default=4096, ge=1,
        description="Minimum element count for an eligible 2D Muon parameter. Smaller matrices use AdamW.",
    )
    muon_include_router: bool = Field(
        default=False,
        description=(
            "Use Muon for MoE router gates. The default AdamW avoids disrupting softmax routing on small "
            "models. Moonlight (arXiv 2502.16982) reports higher singular-value entropy with Muon on large "
            "models. Evidence is limited to MoE models with at least 16B parameters."
        ),
    )
    muon_ns_dtype: Literal["bf16", "fp32"] = Field(
        default="bf16",
        description=(
            "Compute precision for Newton-Schulz iterations. The default 'bf16' matches the PyTorch and NVIDIA "
            "implementations. 'fp32' increases precision and compute cost."
        ),
    )
    muon_scale_factor: float = Field(
        default=1.0, gt=0,
        description=(
            "Scale the Muon update by this factor times sqrt(max(m, n)). The original setting is 1.0 with "
            "muon_lr=0.02. Moonlight and Kimi K2 use 0.2 to allow the same base learning rate as AdamW."
        ),
    )
    muon_gather_mode: bool = Field(
        default=False,
        description=(
            "Mini DistMuon requires True for full logical matrices. FlexShard assigns each dense matrix to one "
            "owner and preserves whole expert projections. In legacy MuonAdamW, True gathers 2D router, "
            "attention and dense weights across FSDP ranks before Newton-Schulz, then reshards the result. "
            "False uses the per-shard BlockMuon approximation. Expert parallelism already keeps complete 3D "
            "expert projections."
        ),
    )
    muon_qk_clip_tau: float | None = Field(
        default=None, gt=0,
        description=(
            "QK-Clip threshold for MuonAdamW. None disables clipping. After each optimizer update, rescale "
            "per-head query and key weights when the maximum attention logit exceeds this threshold. Typical "
            "values range from 30 to 100."
        ),
    )

    layer_lr_overrides: dict[str, float] | None = Field(
        default=None,
        description=(
            "Map parameter name patterns to learning rate multipliers. For example, {'router': 0.1, 'embed': "
            "0.01} matches names containing those terms. Mini MuonAdamW applies each multiplier to the "
            "scheduled rate of the owning optimizer."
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
            "Freeze parameters matching any name pattern by setting their learning rate multiplier to zero. For "
            "example, ['router'] prevents routing drift during SFT and ['router', 'embed'] also freezes "
            "embeddings."
        ),
    )

    warmup_steps: int = Field(
        default=200, ge=0,
        description="Number of learning rate warmup steps. Choose either warmup_steps or warmup_ratio.",
    )
    warmup_ratio: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "Fraction of total training steps for warmup, typically 0.05 to 0.1. When supplied, "
            "int(warmup_ratio * steps) takes precedence over warmup_steps."
        ),
    )
    min_lr_ratio: float = Field(
        ..., ge=0, le=1,
        description="Minimum learning rate as a fraction of the initial rate.",
    )
    lr_decay_type: Literal["cosine", "linear", "sqrt", "constant"] = Field(
        ...,
        description=(
            "Learning rate schedule after warmup. 'cosine' decays to min_lr_ratio times the base rate. 'linear' "
            "and 'sqrt' use linear and square-root decay. 'constant' keeps the base rate fixed."
        ),
    )
    decay_ratio: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Fraction of steps reserved for the final decay phase. None starts decay immediately after warmup. "
            "With 0.2, the rate stays constant after warmup and decays over the final 20% of steps. Typical CPT "
            "settings range from 0.1 to 0.3 (arXiv 2404.06395)."
        ),
    )
    max_grad_norm: float = Field(
        ..., ge=0, description="Global gradient clipping threshold. Zero clips gradients to zero on TorchTitan v0.5.0."
    )

    chunked_loss: bool = Field(
        default=False,
        description=(
            "Use TorchTitan's ChunkedLossWrapper to apply the language model head and cross-entropy loss to "
            "chunks of the final hidden states [B, L, D]. This avoids materializing all [B, L, V] logits at "
            "once and reduces peak logit memory by a factor of loss_num_chunks."
        ),
    )
    loss_num_chunks: int = Field(
        default=1,
        ge=1,
        description=(
            "Number of sequence chunks when chunked_loss is enabled. One keeps the sequence intact. Four to "
            "eight chunks typically reduce peak memory at the cost of more kernel launches."
        ),
    )
    # === NEFTune（Noisy Embedding Fine-Tuning）===
    neftune_noise_alpha: float | None = Field(
        default=None,
        gt=0,
        description=(
            "NEFTune noise strength. None disables noise. Training adds uniform noise scaled by alpha / sqrt(L "
            "* d) to embedding outputs to limit SFT overfitting. Typical values range from 5 to 15 (arXiv "
            "2310.05914)."
        ),
    )

    # === Checkpoint ===
    ckpt_subdir: str = Field(
        default="checkpoints",
        description="Checkpoint directory relative to dump_folder. Each save goes to dump_folder/ckpt_subdir/step-N.",
    )
    ckpt_interval: int = Field(default=500, ge=1, description="Optimizer steps between periodic checkpoint saves.")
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
            "Checkpoint path to resume from. Omit to pick up the latest checkpoint under "
            "dump_folder/ckpt_subdir. Set an explicit path to resume from another location."
        ),
    )
    initial_load_path: str | None = Field(
        default=None,
        description=(
            "Initial weights from a Hugging Face directory, a DCP checkpoint root or a specific step-N "
            "directory. Takes precedence over the Trainer's hf_ckpt_path. LoRA requires a checkpoint containing "
            "base weights."
        ),
    )
    initial_load_in_hf: bool = Field(
        default=False,
        description=(
            "Set True for Hugging Face safetensors at initial_load_path and False for DCP. The Trainer still "
            "detects the format of hf_ckpt_path automatically."
        ),
    )
    initial_load_model_only: bool | None = Field(
        default=None,
        description=(
            "Restore only model weights on initial load. None defaults to True for Hugging Face and False for "
            "DCP. LoRA requires True to keep the base optimizer state out of the adapter optimizer."
        ),
    )
    keep_latest_k: int = Field(
        default=3,
        ge=0,
        description=(
            "Number of recent checkpoints to retain. Zero keeps all checkpoints. Positive values must be at "
            "least two."
        ),
    )
    exclude_from_loading: list[str] = Field(
        default_factory=list,
        description=(
            "State keys to skip on checkpoint load. Supported keys are 'optimizer', 'lr_scheduler', "
            "'dataloader' and 'train_state'."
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
        description=(
            "Checkpoint write mode. Use 'disabled' for synchronous writes, 'async' for asynchronous writes or "
            "'async_with_pinned_mem' for asynchronous writes with pinned memory."
        ),
    )
    last_save_model_only: bool = Field(
        default=False,
        description="Save only model weights at the end of training, omitting optimizer state.",
    )
    last_save_in_hf: bool = Field(
        default=False,
        description=(
            "Also export final weights as Hugging Face safetensors for direct inference. Requires "
            "last_save_model_only=True and a local dump_folder."
        ),
    )
    export_dtype: str = Field(
        default="float32",
        description="Weight precision for the final Hugging Face export. Choose 'float16', 'bfloat16' or 'float32'.",
    )
    enable_first_step_checkpoint: bool = Field(
        default=False,
        description=(
            "Save a checkpoint after the first step to verify that storage is writable before a long run."
        ),
    )
    seed: int | None = Field(
        default=None,
        description=(
            "Base training seed passed to TorchTitan DebugConfig.seed for initialization and other random "
            "operations. None leaves it unset. Stream shuffling uses a separate shuffle_seed."
        ),
    )

    deterministic_training: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value,
        description="Enable TorchTitan's strict deterministic training algorithms. Requires an explicit training seed.",
    )

    log_interval: int = Field(default=10, ge=1, description="Training steps between log reports.")
    dump_folder: str = Field(default="./outputs", description="Directory for training outputs.")

    task_name: str | None = Field(
        default=None,
        description="Task name appended to checkpoint and output directories. None uses the default name.",
    )

    comm_init_timeout_seconds: int = Field(
        default=3600,
        gt=0,
        description=(
            "Process group initialization timeout in seconds, passed to TorchTitan "
            "CommConfig.init_timeout_seconds."
        ),
    )
    comm_train_timeout_seconds: int = Field(
        default=3600,
        gt=0,
        description=(
            "Training collective timeout in seconds. TorchTitan CommConfig.train_timeout_seconds overrides the "
            "launcher's NCCL_TIMEOUT. The default is 3600. Allow at least 1800 for first-step compilation on "
            "256 ranks."
        ),
    )

    shuffle: bool = Field(default=False, description="Shuffle records within each stream.")
    shuffle_seed: int = Field(
        default=9176, description=(
            "Data seed. Grain uses it to order streams in packed rows even when record shuffling is disabled."
        )
    )
    num_workers: int = Field(
        default=1, ge=0,
        description="DataLoader worker processes. Zero runs loading in the main process.",
    )
    persistent_workers: bool = Field(
        default=False,
        description="Keep worker processes alive between epochs when num_workers is positive.",
    )
    pin_memory: bool = Field(
        default=True,
        description=(
            "Stage batches in CUDA pinned memory to accelerate host-to-device transfers. Enabled by default for "
            "GPU training."
        ),
    )
    prefetch_factor: int | None = Field(
        default=None,
        ge=1,
        description="Number of batches prefetched per worker when num_workers is positive.",
    )
    prefetch_depth: int = Field(
        default=2,
        ge=1,
        le=64,
        description=(
            "Grain task or document windows in flight per rank, from 1 to 64. An explicit depth takes "
            "precedence over prefetch_factor. If both are omitted, use 2. Increasing depth can hide decoding "
            "and tokenization latency."
        ),
    )
    multimodal_worker_cpu_ratio: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "Ratio of CPU cores for media decoding to cores for tokenization. When both run on a rank, decoding "
            "gets floor(rank_cores * ratio / (1 + ratio)) cores and tokenization gets the remainder. With 21 "
            "cores and the default 1.0, this gives 10 and 11 cores respectively. Streams share these disjoint "
            "pools by task type. Split tasks rejoin per sample. Interleaved inputs and kimi_vl _kimi_chat jobs "
            "stay in the media pool. A single active pool gets all cores."
        ),
    )
    worker_cpu_cores: int | None = Field(
        default=None,
        ge=1,
        description=(
            "CPU cores per rank for data workers. None divides available host cores among local data-parallel "
            "ranks. Each rank gets a disjoint contiguous slice. The total must fit the host, and Grain requires "
            "num_workers <= worker_cpu_cores. Each pool runs at most one worker per assigned core."
        ),
    )
    image_decode_workers: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Image decoding threads for the legacy document iterator and generic token path. None uses min(8, "
            "cpu_count - 2). Grain uses worker processes controlled by num_workers, "
            "multimodal_worker_cpu_ratio, worker_cpu_cores and prefetch_depth. Text-only training ignores this "
            "setting."
        ),
    )
    image_decode_prefetch: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Maximum outstanding image decoding jobs for the legacy document iterator. Defaults to twice "
            "image_decode_workers. Grain uses prefetch_depth. Text-only training ignores this setting."
        ),
    )
    fsdp_gas_no_sync: bool = Field(
        default=False,
        description=(
            "Legacy compatibility setting. TorchTitan 0.5 automatically reduces gradients across data-parallel "
            "replicas on the final accumulation group. This field leaves that schedule and intra-shard "
            "reduce-scatter unchanged."
        ),
    )
    skip_corrupted_samples: bool = Field(
        default=True,
        description="Warn and skip corrupt samples when True. Raise an error when False.",
    )
    max_consecutive_errors: int = Field(
        default=10,
        ge=1,
        description="Maximum consecutive data errors tolerated before training stops.",
    )

    val_streams: list[StreamConfig] | None = Field(
        default=None,
        description="Validation streams using the training data backend and an independent validation cursor.",
    )
    eval_freq: int = Field(default=500, ge=1, description="Training steps between evaluations.")
    eval_steps: int = Field(
        default=-1,
        description="Steps per evaluation. Use a positive value with val_streams.",
    )

    # === Tokenizer ===
    tokenizer_path: str | None = Field(
        default=None,
        description="Local tokenizer path. If omitted, pass hf_ckpt_path to the Trainer.",
    )

    enable_wandb: bool = Field(default=False, description="Enable Weights & Biases logging.")
    wandb_project: str | None = Field(default=None, description="W&B project name.")
    wandb_entity: str | None = Field(default=None, description="W&B team or account name.")
    wandb_run_name: str | None = Field(default=None, description="Display name for the W&B run.")
    wandb_run_id: str | None = Field(default=None, description="W&B run identifier used when resuming.")
    wandb_tags: str | None = Field(default=None, description="Comma-separated tags for the W&B run.")
    wandb_notes: str | None = Field(default=None, description="Notes for the W&B run.")
    wandb_mode: str | None = Field(
        default="offline",
        description="W&B mode. Select 'offline', 'dryrun' or 'online'.",
    )

    moe_bias_schedule: MoEBiasSchedule | None = Field(
        default=None,
        description=(
            "MoE bias schedule for calibration and final freezing. Calibration adapts expert bias during "
            "continued pretraining or domain transfer. freeze_after fixes routing biases near the end of "
            "training to match inference. None disables the schedule."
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
