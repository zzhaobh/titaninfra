"""Optimizer, scheduler, runtime, and checkpoint configuration.

TrainConfig is shared by ordinary training and RL. Choose an optimizer and a
scheduler with exactly one warmup input."""

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, TypedDict

from pydantic import Field, PrivateAttr, ValidationError, field_validator, model_serializer, model_validator

from titaninfra.config._base import ConfigModel
from titaninfra.config._dist_muon import resolve_dist_muon_ctas
from titaninfra.config._execution import GraphMode, resolve_execution
from titaninfra.config.data import StreamConfig, _check_mix_request
from titaninfra.config.diagnostics import BlockMetricsConfig
from titaninfra.config.monitoring import LoggingConfig
from titaninfra.config.mtp import (
    DSparkConfig,
    MTPConfig,
    resolve_training_request,
    serialize_training_request,
)
from titaninfra.config.optimizer import AdamWConfig, DistMuonConfig, MuonAdamWConfig
from titaninfra.config.schedule import apply_schedule, merge_schedule_update, resolve_schedule
from titaninfra.config.scheduler import (
    ConstantSchedulerConfig,
    CosineSchedulerConfig,
    LinearSchedulerConfig,
    SqrtSchedulerConfig,
)
from titaninfra.config.vision_training import VisionTrainingConfig
from titaninfra.data.budget import DEFAULT_DEVICE_MEMORY_BUDGET

if TYPE_CHECKING:
    from titaninfra.config.model import ModelConfig

RETIRED_DATA_OPTIONS = frozenset({"predownload", "shuffle_block_size", "shuffle_algo", "epoch_size_margin"})
_UNUSED_LOADER_OPTIONS = frozenset({
    "persistent_workers", "pin_memory", "image_decode_workers", "image_decode_prefetch",
    "skip_corrupted_samples", "max_consecutive_errors",
})
_RETIRED_WORKER_OPTIONS = frozenset({"num_workers", "worker_cpu_cores", "multimodal_worker_cpu_ratio"})
_PROBES = ("moe_health", "sv_entropy", "weight_norm")
_GRAIN_LIMITS = ("grain_device_memory_budget", "grain_checkpoint_hash_workers", "grain_max_bytes", "grain_max_pixels")


def _check_saved_worker_options(data: Mapping[str, Any]) -> None:
    """Check the old serialized values before discarding host-specific limits."""
    workers = data.get("num_workers", 0)
    if type(workers) is not int or not 0 <= workers <= 64:
        raise ValueError("Invalid saved train.num_workers")
    cores = data.get("worker_cpu_cores")
    if cores is not None and (type(cores) is not int or cores < 1):
        raise ValueError("Invalid saved train.worker_cpu_cores")
    ratio = data.get("multimodal_worker_cpu_ratio", 1.0)
    if type(ratio) not in (int, float) or not 0 < ratio < float("inf"):
        raise ValueError("Invalid saved train.multimodal_worker_cpu_ratio")


def _discard_saved_worker_options(data: dict[str, Any], *, allow_limits: bool) -> None:
    """Discard valid archived hints. Leave active options on pool-less runs for rejection."""
    _check_saved_worker_options(data)
    if allow_limits:
        for key in _RETIRED_WORKER_OPTIONS:
            data.pop(key, None)
    else:
        if data.get("num_workers") == 0:
            del data["num_workers"]
        if data.get("worker_cpu_cores") is None:
            data.pop("worker_cpu_cores", None)


def _validate_grain_checkpoint(async_checkpoint: str, exclude_from_loading: list[str]) -> None:
    """Check the checkpoint settings shared by native Grain recipes and archived replays."""
    if async_checkpoint != "disabled":
        raise ValueError("Grain requires synchronous full checkpoints")
    if exclude_from_loading:
        raise ValueError("Grain requires full checkpoint state; only the Ascend smoke RoPE override is allowed")


def compile_freeze_patterns(patterns: list[str] | tuple[str, ...]) -> list[re.Pattern[str]]:
    """Compile standalone name searches, including rules edited in place after validation."""
    compiled = []
    for index, pattern in enumerate(patterns):
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"train.freeze_params[{index}] requires a nonempty regular expression")
        try:
            compiled.append(re.compile(pattern))
        except (re.error, OverflowError) as error:
            raise ValueError(f"Invalid train.freeze_params[{index}] regular expression {pattern!r}: {error}") from error
    return compiled


class MoEBiasSchedule(ConfigModel):
    """Calibration and freeze boundaries measured in optimizer updates."""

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
            "base step size of 0.001. A nondefault multiplier requires positive calibration_steps and "
            "an unfrozen expert bias."
        ),
    )
    freeze_after: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Last optimizer step with active expert bias updates, counting from 1. A value of K freezes "
            "the bias at step K+1. Omit this setting if the model already freezes expert bias."
        ),
    )

    @model_validator(mode="after")
    def _require_calibration_for_multiplier(self) -> Self:
        default = type(self).model_fields["calibration_multiplier"].default
        if not self.calibration_steps and self.calibration_multiplier != default:
            raise ValueError(
                f"calibration_multiplier={self.calibration_multiplier} requires calibration_steps > 0. "
                "Omit the multiplier when calibration_steps=0."
            )
        return self


def _explicit_inputs(model: ConfigModel) -> dict[str, Any]:
    """Preserve explicitly set defaults even when a serializer omits them."""
    return {
        key: _explicit_inputs(value) if isinstance(value := getattr(model, key), ConfigModel) else value
        for key in model.model_fields_set
    }


class _TrainLogging(LoggingConfig):
    """Keep run identity editable and validate schedule edits through the parent."""

    def __setattr__(self, name, value):
        if name == "save_weights":
            raise AttributeError("update logging.save_weights via TrainConfig.model_copy")
        super().__setattr__(name, value)


class TrainConfig(ConfigModel):
    """Training, input scheduling, validation and checkpoint configuration."""

    receives_rollouts: ClassVar[bool] = False
    _requires_loss_token_cursor: bool = PrivateAttr(default=False)

    @property
    def requires_loss_token_cursor(self) -> bool:
        """A verified historical manifest must resume its original supervision-based cursor."""
        return self._requires_loss_token_cursor

    speculative: DSparkConfig | MTPConfig | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Train native MTP heads or an independent DSpark decoder. Configure generation separately.",
    )
    mtp: MTPConfig | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Historical spelling of speculative. Omit when using the typed request.",
    )
    data_loading: Literal["streaming", "full_preload"] = Field(
        default="streaming",
        description=(
            "Omit for offline training and validation to read indexed Grain windows. The explicit "
            "'streaming' spelling is supported. 'full_preload' is being retired. Omit this field "
            "for RL, which takes batches directly from rollout."
        ),
    )

    @property
    def uses_grain(self) -> bool:
        """Only ordinary streaming jobs create a Grain reader."""
        return not self.receives_rollouts and self.data_loading == "streaming"

    mix_unit: Literal["row", "input_tokens"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Omit to inherit the saved unit on resume (row for legacy cursors). Fresh runs with multiple "
            "training streams all setting proportion target nonpadding input shares (input_tokens). "
            "Set row for packed-row sampling. Label masks do not determine input shares. "
            "Omit for choose/repeat, which select records before packing. Switching units requires a fresh cursor."
        ),
    )
    grain_budget_policy: Literal["exact", "cumulative"] = Field(
        default="exact",
        description=(
            "For packed Grain, exact requires the input token target at each update. cumulative carries "
            "the surplus or deficit across updates and rounds to whole rows or complete groups. "
            "When grouping, take at least one group. Add the next feasible group only if the deficit "
            "exceeds half its actual nonpadding input tokens. Ties favor fewer groups. Fixed record "
            "batches keep their counts. Fresh strict full_sample message quotas (choose or repeat) "
            "default to cumulative when steps and this field are both omitted."
        ),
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
    grain_end_policy: Literal["strict", "drop_last", "infinite"] = Field(
        default="strict", description=(
            "strict never wraps. Finite cumulative full_sample quotas spread measured inputs over planned "
            "updates and reserve remaining rows for the last update. drop_last discards a partial final "
            "batch with exact budgeting. With explicit steps, infinite restarts an exhausted stream on "
            "the same draw, retaining cumulative input counts. Exact hard_truncate text fills each row "
            "across passes. Cumulative grouping applies when a full group fits the budget."
        )
    )

    @property
    def exact_grain_loop(self) -> bool:
        """Potential full text rows. The bound streams must also pass grain_full_row_layout."""
        return (
            self.uses_grain and "steps" in self.model_fields_set and self.grain_budget_policy == "exact"
            and self.grain_end_policy == "infinite"
        )

    # A previously verified manifest may pin a non-default probe size.
    _grain_planner_window: int = PrivateAttr(default=16)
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
            "Grain only. Maximum bytes transferred to the GPU per rank and step, counting FP32 vision "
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
            "Row capacity per microbatch on each data-parallel rank. A complete Grain microbatch group has "
            "DP * local_batch_size * model.num_pp_microbatches row slots across ranks. Executing fewer rows "
            "must preserve the examples in the update. In RL the local "
            "packing capacity is local_batch_size * seq_len tokens. The algorithm controls the prompt count."
        ),
    )
    global_batch_size: int = Field(
        default=-1, strict=True, ge=-1,
        description=(
            "The unit depends on the recipe. With a positive value, packed Grain targets "
            "global_batch_size * seq_len nonpadding input tokens per optimizer update. "
            "The actual row count can vary with cumulative budgeting. Use -1 for one group's capacity on "
            "a fresh run or the saved token budget on resume. Record-based no_pack requires a positive "
            "multiple of DP * local_batch_size records per update, independent of row width. "
            "In RL, -1 derives nominal rollout slots "
            "from num_prompts_per_step * group_size. "
            "An explicit positive value must match. Zero is invalid."
        ),
    )
    seq_len: int = Field(
        ..., ge=1,
        description=(
            "Maximum input tokens per training row after the next-token shift. Width affects the packed "
            "Grain token budget. It neither enables packing nor establishes document isolation. "
            "In RL it must fit the full prompt and response, "
            "including any larger environment context, and be divisible by algorithm.num_loss_chunks."
        ),
    )
    steps: int = Field(
        default=100, ge=1,
        description=(
            "Total main optimizer updates across runs. Extra Grain microbatch groups within one update "
            "do not advance the schedule. Set steps explicitly for proportion or streams without quotas. "
            "Omit for choose/repeat to infer the count from packing. Cumulative quotas require omission. "
            "Screened image GRPO counts prompt draws here, including empty draws."
        ),
    )

    optimizer: AdamWConfig | MuonAdamWConfig | DistMuonConfig = Field(
        discriminator="name",
        description=(
            "AdamWConfig uses fused updates by default. MuonAdamWConfig selects matrices by size. "
            "Prefer DistMuonConfig for new distributed Muon runs on supported Kimi and Mini layouts. "
            "The optimizer owns base learning rates, "
            "moment precision, implementation, matrix settings and ordered layer rate overrides."
        ),
    )
    scheduler: CosineSchedulerConfig | LinearSchedulerConfig | SqrtSchedulerConfig | ConstantSchedulerConfig = Field(
        discriminator="name",
        description=(
            "Learning rate schedule for the main optimizer. Grain advances it once per optimizer update. "
            "Set exactly one of warmup_steps and warmup_ratio. For warmup-stable-decay (WSD), choose "
            "cosine, linear or sqrt and set decay_ratio to reserve a final decay window. Each parameter "
            "group keeps its own base LR. Constant holds the base LR after warmup."
        ),
    )
    vision_training: VisionTrainingConfig | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Per-stage backbone and connector controls for a model with declared vision parameters. "
            "Ordinary training requires streaming message SFT with a supported vision adapter and AdamW. "
            "SFT trains both groups by default. RL requires both groups frozen until "
            "weight publication is verified. A positive finite multiplier scales the scheduled AdamW LR. "
            "Omit this option to preserve the original optimizer and checkpoint layout."
        ),
    )
    freeze_params: list[str] | None = Field(
        default=None,
        description=(
            "Search parameter names with Python regular expressions, for example ['router|embed']. "
            "Supported dense Grain AdamW runs require each pattern to match, including all aliases of tied weights. "
            "Frozen parameters have no gradients, clipping or optimizer state. Keep the same rules on resume. "
            "Verified historical zero-LR groups retain their gradients and optimizer state. "
            "RL requires each rule to match and freezes parameters before optimizer creation, treating standard "
            "vision roots as alternatives across model families. Grain vision models require exact supported roots."
        ),
    )

    max_grad_norm: float = Field(
        ..., ge=0, description="Global gradient clipping threshold. Zero clips gradients to zero on TorchTitan v0.5.0."
    )

    chunked_loss: bool = Field(
        default=False,
        description=(
            "Ordinary training only. Use TorchTitan's ChunkedLossWrapper to apply the LM head and CE loss to "
            "chunks of the final hidden states [B, L, D]. This avoids materializing all [B, L, V] logits at "
            "once and reduces peak logit memory by a factor of loss_num_chunks."
        ),
    )
    loss_num_chunks: int = Field(
        default=1,
        ge=1,
        description=(
            "Keep 1 unless chunked_loss=True. Four to eight chunks typically reduce peak memory at the "
            "cost of more kernel launches. For RL, use algorithm.num_loss_chunks instead."
        ),
    )
    # === NEFTune（Noisy Embedding Fine-Tuning）===
    neftune_noise_alpha: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "NEFTune strength for ordinary training. RL requires None. Adds uniform noise scaled by alpha / sqrt(L "
            "* d) to embedding outputs to limit SFT overfitting. Typical values range from 5 to 15 (arXiv "
            "2310.05914)."
        ),
    )

    # === Checkpoint ===
    ckpt_subdir: str = Field(
        default="checkpoints",
        description="Checkpoint directory relative to dump_folder. Each save goes to dump_folder/ckpt_subdir/step-N.",
    )
    ckpt_interval: int = Field(
        default=500, strict=True, ge=1,
        description="Optimizer steps between periodic checkpoint saves.",
    )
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
        default=3, strict=True,
        ge=0,
        description=(
            "Number of recent checkpoints to retain. Zero keeps all checkpoints. Positive values must be at "
            "least two."
        ),
    )
    exclude_from_loading: list[Literal["optimizer", "lr_scheduler", "dataloader", "train_state"]] = Field(
        default_factory=list,
        description=(
            "State keys to skip on checkpoint load. Supported keys are 'optimizer', 'lr_scheduler', "
            "'dataloader' and 'train_state'."
        ),
    )

    @property
    def ascend_smoke(self) -> bool:
        return (
            self.uses_grain
            and self.use_torchtitan_npu
            and self.torchtitan_overrides == ["torchtitan_npu.override.common.rope.workaround"]
            and self.freeze_params == ["vision_encoder"]
            and (self.optimizer.name, self.optimizer.implementation) == ("AdamW", "for-loop")
            and (self.steps, self.seq_len, self.local_batch_size, self.global_batch_size) == (2, 64, 1, 2)
            and self.exact_grain_loop
            and not (self.val_streams or self.chunked_loss or self.moe_bias_schedule)
            and not self.optimizer.layer_lr_overrides
        )

    @field_validator("mix_unit", mode="before")
    @classmethod
    def _current_mix_unit(cls, value: Any) -> Any:
        _check_mix_request(value)
        return value

    @field_validator("global_batch_size", "eval_steps")
    @classmethod
    def _positive_or_auto(cls, value: int) -> int:
        if value == 0:
            raise ValueError("expected -1 or a positive integer")
        return value

    @field_validator("exclude_from_loading", mode="before")
    @classmethod
    def _parse_exclude_from_loading(cls, v):
        """Parse and normalize the input."""
        if isinstance(v, str):
            return [x.strip() for x in v.split(",")]
        return v

    async_checkpoint: Literal["disabled", "async", "async_with_pinned_mem"] = Field(
        default="disabled",
        description=(
            "Checkpoint write mode. Use 'disabled' for synchronous writes, 'async' for asynchronous writes or "
            "'async_with_pinned_mem' for asynchronous writes with pinned memory."
        ),
    )
    last_save_model_only: bool = Field(
        default=False,
        description=(
            "Export only model weights at the last step. DCP exports go to checkpoints/exports/step-N "
            "and cannot resume training. Periodic checkpoints keep the full state."
        ),
    )
    last_save_in_hf: bool = Field(
        default=False,
        description=(
            "Export the final model as Hugging Face safetensors. Requires last_save_model_only=True and a "
            "local dump_folder. Grain replaces the final training checkpoint with export/hf and keeps "
            "earlier periodic checkpoints intact."
        ),
    )
    export_dtype: Literal["float16", "bfloat16", "float32"] = Field(
        default="float32",
        description="Weight precision for final DCP model-only and Hugging Face exports.",
    )
    enable_first_step_checkpoint: bool = Field(
        default=False, strict=True,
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
        description=(
            "Enable TorchTitan's strict deterministic algorithms. Requires an explicit training seed. "
            "Grain also initializes Python and NumPy from the worker's effective Torch seed. "
            "Full Grain recovery restores the saved random states."
        ),
    )

    log_interval: int = Field(default=10, strict=True, ge=1, description="Training steps between log reports.")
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
    prefetch_depth: int = Field(
        default=2,
        ge=1,
        le=64,
        description=(
            "Grain windows in flight per producer within a step, from 1 to 64. Grain allocates workers "
            "automatically. Each window has its own byte and pixel budgets, so deeper prefetching increases memory use."
        ),
    )
    accelerator_graph: GraphMode = Field(
        default="auto",
        description=(
            "Capture forward and backward execution automatically, turn capture off, capture all groups "
            "together or replay one uniform group at a time. Graphs trade memory and startup cost for fewer launches."
        ),
    )
    preprocess_microbatch_groups_lazily: bool = Field(
        default=False,
        strict=True,
        description=(
            "Preprocess one microbatch group at a time to reduce peak memory. Requires eager execution. "
            "Automatic graph selection disables capture when this option is enabled."
        ),
    )

    val_streams: list[StreamConfig] | None = Field(
        default=None,
        description="Validation streams using the training data loading mode and an independent validation cursor.",
    )
    eval_freq: int = Field(default=500, ge=1, description="Training steps between evaluations.")
    eval_steps: int = Field(
        default=-1,
        ge=-1,
        description=(
            "Steps per evaluation. Use -1 for no step limit. Configuring val_streams requires a positive value."
        ),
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
    wandb_mode: Literal["offline", "dryrun", "online", "disabled"] | None = Field(
        default="offline",
        description=(
            "W&B mode. Select 'offline', 'dryrun', 'online' or 'disabled'. None inherits the environment "
            "setting."
        ),
    )

    moe_bias_schedule: MoEBiasSchedule | None = Field(
        default=None,
        description=(
            "MoE bias schedule for calibration and final freezing. Calibration adapts expert bias during "
            "continued pretraining or domain transfer. freeze_after fixes routing biases near the end of "
            "training to match inference. Without bias feedback only zero-LR calibration is available. "
            "RL requires None, which disables the schedule."
        ),
    )

    @property
    def block_metrics(self) -> BlockMetricsConfig:
        """Use the same effective switch in the loader and the training engine."""
        probes = self.logging.diagnostics
        if self.logging.enabled and probes is not None:
            return probes.block_metrics
        return BlockMetricsConfig()

    @classmethod
    def from_manifest(cls, fields: Mapping[str, Any]) -> Self:
        """Read a historical train section without reopening retired recipe options.

        Discard only known historical defaults and retired controls. Validate
        the remainder as a current recipe.
        """
        from titaninfra.config._monitoring_manifest import migrate_monitoring
        from titaninfra.config._optimizer_manifest import migrate_optimization

        data = migrate_monitoring(fields)
        # The caller authenticates the original manifest before we normalize a copy.
        # A saved RL recipe could name the inline backend even though it ran no loader.
        if "data_backend" in data:
            if "data_loading" in data:
                raise ValueError("saved train contains both data_backend and data_loading")
            old = data.pop("data_backend")
            if old not in ("grain", "in_memory", "torchtitan"):
                raise ValueError(f"unknown saved train.data_backend {old!r}")
            if cls.receives_rollouts:
                if old == "grain":
                    raise ValueError("saved train.data_backend='grain' is incompatible with RL rollout batches")
            else:
                data["data_loading"] = "streaming" if old == "grain" else "full_preload"
        for key in ("encoder_mode", "chat_template", "train_on_inputs"):
            data.pop(key, None)
        for key in _UNUSED_LOADER_OPTIONS:
            data.pop(key, None)
        grain = not cls.receives_rollouts and data.get("data_loading", "streaming") == "streaming"
        old_inline = fields.get("data_backend") in ("in_memory", "torchtitan")
        _discard_saved_worker_options(data, allow_limits=grain or old_inline)
        if old_inline:
            for key in ("prefetch_factor", "prefetch_depth", *_GRAIN_LIMITS):
                data.pop(key, None)
        elif cls.receives_rollouts and "data_loading" not in fields and _UNUSED_LOADER_OPTIONS.intersection(fields):
            # Before loader selection was recorded, full RL exports carried
            # these inactive defaults. Keep the exact historical types.
            for key, default in (("num_workers", 1), ("prefetch_depth", 2), ("multimodal_worker_cpu_ratio", 1.0)):
                if type(data.get(key)) is type(default) and data[key] == default:
                    del data[key]
        if data.get("fsdp_gas_no_sync") is False:
            del data["fsdp_gas_no_sync"]
        # Earlier serializers emitted null even for runs without a worker pool.
        # Leave active aliases on non-Grain runs for the normal rejection.
        factor = data.get("prefetch_factor")
        if factor is None:
            data.pop("prefetch_factor", None)
        elif grain:
            if type(factor) is not int or not 1 <= factor <= 64 or data.get("prefetch_depth", factor) != factor:
                raise ValueError("Invalid or conflicting saved prefetch_factor and prefetch_depth")
            del data["prefetch_factor"]
            data.setdefault("prefetch_depth", factor)
        window = data.pop("grain_planner_window", 16)
        if "grain_planner_window" in fields and (not grain or type(window) is not int or not 1 <= window <= 1024):
            raise ValueError("Invalid saved grain_planner_window")
        data = migrate_optimization(data)
        # A disabled wrapper never used this count. Preserve active counts and
        # let invalid types or nonpositive values go through normal validation.
        chunks = data.get("loss_num_chunks")
        if data.get("chunked_loss", False) is False and type(chunks) is int and chunks > 1:
            del data["loss_num_chunks"]
        # Restore only the obligation to match the cursor. A new recipe
        # cannot request this retired unit, even by exporting the manifest.
        legacy_mix = not cls.receives_rollouts and data.get("mix_unit") == "loss_tokens"
        if legacy_mix:
            del data["mix_unit"]
        train = cls.model_validate(data)
        train._grain_planner_window = window
        if legacy_mix:
            train._requires_loss_token_cursor = True
        return train

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        result = super().model_copy(update=update, deep=deep)
        if result.uses_grain:
            result._grain_planner_window = self._grain_planner_window
        if self.requires_loss_token_cursor:
            if result.mix_unit is not None:
                raise ValueError(
                    "train.mix_unit conflicts with the saved loss_tokens cursor. "
                    "Start a new recipe with a fresh cursor to switch units."
                )
            # ConfigModel revalidates edits from explicit public fields.
            result._requires_loss_token_cursor = True
        return result

    def _updated_fields(self, update: Mapping[str, Any]) -> dict[str, Any]:
        # Only a complete manifest may carry provenance. An edit must express
        # inheritance by setting the probe's own interval to None.
        logging = update.get("logging")
        if isinstance(logging, Mapping) and "_inherited_intervals" in logging:
            raise ValidationError.from_exception_data(
                type(self).__name__,
                [
                    {
                        "type": "extra_forbidden",
                        "loc": ("logging", "_inherited_intervals"),
                        "input": logging["_inherited_intervals"],
                    }
                ],
            )
        # Reconcile the schedule and the scalar mirrors in the same edit.
        nested = {
            key: value for key, value in update.items()
            if key != "logging"
            and isinstance(self.__dict__.get(key), ConfigModel)
            and isinstance(value, dict)
        }
        try:
            data = super()._updated_fields(nested)
        except ValidationError as exc:
            choices = {"optimizer", "scheduler"}
            if len(update) == 1 or exc.errors()[0]["loc"][0] not in choices:
                raise
            # A child rejected its partial edit before the parent could report sibling errors.
            # Rebuild only the failed request as constructor input. Successful edits must
            # retain implicit tags and defaults in the original model_fields_set.
            data = super()._updated_fields({key: value for key, value in nested.items() if key not in choices})
            for key in choices.intersection(nested):
                current = getattr(self, key)
                patch = nested[key]
                if patch.get("name", current.name) == current.name:
                    patch = {"name": current.name, **current._updated_fields(patch)}
                data[key] = patch
        if "logging" in data or self.logging.model_fields_set:
            data["logging"] = _explicit_inputs(self.logging)
        return merge_schedule_update(data, {key: value for key, value in update.items() if key not in nested})

    @model_serializer(mode="wrap")
    def _serialize_recipe(self, handler, info):
        # Editing the run identity on the default child does not mark its parent.
        # Give Pydantic that provenance on a copy so include/exclude still apply.
        source = self
        if info.exclude_unset and "logging" not in self.model_fields_set and self.logging.model_fields_set:
            source = self.model_copy()
            source.model_fields_set.add("logging")
        values = handler(source)
        serialize_training_request(source, values)
        filtered = info.exclude_unset or info.exclude_defaults or info.exclude or info.include
        if "logging" in values:
            # Historical unscheduled recipes omit the default save switch.
            if not filtered and self.logging.checkpoint is None and self.logging.save_weights:
                values["logging"].pop("save_weights", None)
        sensitive = {"data_loading", "steps", "prefetch_depth", "grain_device_memory_budget"}
        # An unrequested scalar default has no matching nested value to rebase
        # on reload. Serializing it would turn a first nested edit into a conflict.
        if self.uses_grain and "steps" not in self.model_fields_set:
            # Finite message quotas resolve the omitted budget at stream binding.
            sensitive.add("grain_budget_policy")
        if self.logging.metrics is None:
            sensitive.add("log_interval")
        if self.logging.checkpoint is None:
            sensitive.update(("ckpt_interval", "enable_first_step_checkpoint", "keep_latest_k"))
        if self.logging.wandb is None:
            sensitive.update(("enable_wandb", "wandb_mode"))
        if self.logging.archive_project is None:
            sensitive.add("wandb_project")
        if self.logging.scheduled:
            # Keep the full resolved recipe replayable as TrainConfig. In
            # particular, do not enable independent dispatch for checkpoint-only
            # recipes, and keep sparse exports suitable for nested overrides.
            if "logging" in values and not filtered:
                resolved = resolve_schedule(self, effective=False).model_dump(mode=info.mode)
                for key in {"metrics", "diagnostics", "checkpoint"} & values["logging"].keys():
                    values["logging"][key] = resolved[key]
                if (probes := self.logging.diagnostics) is not None:
                    # Keep the complete effective policy for readers of resolved_config.json.
                    # An explicit child period can equal its parent's value, so equality
                    # alone cannot recover inheritance when editing a restored recipe.
                    inherited = [
                        name for name in _PROBES
                        if getattr(probes, name).interval is None
                    ]
                    if inherited:
                        values["logging"]["_inherited_intervals"] = inherited
                if "checkpoint" in values["logging"]:
                    # Preserve both sides of the switch for later single-path edits.
                    values["logging"]["save_weights"] = resolved["checkpoint"]["enabled"]
        if self.grain_trim_alignment is None:
            values.pop("grain_trim_alignment", None)
        for key in sensitive - self.model_fields_set:
            values.pop(key, None)
        return values

    @property
    def grain_phased(self) -> bool:
        return (
            self.uses_grain
            and self.grain_budget_policy == "cumulative"
            and self.grain_end_policy == "strict"
            and "steps" not in self.model_fields_set
            and getattr(self.moe_bias_schedule, "calibration_steps", 0) > 0
        )

    def validate_optimizer_precision(self, param_dtype: str) -> None:
        """Check the model's master weights when pairing ordinary or RL training settings."""
        if self.optimizer.state_dtype == "bf16" and param_dtype != "fp32":
            raise ValueError(
                "train.optimizer.state_dtype='bf16' requires ModelConfig.param_dtype='fp32'; "
                f"got param_dtype={param_dtype!r}."
            )

    @model_validator(mode="before")
    @classmethod
    def _handle_legacy_fields(cls, values: Any) -> Any:
        """Normalize documented aliases without turning defaults into explicit inputs."""
        if not isinstance(values, Mapping):
            return values
        values = dict(values)
        if "fsdp_gas_no_sync" in values:
            raise ValueError(
                "Remove train.fsdp_gas_no_sync. Replica synchronization is automatic. "
                "model.fsdp_defer_gradient_reduction controls a separate FSDP reduction."
            )
        stale = values.keys() & (RETIRED_DATA_OPTIONS | _UNUSED_LOADER_OPTIONS)
        if stale:
            raise ValueError(f"Remove retired data options {sorted(stale)} from TrainConfig.")
        if stale_workers := values.keys() & (_RETIRED_WORKER_OPTIONS | {"grain_worker_limit"}):
            names = ", ".join(f"train.{key}" for key in sorted(stale_workers))
            raise ValueError(f"Remove {names}. Grain allocates workers automatically.")
        if "data_backend" in values:
            raise ValueError(
                "Remove train.data_backend. Use train.data_loading for ordinary training and omit it for RL."
            )
        if "prefetch_factor" in values:
            raise ValueError("Remove train.prefetch_factor. Use train.prefetch_depth for Grain.")
        if "grain_planner_window" in values:
            raise ValueError("Remove train.grain_planner_window. Grain manages the planning window internally.")
        if cls.receives_rollouts and "data_loading" in values:
            raise ValueError("RL receives rollout batches directly. Omit train.data_loading.")
        if "ckpt_dir" in values:
            old = values.pop("ckpt_dir")
            if "ckpt_subdir" in values and values["ckpt_subdir"] != old:
                raise ValueError("conflicting ckpt_dir and ckpt_subdir. Specify only ckpt_subdir.")
            values["ckpt_subdir"] = old

        if "diagnostics" in values:
            raise ValueError("Move train.diagnostics to train.logging.diagnostics, profiling or rl.")
        return values

    @field_validator("logging", mode="before")
    @classmethod
    def _training_logging(cls, value: Any) -> _TrainLogging:
        if isinstance(value, LoggingConfig):
            value = _explicit_inputs(value)
        if not isinstance(value, Mapping) or "_inherited_intervals" not in value:
            return _TrainLogging.model_validate(value)

        # Only full TrainConfig exports carry this metadata. Validate the complete
        # typed policy before removing the redundant intervals from a fresh copy.
        inputs = dict(value)
        inherited = inputs.pop("_inherited_intervals")
        if not isinstance(inherited, list) or not inherited or inherited != [n for n in _PROBES if n in inherited]:
            raise ValueError("invalid _inherited_intervals in resolved logging configuration")
        diagnostics = _TrainLogging.model_validate(inputs).diagnostics
        if (
            diagnostics is None
            or any(getattr(diagnostics, name).interval is None for name in _PROBES)
            or inputs["diagnostics"] != (policy := diagnostics.model_dump())
        ):
            raise ValueError("_inherited_intervals requires the complete resolved logging.diagnostics policy")
        for name in inherited:
            if policy[name].pop("interval") != diagnostics.interval:
                raise ValueError(f"_inherited_intervals requires {name}.interval to equal logging.diagnostics.interval")
        return _TrainLogging.model_validate({**inputs, "diagnostics": policy})

    @field_validator("freeze_params")
    @classmethod
    def _validate_freeze_patterns(cls, patterns: list[str] | None) -> list[str] | None:
        if patterns:
            compile_freeze_patterns(patterns)
        return patterns

    def validate_qk_clip(self, model: "ModelConfig") -> None:
        """Check the projection family before building an optimizer or opening a run."""
        if not isinstance(self.optimizer, MuonAdamWConfig) or self.optimizer.muon_qk_clip_tau is None:
            return
        family = model.family.removesuffix("_titaninfra")
        if family == "kimi_k2_7":
            raise ValueError(
                f"train.optimizer.muon_qk_clip_tau would duplicate native QK-Clip on model.name={model.name!r}. "
                "Set train.optimizer.muon_qk_clip_tau=None to keep the native hook."
            )
        if family == "deepseek_v4":
            raise ValueError(
                f"train.optimizer.muon_qk_clip_tau is unsupported for model.name={model.name!r}. "
                "DeepSeek V4 shares a KV projection. Set train.optimizer.muon_qk_clip_tau=None."
            )

    @model_validator(mode="after")
    def _validate_train_config(self) -> "TrainConfig":
        """Apply cross-field checks in first-error order for ordinary and rollout batches."""
        resolve_training_request(self)
        if self.receives_rollouts and self.mtp is not None:
            raise ValueError("Set RLConfig.mtp instead of train.mtp for RL")
        if self.receives_rollouts and self.mix_unit not in (None, "row"):
            raise ValueError(f"train.mix_unit={self.mix_unit!r} requires training data streams, not RL rollouts")
        resolve_execution(self)
        resolve_dist_muon_ctas(self)
        # A mapping may have been edited in place since the optimizer was built.
        if self.optimizer.layer_lr_overrides:
            self.optimizer._validate_layer_lr_overrides(self.optimizer.layer_lr_overrides)
        self._resolve_logging()
        self._validate_moment_offload()
        self._validate_training_inputs()
        self._validate_grain_training()
        self._validate_checkpoint_export()
        self._validate_evaluation()
        return self

    def _resolve_logging(self) -> None:
        if self.logging.enabled and self.logging.profiling.nsys_range is not None and not self.uses_grain:
            raise ValueError("train.logging.profiling.nsys_range requires data_loading='streaming'")

        self._apply_archive_settings()
        if self.logging.scheduled:
            apply_schedule(self)
            if (self.logging.checkpoint is not None and not self.logging.checkpoint.save_last
                    and (self.last_save_model_only or self.last_save_in_hf)):
                raise ValueError("save_last=False conflicts with explicit final checkpoint export")

        if not self.logging.save_weights and (self.last_save_model_only or self.last_save_in_hf):
            raise ValueError("logging.save_weights=False conflicts with explicit final checkpoint export")

    def _apply_archive_settings(self) -> None:
        if self.logging.archive_project is not None:
            # Keep legacy consumers on the same resolved settings without making
            # derived defaults explicit inputs to subsequent model_copy calls.
            mirrors: dict[str, str | bool] = {"wandb_project": self.logging.archive_project}
            if self.logging.wandb is not None:
                mirrors.update(enable_wandb=self.logging.wandb.enabled, wandb_mode=self.logging.wandb.mode)
            for key, value in mirrors.items():
                current = getattr(self, key)
                if key in self.model_fields_set and current is not None and current != value:
                    raise ValueError(f"conflicting logging configuration and {key}")
                object.__setattr__(self, key, value)

    def _validate_moment_offload(self) -> None:
        if (
            isinstance(self.optimizer, AdamWConfig)
            and self.optimizer.adamw_moment_cpu_offload_fraction
            and (not self.uses_grain or self.use_torchtitan_npu)
        ):
            raise ValueError(
                "train.optimizer.adamw_moment_cpu_offload_fraction requires fused Grain AdamW on CUDA. "
                "Set train.optimizer.adamw_moment_cpu_offload_fraction=0.0 to disable it."
            )
    def _validate_training_inputs(self) -> None:
        if self.vision_training is not None:
            if self.vision_training.backbone is None and self.vision_training.connector is None:
                raise ValueError("vision_training requires a backbone or connector rule")
            if not self.receives_rollouts and not self.uses_grain:
                raise ValueError("Ordinary train.vision_training requires train.data_loading='streaming'.")
            if self.uses_grain and (self.freeze_params or self.optimizer.name != "AdamW"):
                raise ValueError("Grain vision_training requires AdamW and cannot combine with freeze_params")
        if self.deterministic_training and self.seed is None:
            raise ValueError("deterministic_training requires a training seed")
        if self.block_metrics.enabled and (
            not self.uses_grain or not (self.block_metrics.loss or self.block_metrics.token_counts)
        ):
            raise ValueError("block_metrics requires Grain and at least one metric")
        self._validate_loader_options()
        self._validate_loss_chunking()
        self._validate_grain_budget()

    def _validate_loader_options(self) -> None:
        explicit = self.model_fields_set
        if not self.uses_grain:
            for key in _GRAIN_LIMITS:
                if key in explicit and getattr(self, key) is not None:
                    raise ValueError(
                        f"train.{key} requires train.data_loading='streaming'. Omit it for full_preload and RL."
                    )
            if "prefetch_depth" in explicit:
                raise ValueError("full_preload and RL have no worker pool. Remove train.prefetch_depth.")

    def _validate_loss_chunking(self) -> None:
        if (alignment := self.grain_trim_alignment) is not None:
            if (
                not self.uses_grain
                or self.optimizer.name != "AdamW"
                or self.local_batch_size != 1
                or not self.chunked_loss
            ):
                raise ValueError("grain_trim_alignment requires Grain AdamW, local_batch_size=1 and chunked_loss")
            if self.seq_len % alignment or alignment % self.loss_num_chunks:
                raise ValueError("grain_trim_alignment must divide seq_len and be divisible by loss_num_chunks")
        if not self.chunked_loss and self.loss_num_chunks != 1:
            raise ValueError(
                f"train.loss_num_chunks={self.loss_num_chunks} requires train.chunked_loss=True. "
                "Keep train.loss_num_chunks=1 when disabled. For RL, use algorithm.num_loss_chunks."
            )

    def _validate_grain_budget(self) -> None:
        if self.grain_budget_policy == "cumulative":
            if not self.uses_grain:
                raise ValueError("grain_budget_policy='cumulative' requires data_loading='streaming'")
            if self.grain_end_policy == "drop_last":
                raise ValueError("cumulative requires grain_end_policy='strict' or 'infinite'")
            if self.moe_bias_schedule and self.moe_bias_schedule.calibration_steps and not self.grain_phased:
                raise ValueError("cumulative requires zero calibration_steps")

    def _validate_grain_training(self) -> None:
        explicit = self.model_fields_set
        if isinstance(self.optimizer, DistMuonConfig):
            if self.optimizer.muon_min_ndim_size == 1:
                if not self.uses_grain or self.freeze_params or self.vision_training is not None:
                    raise ValueError("V4 hybrid DistMuon requires Grain with the full text decoder")
            elif self.optimizer.has_matrix_threshold:
                # Text Grain has no visual stack. The paired model still has
                # to prove which of the two scopes it actually implements.
                text = self.uses_grain and self.freeze_params is None
                if (not text and self.freeze_params != ["vision_encoder"]) or self.vision_training is not None:
                    raise ValueError(
                        "Kimi-VL or Mini DistMuon requires freeze_params=['vision_encoder'] and no vision_training"
                    )

        if self.uses_grain:
            _validate_grain_checkpoint(self.async_checkpoint, self.exclude_from_loading)
            if self.last_save_in_hf and not self.last_save_model_only:
                raise ValueError(
                    "Grain requires synchronous full checkpoints during training. "
                    "A final HF export requires last_save_model_only=True"
                )
            if self.chunked_loss and (self.local_batch_size * self.seq_len) % self.loss_num_chunks:
                raise ValueError("Grain chunked_loss: local_batch_size * seq_len must be divisible by loss_num_chunks")
            if self.torchtitan_overrides and not self.ascend_smoke:
                raise ValueError("Grain requires full checkpoint state; only the Ascend smoke RoPE override is allowed")
            if self.val_streams is not None and self.eval_steps <= 0:
                raise ValueError("Grain requires positive eval_steps")
        elif "grain_end_policy" in explicit and self.grain_end_policy != "strict":
            raise ValueError("grain_end_policy requires data_loading='streaming'")

    def _validate_checkpoint_export(self) -> None:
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

    def _validate_evaluation(self) -> None:
        if self.val_streams is not None and self.eval_steps == -1:
            raise ValueError(
                "val_streams 模式必须设置 eval_steps > 0。\n"
                "建议：eval_steps=10~50"
            )


class _RolloutTrainConfig(TrainConfig):
    """Bind rollout input before validation, including on nested edits and restores."""

    receives_rollouts: ClassVar[bool] = True

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        # A local edit revalidates explicit fields only. Keep the bound slot count
        # until the owning RLConfig resolves it again against the algorithm.
        result = super().model_copy(update=update, deep=deep)
        if update and "global_batch_size" not in result.model_fields_set:
            object.__setattr__(result, "global_batch_size", self.global_batch_size)
        return result


def resolve_prefetch_depth(train_config: "TrainConfig") -> int:
    """Check the bound depth before starting a worker pool."""
    depth = train_config.prefetch_depth
    if type(depth) is not int or not 1 <= depth <= 64:
        raise ValueError("prefetch depth must be an integer in [1, 64]")
    return depth


def resolve_warmup_steps(
    train_config: "TrainConfig",
    total_steps: int,
) -> int:
    """Resolve warmup steps."""
    if train_config.scheduler.warmup_ratio is not None:
        resolved = int(train_config.scheduler.warmup_ratio * total_steps)
        import logging
        logging.getLogger(__name__).info(
            f"warmup_ratio={train_config.scheduler.warmup_ratio} × total_steps={total_steps} "
            f"→ warmup_steps={resolved}"
        )
        return resolved
    return train_config.scheduler.warmup_steps


class _SchedulerSettings(TypedDict):
    warmup_steps: int
    decay_type: Literal["linear", "sqrt", "cosine"]
    min_lr_factor: float
    decay_ratio: float | None


def resolve_lr_schedule(train: TrainConfig, *, main_steps: int | None) -> _SchedulerSettings:
    """Project the recipe onto TorchTitan. Use the planned main steps for ratio-based warmup."""
    scheduler = train.scheduler
    return {
        "warmup_steps": 0 if main_steps is None else resolve_warmup_steps(train, main_steps),
        "decay_type": "cosine" if scheduler.name == "constant" else scheduler.name,
        "min_lr_factor": 1.0 if scheduler.name == "constant" else scheduler.min_lr_ratio,
        "decay_ratio": scheduler.decay_ratio,
    }
