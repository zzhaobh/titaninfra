"""Configuration for logging, experiment identity, resources and periodic diagnostics."""

from collections.abc import Mapping
from typing import Any, Literal, Self

from pydantic import ConfigDict, Field, field_serializer, field_validator, model_serializer, model_validator

from titaninfra.config._base import ConfigModel
from titaninfra.config.diagnostics import BlockMetricsConfig, ProfilingConfig, RLDiagnosticsConfig

Task = Literal["pretrain", "sft", "cpt", "rl"]


def validate_run_id(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or value in {".", ".."}:
        raise ValueError("run_id must be a nonempty path component")
    if any(c in value for c in "/\\") or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("run_id must be a single safe path component")
    return value


class ResourceMonitorConfig(ConfigModel):
    model_config = ConfigDict(frozen=True, strict=True)

    enabled: bool = Field(
        default=False,
        strict=True,
        description="Enable background resource sampling and per-worker diagnostic journals.",
    )
    interval_seconds: float = Field(
        default=5.0,
        gt=0,
        allow_inf_nan=False,
        description="Target sampling interval in seconds. Shorter intervals increase probe and journal overhead.",
    )
    queue_capacity: int = Field(
        default=32,
        strict=True,
        ge=1,
        le=1024,
        description="Maximum buffered samples per sampler. Samples are dropped and counted when the queue is full.",
    )
    vllm_scrape: bool = Field(
        default=False,
        strict=True,
        description="Collect metrics from owned vLLM replicas and probe their health. Requires enabled.",
    )
    training_memory: bool = Field(
        default=False,
        strict=True,
        description=(
            "Record unsynchronized device memory observations at training phase and model-forward boundaries. "
            "Requires enabled."
        ),
    )
    scrape_timeout_seconds: float = Field(
        default=0.5,
        gt=0,
        le=5,
        allow_inf_nan=False,
        description="Time limit in seconds for each vLLM metrics request or replica health probe.",
    )
    scrape_max_bytes: int = Field(
        default=262144,
        strict=True,
        ge=1024,
        le=1048576,
        description="Maximum vLLM metrics response size in bytes.",
    )

    @model_validator(mode="after")
    def _require_enabled(self) -> Self:
        if not self.enabled and (self.vllm_scrape or self.training_memory):
            raise ValueError("vllm_scrape and training_memory require resources.enabled=True")
        return self


class TensorBoardConfig(ConfigModel):
    model_config = ConfigDict(frozen=True, strict=True)

    enabled: bool = Field(default=True, description="Write scalar and probe events to TensorBoard.")


class WandbConfig(ConfigModel):
    model_config = ConfigDict(frozen=True, strict=True)

    enabled: bool = Field(default=True, strict=True)
    mode: Literal["offline"] = "offline"


class TrackioConfig(ConfigModel):
    model_config = ConfigDict(frozen=True, strict=True)

    enabled: bool = Field(default=True, strict=True)
    mode: Literal["local"] = "local"


class _ScheduleConfig(ConfigModel):
    model_config = ConfigDict(frozen=True, strict=True)


class MetricsConfig(_ScheduleConfig):
    enabled: bool = Field(default=True, description="Report training scalars independently of periodic probes.")
    interval: int = Field(default=10, ge=1, description="Optimizer updates between scalar reports.")
    stream_loss: bool | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Report main cross-entropy by stream in ordinary training and validation. "
            "None selects verified multi-stream paths automatically. False skips collection."
        ),
    )
    flush_interval_seconds: float = Field(default=5.0, gt=0, description="Writer flush interval in seconds.")


class ProbeConfig(_ScheduleConfig):
    enabled: bool = False
    interval: int | None = Field(
        default=None, ge=1, description="Updates per sample. None inherits the parent interval."
    )
    offset: int = Field(default=0, ge=0, description="Sample when the completed update modulo interval equals offset.")

    @model_validator(mode="after")
    def _phase(self) -> Self:
        if self.interval is not None and self.offset >= self.interval:
            raise ValueError(f"offset={self.offset} must be smaller than interval={self.interval}")
        return self


class MoEHealthConfig(ProbeConfig):
    loop_drift: bool = Field(default=True, description="Compare adjacent recurrent passes when collecting MoE health.")
    mode: Literal["sample", "window"] = "sample"
    ep_reduce_interval: int = Field(default=0, ge=0, description="Updates between EP reductions. Zero disables them.")


class SVEntropyConfig(ProbeConfig):
    max_layers: int = Field(default=4, ge=1)
    asynchronous: bool = False
    max_pending: int = Field(default=1, ge=1)
    max_snapshot_bytes: int = Field(default=256 << 20, ge=1)
    on_busy: Literal["skip"] = "skip"


class PeriodicDiagnosticsConfig(_ScheduleConfig):
    interval: int = Field(default=100, ge=1, description="Default sampling interval in optimizer updates.")
    moe_health: MoEHealthConfig = Field(default_factory=MoEHealthConfig)
    sv_entropy: SVEntropyConfig = Field(default_factory=SVEntropyConfig)
    weight_norm: ProbeConfig = Field(default_factory=ProbeConfig)
    resources: ResourceMonitorConfig = Field(default_factory=ResourceMonitorConfig)
    block_metrics: BlockMetricsConfig = Field(default_factory=BlockMetricsConfig)

    @model_validator(mode="after")
    def _check_inherited_offsets(self) -> Self:
        for name in ("moe_health", "sv_entropy", "weight_norm"):
            probe = getattr(self, name)
            if probe.interval is None and probe.offset >= self.interval:
                raise ValueError(
                    f"{name}.offset={probe.offset} must be smaller than the inherited "
                    f"logging.diagnostics.interval={self.interval}. Lower the offset or set {name}.interval."
                )
        return self


class CheckpointSchedule(_ScheduleConfig):
    enabled: bool = True
    interval: int = Field(default=500, ge=1, description="Optimizer updates between periodic checkpoints.")
    save_first: bool = False
    save_last: bool = True
    keep_latest_k: int = Field(default=3, ge=0, description="Retain the latest k checkpoints. Zero keeps all.")

    @field_validator("keep_latest_k")
    @classmethod
    def _retention(cls, value: int) -> int:
        if value == 1:
            raise ValueError("keep_latest_k must be zero or at least two")
        return value


class LoggingConfig(ConfigModel):
    enabled: bool = Field(
        default=True,
        strict=True,
        frozen=True,
        description="Enable optional monitoring. Checkpoints and required run records remain independent.",
    )
    tensorboard: TensorBoardConfig = Field(default_factory=TensorBoardConfig, frozen=True)
    profiling: ProfilingConfig = Field(default_factory=ProfilingConfig, frozen=True)
    rl: RLDiagnosticsConfig = Field(default_factory=RLDiagnosticsConfig, frozen=True)
    metrics: MetricsConfig | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    diagnostics: PeriodicDiagnosticsConfig | None = Field(
        default=None, frozen=True, exclude_if=lambda value: value is None
    )
    checkpoint: CheckpointSchedule | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    save_weights: bool = Field(default=True, strict=True)
    project: str | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    experiment_name: str | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    wandb: WandbConfig | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    trackio: TrackioConfig | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    log_root: str | None = None
    task: Task | None = None
    run_id: str | None = None
    attempt: int | None = Field(default=None, strict=True, ge=1)

    @model_validator(mode="after")
    def _resolve_checkpoint(self) -> Self:
        save = self.checkpoint
        if save is not None and "enabled" in save.model_fields_set:
            if "save_weights" in self.model_fields_set and self.save_weights != save.enabled:
                raise ValueError(
                    f"logging.save_weights={self.save_weights!r} conflicts with "
                    f"logging.checkpoint.enabled={save.enabled!r}. "
                    "Set matching values or supply only one."
                )
            object.__setattr__(self, "save_weights", save.enabled)
        return self

    def _updated_fields(self, update: Mapping[str, Any]) -> dict[str, Any]:
        fields = super()._updated_fields(update)
        if (
            "save_weights" in self.model_fields_set
            and self.checkpoint is not None
            and "enabled" in self.checkpoint.model_fields_set
        ):
            child = fields.get("checkpoint")
            if isinstance(child, CheckpointSchedule):
                patch = update.get("checkpoint", {})
                child_changed = "enabled" in (patch if isinstance(patch, Mapping) else child.model_fields_set)
                if child_changed and "save_weights" not in update:
                    fields["save_weights"] = child.enabled
                elif "save_weights" in update and not child_changed:
                    fields["checkpoint"] = child.model_copy(update={"enabled": fields["save_weights"]})
        return fields

    @property
    def scheduled(self) -> bool:
        return self.metrics is not None or self.diagnostics is not None or self.checkpoint is not None

    @model_serializer(mode="wrap")
    def _serialize_inputs(self, handler):
        # Materializing a derived alias here would make it an independent
        # user input after reload and change which subsequent edits conflict.
        data = handler(self)
        for key in ("save_weights", "enabled", "tensorboard", "profiling", "rl"):
            if key not in self.model_fields_set:
                data.pop(key, None)
        return data

    @field_serializer("metrics", "diagnostics", "checkpoint")
    def _schedule_inputs(
        self, value: MetricsConfig | PeriodicDiagnosticsConfig | CheckpointSchedule | None
    ) -> dict[str, Any] | None:
        # Only explicit fields participate in alias conflict checks on reload.
        return value.model_dump(exclude_unset=True) if value is not None else None

    @property
    def archive_project(self) -> str | None:
        if self.project is not None:
            return self.project
        if self.experiment_name is not None or self.wandb is not None or self.trackio is not None:
            return "titaninfra"
        return None

    @field_validator("project", "experiment_name")
    @classmethod
    def _archive_name(cls, value: str | None) -> str | None:
        if value is not None:
            validate_run_id(value)
            if not value[0].isalnum() or any(not (c.isalnum() or c in "._-") for c in value):
                raise ValueError("expected a safe project or experiment name")
            if len(value.encode()) > 160:
                raise ValueError("project or experiment name too long")
        return value

    @field_validator("project")
    @classmethod
    def _reserve_inbox(cls, value: str | None) -> str | None:
        if value is not None and value.casefold() == "trackio":
            raise ValueError("trackio is reserved for the local dashboard")
        return value

    @field_validator("run_id")
    @classmethod
    def _run_id(cls, value: str | None) -> str | None:
        return None if value is None else validate_run_id(value)

    @field_validator("log_root")
    @classmethod
    def _log_root(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or "\x00" in value):
            raise ValueError("log_root must be a nonempty directory path")
        return value
