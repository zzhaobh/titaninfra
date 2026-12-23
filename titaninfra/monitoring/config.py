from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator

Task = Literal["pretrain", "sft", "cpt", "rl"]


def validate_run_id(value: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        raise ValueError("run_id must be a nonempty path component")
    if any(c in value for c in "/\\") or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("run_id must be a single safe path component")
    return value


class ResourceMonitorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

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

    @field_validator("interval_seconds", "scrape_timeout_seconds", mode="before")
    @classmethod
    def _duration_is_not_boolean(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("duration must be a number of seconds")
        return value

    @model_validator(mode="after")
    def _require_enabled(self):
        if not self.enabled and (self.vllm_scrape or self.training_memory):
            raise ValueError("vllm_scrape and training_memory require resources.enabled=True")
        return self


class WandbConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=True, strict=True)
    mode: Literal["offline"] = "offline"


class TrackioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=True, strict=True)
    mode: Literal["local"] = "local"


class _ScheduleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class MetricsConfig(_ScheduleConfig):
    interval: int = Field(default=10, ge=1)
    flush_interval_seconds: float = Field(default=5.0, gt=0)


class ProbeConfig(_ScheduleConfig):
    enabled: bool = False
    interval: int | None = Field(default=None, ge=1)
    offset: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _phase(self):
        if self.interval is not None and self.offset >= self.interval:
            raise ValueError("offset must be smaller than interval")
        return self


class MoEHealthConfig(ProbeConfig):
    mode: Literal["sample", "window"] = "sample"
    ep_reduce_interval: int = Field(default=0, ge=0)


class SVEntropyConfig(ProbeConfig):
    max_layers: int = Field(default=4, ge=1)
    asynchronous: bool = False
    max_pending: int = Field(default=1, ge=1)
    max_snapshot_bytes: int = Field(default=256 << 20, ge=1)
    on_busy: Literal["skip"] = "skip"


class PeriodicDiagnosticsConfig(_ScheduleConfig):
    interval: int = Field(default=100, ge=1)
    moe_health: MoEHealthConfig = Field(default_factory=MoEHealthConfig)
    sv_entropy: SVEntropyConfig = Field(default_factory=SVEntropyConfig)
    weight_norm: ProbeConfig = Field(default_factory=ProbeConfig)
    resources: ResourceMonitorConfig = Field(default_factory=ResourceMonitorConfig)


class CheckpointSchedule(_ScheduleConfig):
    enabled: bool = True
    interval: int = Field(default=500, ge=1)
    save_first: bool = False
    save_last: bool = True
    keep_latest_k: int = Field(default=3, ge=0)

    @field_validator("keep_latest_k")
    @classmethod
    def _retention(cls, value):
        if value == 1:
            raise ValueError("keep_latest_k must be zero or at least two")
        return value


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    resources: ResourceMonitorConfig = Field(default_factory=ResourceMonitorConfig)
    metrics: MetricsConfig | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    diagnostics: PeriodicDiagnosticsConfig | None = Field(
        default=None, frozen=True, exclude_if=lambda value: value is None
    )
    checkpoint: CheckpointSchedule | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    save_weights: bool = Field(default=True, strict=True, exclude_if=lambda value: value is True)
    project: str | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    experiment_name: str | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    wandb: WandbConfig | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    trackio: TrackioConfig | None = Field(default=None, frozen=True, exclude_if=lambda value: value is None)
    log_root: str | None = None
    task: Task | None = None
    run_id: str | None = None
    attempt: int | None = Field(default=None, strict=True, ge=1)

    @property
    def scheduled(self) -> bool:
        return self.metrics is not None or self.diagnostics is not None or self.checkpoint is not None

    @field_serializer("metrics", "diagnostics", "checkpoint")
    def _schedule_inputs(self, value):
        # Only explicit fields participate in alias conflict checks on reload.
        return value.model_dump(exclude_unset=True) if value is not None else None

    @classmethod
    def preset(cls, name: str, **overrides):
        from titaninfra.monitoring.schedule import preset

        return cls.model_validate(preset(name, overrides))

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
