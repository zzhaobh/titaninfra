from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    resources: ResourceMonitorConfig = Field(default_factory=ResourceMonitorConfig)
    log_root: str | None = None
    task: Task | None = None
    run_id: str | None = None
    attempt: int | None = Field(default=None, strict=True, ge=1)

    @field_validator("run_id")
    @classmethod
    def _run_id(cls, value: str | None) -> str | None:
        return None if value is None else validate_run_id(value)
