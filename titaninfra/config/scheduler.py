"""Learning rate schedules shared by all optimizer groups."""

from typing import Literal, Self

from pydantic import Field, model_serializer, model_validator

from titaninfra.config._base import ConfigModel


class _Scheduler(ConfigModel):
    """Choose exactly one warmup input before applying the selected decay."""

    warmup_steps: int = Field(
        default=200,
        ge=0,
        description=(
            "Explicitly set either warmup_steps or warmup_ratio, even when using 200 steps. "
            "For W warmup updates, update i (starting at 1) uses i/W of each group's base LR. "
            "Use 0 to skip warmup. Warmup is capped at the schedule length."
        ),
    )
    warmup_ratio: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "Alternative to warmup_steps. Use floor(warmup_ratio * planned main steps) warmup updates. "
            "Grain resolves the step count after packing. A small ratio can give zero warmup updates."
        ),
    )
    min_lr_ratio: float = Field(
        ...,
        ge=0,
        le=1,
        description=(
            "Decay endpoint as a fraction of each optimizer group's base LR. This does not bound warmup. "
            "TorchTitan reaches the endpoint on a virtual step after the last scheduled update. "
            "The constant schedule uses 1.0 regardless of this value."
        ),
    )
    decay_ratio: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Reserve the final fraction of the entire schedule for decay. For T steps and W warmup steps, "
            "D = min(round(T * decay_ratio), T - W). Use 0.2 for a 20% decay window with a stable base LR "
            "between warmup and decay (WSD). Omit for D = T - W. Use 0 to hold the base LR after warmup. "
            "With D > 0, update T - D + 1 still uses the base LR and the endpoint is at T + 1. "
            "Constant schedules ignore the decay window."
        ),
    )

    @model_validator(mode="after")
    def _validate_warmup(self) -> Self:
        steps_set = "warmup_steps" in self.model_fields_set
        if steps_set == (self.warmup_ratio is not None):
            steps = self.warmup_steps if steps_set else None
            raise ValueError(
                f"set exactly one of warmup_steps and warmup_ratio, got warmup_steps={steps!r}, "
                f"warmup_ratio={self.warmup_ratio!r}. Use warmup_steps=0 for no warmup."
            )
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info):
        values = handler(self)
        # Keep the selected warmup input even when the user explicitly chose 200.
        for key, value in (
            ("name", self.name),
            ("warmup_steps", self.warmup_steps),
            ("warmup_ratio", self.warmup_ratio),
        ):
            if key != "name" and key not in self.model_fields_set:
                values.pop(key, None)
            elif (
                value is not None
                and (info.include is None or key in info.include)
                and not (info.exclude and key in info.exclude)
            ):
                values[key] = value
        return values


class CosineSchedulerConfig(_Scheduler):
    """Cosine decay to the specified minimum rate."""

    name: Literal["cosine"] = Field(default="cosine", description="Use a half-cosine curve for the decay phase.")


class LinearSchedulerConfig(_Scheduler):
    """Linear decay to the specified minimum rate."""

    name: Literal["linear"] = Field(default="linear", description="Reduce the LR linearly during the decay phase.")


class SqrtSchedulerConfig(_Scheduler):
    """Square-root decay to the specified minimum rate."""

    name: Literal["sqrt"] = Field(
        default="sqrt", description="Scale the gap above the decay endpoint by 1 - sqrt(decay progress)."
    )


class ConstantSchedulerConfig(_Scheduler):
    """Keep the base learning rate after warmup."""

    name: Literal["constant"] = Field(default="constant", description="Constant learning rate after warmup.")
