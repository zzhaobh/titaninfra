"""Learning rate schedules shared by all optimizer groups."""

from typing import Literal, Self

from pydantic import Field, model_serializer, model_validator

from titaninfra.config._base import ConfigModel


class _Scheduler(ConfigModel):
    """Choose exactly one warmup input before applying the selected decay."""

    warmup_steps: int = Field(
        default=200,
        ge=0,
        description="Explicit number of warmup steps. Use zero for no warmup. Omit when setting warmup_ratio.",
    )
    warmup_ratio: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="Warm up for int(warmup_ratio * total_steps) steps. Omit when setting warmup_steps.",
    )
    min_lr_ratio: float = Field(
        ...,
        ge=0,
        le=1,
        description="Minimum learning rate as a fraction of the base rate. Constant schedules stay at the base rate.",
    )
    decay_ratio: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Fraction of steps reserved for final decay. Omit to start decay after warmup. "
            "For example, 0.2 holds the base rate until the final 20% of steps."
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

    name: Literal["cosine"] = Field(default="cosine", description="Cosine decay after warmup.")


class LinearSchedulerConfig(_Scheduler):
    """Linear decay to the specified minimum rate."""

    name: Literal["linear"] = Field(default="linear", description="Linear decay after warmup.")


class SqrtSchedulerConfig(_Scheduler):
    """Square-root decay to the specified minimum rate."""

    name: Literal["sqrt"] = Field(default="sqrt", description="Square-root decay after warmup.")


class ConstantSchedulerConfig(_Scheduler):
    """Keep the base learning rate after warmup."""

    name: Literal["constant"] = Field(default="constant", description="Constant learning rate after warmup.")
