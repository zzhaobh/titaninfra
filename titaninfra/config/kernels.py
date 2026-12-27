"""Typed component replacements for ordinary training, independent of worker imports."""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_validator, model_serializer

from ._base import ConfigModel


class FusedSwiGLU(ConfigModel):
    """Fuse the SiLU and product of a dense SwiGLU activation on CUDA."""

    model_config = ConfigDict(frozen=True)

    name: Literal["fused_swiglu"] = "fused_swiglu"

    @model_serializer(mode="wrap")
    def _serialize(self, handler, info):
        # The discriminator must survive compact manifests even when constructed with no arguments.
        values = handler(self)
        if (info.include is None or "name" in info.include) and not (info.exclude and "name" in info.exclude):
            values["name"] = self.name
        return values


class KernelConfig(ConfigModel):
    """Select component replacements. Replace this object through ModelConfig to recheck compatibility."""

    model_config = ConfigDict(frozen=True)

    overrides: tuple[Annotated[FusedSwiGLU, Field(discriminator="name")], ...] = Field(
        default=(),
        max_length=1,
        description="Use FusedSwiGLU() once for dense Qwen3 or leave empty to keep the model defaults.",
    )

    @field_validator("overrides")
    @classmethod
    def _exact_components(cls, value: tuple[FusedSwiGLU, ...]) -> tuple[FusedSwiGLU, ...]:
        # An unrecognized subclass could lose its additional settings on a worker round trip.
        if any(type(item) is not FusedSwiGLU for item in value):
            raise ValueError("Use FusedSwiGLU() without subclassing the component choice")
        return value
