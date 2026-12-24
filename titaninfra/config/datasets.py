"""Typed dataset factories for trusted RL training and evaluation sources."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Literal, Self

from pydantic import ConfigDict, Field, field_validator, model_validator

from titaninfra.config._base import ConfigModel

if TYPE_CHECKING:
    from titaninfra.rl.types import Sample

DatasetSplit = Literal["train", "validation"]

# Pin the source revisions for reproducible training and evaluation. The GSM8K
# and SQuAD pins are the upstream main commits verified on 2026-11-28.
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
OPENMATH_REVISION = "469216e3f46f4dacf476b382e192485ea51a143e"
SQUAD_REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"


class _DatasetConfig(ConfigModel):
    model_config = ConfigDict(frozen=True)

    @field_validator("revision", check_fields=False)
    @classmethod
    def _require_revision(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("revision must name a nonempty dataset revision")
        return value


class ArithmeticDatasetConfig(_DatasetConfig):
    """Generate unique arithmetic expressions from a fixed seed."""

    seed: int = 0
    num_samples: int = Field(default=16, ge=1)
    max_value: int = Field(default=20, ge=1)
    num_steps: int = Field(default=2, ge=1)

    def build(self) -> Iterator[Sample]:
        from titaninfra.rl.datasets.arithmetic import ArithmeticDataset

        return ArithmeticDataset(self).build()


class GSM8KDatasetConfig(_DatasetConfig):
    """Select GSM8K questions at a pinned revision, with optional subsampling."""

    split: DatasetSplit
    revision: str = GSM8K_REVISION
    seed: int = 0
    max_samples: int | None = Field(default=None, ge=1)
    max_prompt_chars: int | None = Field(default=None, ge=1)

    def build(self) -> Iterator[Sample]:
        from titaninfra.rl.datasets.gsm8k import GSM8KDataset

        return GSM8KDataset(self).build()


class GSM8KToolDatasetConfig(_DatasetConfig):
    """Select GSM8K calculator tasks that target a final answer or an annotation."""

    split: DatasetSplit
    revision: str = GSM8K_REVISION
    seed: int = 0
    max_samples: int | None = Field(default=None, ge=1, strict=True)
    max_prompt_chars: int | None = Field(default=None, ge=1, strict=True)
    require_non_integer: bool = False
    target: Literal["final", "annotation"] = "final"

    def build(self) -> Iterator[Sample]:
        from titaninfra.rl.datasets.gsm8k_tool import GSM8KToolDataset

        return GSM8KToolDataset(self).build()


class OpenMathDatasetConfig(_DatasetConfig):
    """Select a seeded window of unique numeric problems from OpenMathInstruct-2."""

    revision: str = OPENMATH_REVISION
    seed: int = 0
    max_samples: int = Field(default=64, ge=1, strict=True)
    offset: int = Field(default=0, ge=0, strict=True)
    max_prompt_chars: int = Field(default=4096, ge=1, strict=True)
    scan_rows: int = Field(default=1024, ge=1, strict=True)

    @model_validator(mode="after")
    def _validate_window(self) -> Self:
        if self.scan_rows < self.offset + self.max_samples:
            raise ValueError(
                f"scan_rows={self.scan_rows} must cover offset={self.offset} + max_samples={self.max_samples}"
            )
        return self

    def build(self) -> Iterator[Sample]:
        from titaninfra.rl.datasets.openmath import OpenMathDataset

        return OpenMathDataset(self).build()


class SQuADDatasetConfig(_DatasetConfig):
    """Select SQuAD passages and questions for extractive answering."""

    split: DatasetSplit
    revision: str = SQUAD_REVISION
    seed: int = 0
    max_samples: int | None = Field(default=None, ge=1)
    max_prompt_chars: int | None = Field(default=None, ge=1)

    def build(self) -> Iterator[Sample]:
        from titaninfra.rl.datasets.squad import SQuADDataset

        return SQuADDataset(self).build()


class SQuADSearchDatasetConfig(_DatasetConfig):
    """Select SQuAD questions with bounded passages for local search."""

    split: DatasetSplit
    revision: str = SQUAD_REVISION
    seed: int = 0
    max_samples: int | None = Field(default=None, ge=1, strict=True)
    max_context_chars: int = Field(default=1600, ge=1, strict=True)
    max_question_chars: int = Field(default=512, ge=1, strict=True)

    def build(self) -> Iterator[Sample]:
        from titaninfra.rl.datasets.squad_search import SQuADSearchDataset

        return SQuADSearchDataset(self).build()


# Older recipes store nested class paths. Resolve them only when reading saved data.
_LEGACY_DATASET_CONFIGS = {
    "titaninfra.rl.datasets.arithmetic:ArithmeticDataset.Config": ArithmeticDatasetConfig,
    "titaninfra.rl.datasets.gsm8k:GSM8KDataset.Config": GSM8KDatasetConfig,
    "titaninfra.rl.datasets.gsm8k_tool:GSM8KToolDataset.Config": GSM8KToolDatasetConfig,
    "titaninfra.rl.datasets.openmath:OpenMathDataset.Config": OpenMathDatasetConfig,
    "titaninfra.rl.datasets.squad:SQuADDataset.Config": SQuADDatasetConfig,
    "titaninfra.rl.datasets.squad_search:SQuADSearchDataset.Config": SQuADSearchDatasetConfig,
}


__all__ = [
    "ArithmeticDatasetConfig",
    "GSM8KDatasetConfig",
    "GSM8KToolDatasetConfig",
    "OpenMathDatasetConfig",
    "SQuADDatasetConfig",
    "SQuADSearchDatasetConfig",
]
