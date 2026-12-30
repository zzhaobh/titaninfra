"""Low-rank adapter settings shared by all training stages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import Field, field_validator

from ._base import ConfigModel

if TYPE_CHECKING:
    from .train import TrainConfig


def validate_lora_checkpoint(train: TrainConfig) -> None:
    """Adapter continuation needs every training state. Merging is a separate export."""
    if train.exclude_from_loading or train.last_save_model_only or train.last_save_in_hf:
        raise ValueError(
            "model.lora requires complete adapter training checkpoints. Omit train.exclude_from_loading, "
            "train.last_save_model_only and train.last_save_in_hf. Export merged weights separately."
        )


class LoRAConfig(ConfigModel):
    """Request low-rank adaptation. Projection layout and ownership are checked on the actual model."""

    rank: int = Field(
        strict=True,
        gt=0,
        description="Adapter rank. Choose a multiple of eight for projections that require GroupedLinear alignment.",
    )
    alpha: float = Field(
        default=16.0, strict=True, gt=0, description="Positive finite numerator for the adapter scale alpha / rank."
    )
    target_modules: list[str] | None = Field(
        default=None,
        min_length=1,
        description="Qualified name suffixes of projections to adapt. None selects all supported projections.",
    )
    trainable_modules: list[str] = Field(
        default_factory=list,
        description="Module paths to keep fully trainable while adapting other projections.",
    )
    expert_adapter_layout: Literal["per_expert", "shared_outer"] = Field(
        default="per_expert",
        description="Use independent factors for each expert or share W13 A and W2 B on compatible grouped experts.",
    )

    @field_validator("target_modules", "trainable_modules")
    @classmethod
    def validate_module_paths(cls, paths: list[str] | None) -> list[str] | None:
        if paths is None:
            return None
        for path in paths:
            if any(not part or part.strip() != part for part in path.split(".")) or any(c in path for c in "*?[]"):
                raise ValueError(f"expected a nonempty module path without glob syntax, got {path!r}")
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate module paths are not allowed")
        return paths
