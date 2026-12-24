"""Opt-in vLLM sequence repetition detection and its terminal reward."""

from typing import Self

from pydantic import ConfigDict, Field, model_validator

from titaninfra.config._base import ConfigModel


class RepetitionDetectionConfig(ConfigModel):
    """Stop after consecutive n-gram repeats and assign a fixed negative reward.

    Omit the entire option to disable it. A minimum size of zero means one
    token in vLLM. The reward is local to scoring and never sent to the server.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    min_pattern_size: int = Field(ge=0)
    max_pattern_size: int = Field(gt=0)
    min_count: int = Field(ge=2)
    reward: float = Field(lt=0, allow_inf_nan=False)

    def sampling_params(self) -> dict[str, int]:
        return self.model_dump(exclude={"reward"})

    @model_validator(mode="after")
    def _validate_window(self) -> Self:
        if self.min_pattern_size > self.max_pattern_size:
            raise ValueError(
                f"min_pattern_size must not exceed max_pattern_size "
                f"(got {self.min_pattern_size} and {self.max_pattern_size})"
            )
        return self
