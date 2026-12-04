"""Typed task generation settings for the project-owned RL gym."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DATASET_PATH = "titaninfra.rl.rl_gym:rl_gym_dataset"
FACTORY_PATH = "titaninfra.rl.rl_gym:make_environment"
REWARD_FN_PATH = "titaninfra.rl.rl_gym:rl_gym_reward"
RL_GYM_VERSION = "1"


class RLGymModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArithmeticConfig(RLGymModel):
    expressions: tuple[str, ...] = ("15/60",)

    @field_validator("expressions")
    @classmethod
    def _validate_expressions(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("arithmetic.expressions must contain at least one expression")
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("arithmetic expressions must be nonempty strings")
        return value


class SearchTaskConfig(RLGymModel):
    question: str = Field(default="Which city contains the Eiffel Tower?", min_length=1, max_length=512)
    query: str | None = Field(
        default=None,
        max_length=512,
        description="Optional focused retrieval query used for the few-shot search call; falls back to the question.",
    )
    context: str = Field(default="The Eiffel Tower is in Paris.", min_length=1, max_length=1600)
    references: tuple[str, ...] = ("Paris",)

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("search query must be a nonempty string when provided")
        return value

    @model_validator(mode="after")
    def _validate_references(self) -> SearchTaskConfig:
        if not self.references or any(not item.strip() for item in self.references):
            raise ValueError("search references must contain nonempty answers")
        for reference in self.references:
            if reference.casefold() not in self.context.casefold():
                raise ValueError(f"search reference {reference!r} must occur in the task context")
        return self


class SearchConfig(RLGymModel):
    tasks: tuple[SearchTaskConfig, ...] = (SearchTaskConfig(),)
    few_shot: SearchTaskConfig = Field(
        default_factory=lambda: SearchTaskConfig(
            question="Which instrument measures atmospheric pressure?",
            query="barometer atmospheric pressure",
            context="A barometer measures atmospheric pressure.",
            references=("barometer",),
        )
    )

    @field_validator("tasks")
    @classmethod
    def _validate_tasks(cls, value: tuple[SearchTaskConfig, ...]) -> tuple[SearchTaskConfig, ...]:
        if not value:
            raise ValueError("search.tasks must contain at least one local task")
        return value

    @model_validator(mode="after")
    def _validate_few_shot_disjoint(self) -> SearchConfig:
        # The few-shot dialog is rendered into every prompt; if it repeats a
        # task question or a task reference, the model can copy the target
        # answer instead of running the search loop.
        few_shot_question = " ".join(self.few_shot.question.casefold().split())
        task_questions = {" ".join(task.question.casefold().split()) for task in self.tasks}
        if few_shot_question in task_questions:
            raise ValueError(
                "search.few_shot question must differ from every search.tasks "
                "question; a repeated question leaks the target task into the "
                f"few-shot dialog ({self.few_shot.question!r})"
            )
        few_shot_references = {
            " ".join(reference.casefold().split()) for reference in self.few_shot.references
        }
        task_references = {
            " ".join(reference.casefold().split())
            for task in self.tasks
            for reference in task.references
        }
        overlap = few_shot_references & task_references
        if overlap:
            raise ValueError(
                "search.few_shot references must not repeat a search.tasks "
                f"reference; a repeated answer leaks the answer ({sorted(overlap)})"
            )
        return self


class DecimalArithmeticConfig(RLGymModel):
    min_num_decimal_places: int = Field(default=3, strict=True, ge=0)
    max_num_decimal_places: int = Field(default=3, strict=True, ge=0)
    min_terms: int = Field(default=2, strict=True, ge=2)
    max_terms: int = Field(default=6, strict=True, le=6)
    precision: int = Field(default=12, strict=True, ge=2)

    @model_validator(mode="after")
    def _validate_ranges(self) -> DecimalArithmeticConfig:
        if self.max_num_decimal_places < self.min_num_decimal_places:
            raise ValueError("max_num_decimal_places must be >= min_num_decimal_places")
        if self.max_terms < self.min_terms:
            raise ValueError("max_terms must be >= min_terms")
        if self.precision <= self.max_num_decimal_places + 1:
            raise ValueError("precision must be at least 2 greater than max_num_decimal_places")
        return self


class LegCountingConfig(RLGymModel):
    min_animals: int = Field(default=3, strict=True, ge=1)
    max_animals: int = Field(default=10, strict=True, ge=1)
    min_instances: int = Field(default=1, strict=True, ge=1)
    max_instances: int = Field(default=15, strict=True, ge=1)

    @model_validator(mode="after")
    def _validate_ranges(self) -> LegCountingConfig:
        if self.max_animals < self.min_animals:
            raise ValueError("max_animals must be >= min_animals")
        if self.max_animals > 37:
            raise ValueError("max_animals must not exceed the 37 available animals")
        if self.max_instances < self.min_instances:
            raise ValueError("max_instances must be >= min_instances")
        return self


class WordSortingConfig(RLGymModel):
    min_words: int = Field(default=3, strict=True, ge=1)
    max_words: int = Field(default=10, strict=True, ge=1)
    min_word_length: int = Field(default=3, strict=True, ge=1)
    max_word_length: int = Field(default=12, strict=True, ge=1)
    transformation: Literal["original", "lowercase", "uppercase", "randomcase"] = "original"
    vocabulary: tuple[str, ...] = (
        "Apple",
        "Zebra",
        "amber",
        "anchor",
        "autumn",
        "bamboo",
        "beacon",
        "birch",
        "breeze",
        "bridge",
        "candle",
        "cedar",
        "circle",
        "cloud",
        "cobalt",
        "compass",
        "copper",
        "coral",
        "crane",
        "delta",
        "dragon",
        "eagle",
        "ember",
        "fable",
        "falcon",
        "forest",
        "garden",
        "glacier",
        "harbor",
        "hazel",
        "island",
        "ivory",
        "jasmine",
        "jupiter",
        "kernel",
        "lantern",
        "lemon",
        "lotus",
        "magnet",
        "maple",
        "meadow",
        "meteor",
        "mosaic",
        "nectar",
        "ocean",
        "olive",
        "onyx",
        "orchid",
        "otter",
        "pebble",
        "pine",
        "prairie",
        "quartz",
        "raven",
        "river",
        "saffron",
        "shadow",
        "silver",
        "summit",
        "thunder",
        "timber",
        "velvet",
        "violet",
        "willow",
    )

    @model_validator(mode="after")
    def _validate_ranges(self) -> WordSortingConfig:
        if self.max_words < self.min_words:
            raise ValueError("max_words must be >= min_words")
        if self.max_word_length < self.min_word_length:
            raise ValueError("max_word_length must be >= min_word_length")
        if not self.vocabulary or any(not item.isalpha() for item in self.vocabulary):
            raise ValueError("word_sorting.vocabulary must contain alphabetic words")
        return self


class RLGymConfig(RLGymModel):
    """One seed/size recipe; a non-None subconfig enables that task."""

    seed: int = Field(default=0, strict=True, ge=0)
    size: int = Field(default=2, strict=True, ge=1)
    arithmetic: ArithmeticConfig | None = Field(default_factory=ArithmeticConfig)
    search: SearchConfig | None = Field(default_factory=SearchConfig)
    decimal_arithmetic: DecimalArithmeticConfig | None = None
    leg_counting: LegCountingConfig | None = None
    word_sorting: WordSortingConfig | None = None

    @model_validator(mode="after")
    def _validate_task_selection(self) -> RLGymConfig:
        if not self.enabled_tasks():
            raise ValueError("rl_gym requires at least one enabled task")
        return self

    def enabled_tasks(self) -> tuple[tuple[str, RLGymModel], ...]:
        return tuple(
            (name, config)
            for name in (
                "arithmetic",
                "search",
                "decimal_arithmetic",
                "leg_counting",
                "word_sorting",
            )
            if (config := getattr(self, name)) is not None
        )


__all__ = [
    "DATASET_PATH",
    "FACTORY_PATH",
    "REWARD_FN_PATH",
    "RL_GYM_VERSION",
    "ArithmeticConfig",
    "DecimalArithmeticConfig",
    "LegCountingConfig",
    "RLGymConfig",
    "SearchConfig",
    "SearchTaskConfig",
    "WordSortingConfig",
]
