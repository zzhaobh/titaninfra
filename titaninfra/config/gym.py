"""Typed task generation settings for the unified project-owned RL gym.

The gym hosts two task families with distinct semantics: the message-centric
task gym (:class:`RLGymConfig`) and the instruction-following gym
(:class:`IFGymConfig`). The constants pin the trusted ``module:attr`` import
paths the typed environment configs serialize into the recipe; the canonical
home of every gym entry point is ``titaninfra.rl.gym``.
"""

from __future__ import annotations

from typing import Annotated, Final, Literal, overload

from pydantic import BeforeValidator, ConfigDict, Field, field_validator, model_validator

from titaninfra.config._base import ConfigModel

RL_GYM_DATASET_PATH: Final = "titaninfra.rl.gym:rl_gym_dataset"
RL_GYM_FACTORY_PATH: Final = "titaninfra.rl.gym:make_rl_gym_environment"
RL_GYM_REWARD_FN_PATH = "titaninfra.rl.gym:rl_gym_reward"
RL_GYM_VERSION = "1"

# Pre-consolidation trusted paths, serialized into historical resolved
# configs. They are accepted and normalized to the canonical ``gym`` paths by
# :func:`normalize_trusted_path` — the single shared resolver/validator hook —
# never by compatibility modules.
_LEGACY_GYM_FAMILIES = ("rl_gym", "if_gym")
_LEGACY_FACTORY_NAMES = {
    "rl_gym": "make_rl_gym_environment",
    "if_gym": "make_if_environment",
}


@overload
def normalize_trusted_path(value: str) -> str: ...


@overload
def normalize_trusted_path(value: object) -> object: ...


def normalize_trusted_path(value: object) -> object:
    """Map legacy ``titaninfra.rl.{rl_gym,if_gym}`` import paths to ``gym``.

    Non-string values and paths outside the legacy gym packages pass through
    unchanged, so the function is safe to apply to every trusted
    ``"module:attr"`` config field. Legacy ``make_environment`` factories are
    renamed to the family's collision-free canonical factory.
    """
    if not isinstance(value, str) or ":" not in value:
        return value
    module_name, _, attr_path = value.partition(":")
    parts = module_name.split(".")
    if len(parts) < 3 or parts[0] != "titaninfra" or parts[1] != "rl" or parts[2] not in _LEGACY_GYM_FAMILIES:
        return value
    family = parts[2]
    module_name = ".".join(("titaninfra", "rl", "gym", *parts[3:]))
    if attr_path == "make_environment":
        attr_path = _LEGACY_FACTORY_NAMES[family]
    return f"{module_name}:{attr_path}"


class RLGymModel(ConfigModel):
    model_config = ConfigDict(frozen=True)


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
    question: str = Field(default="Which city contains the Eiffel Tower?", min_length=1, max_length=512, pattern=r"\S")
    query: str | None = Field(
        default=None,
        max_length=512,
        description="Optional focused retrieval query used for the few-shot search call; falls back to the question.",
    )
    context: str = Field(default="The Eiffel Tower is in Paris.", min_length=1, max_length=1600, pattern=r"\S")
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
        few_shot_references = {" ".join(reference.casefold().split()) for reference in self.few_shot.references}
        task_references = {
            " ".join(reference.casefold().split()) for task in self.tasks for reference in task.references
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
    min_terms: int = Field(default=2, strict=True, ge=2, le=6)
    max_terms: int = Field(default=6, strict=True, ge=2, le=6)
    precision: int = Field(default=12, strict=True, ge=2)

    @model_validator(mode="after")
    def _validate_ranges(self) -> DecimalArithmeticConfig:
        if self.max_num_decimal_places < self.min_num_decimal_places:
            raise ValueError(
                f"max_num_decimal_places={self.max_num_decimal_places} must be >= "
                f"min_num_decimal_places={self.min_num_decimal_places}"
            )
        if self.max_terms < self.min_terms:
            raise ValueError(f"max_terms={self.max_terms} must be >= min_terms={self.min_terms}")
        if self.precision <= self.max_num_decimal_places + 1:
            raise ValueError(
                f"precision={self.precision} must be at least 2 greater than "
                f"max_num_decimal_places={self.max_num_decimal_places}"
            )
        return self


class LegCountingConfig(RLGymModel):
    min_animals: int = Field(default=3, strict=True, ge=1)
    max_animals: int = Field(default=10, strict=True, ge=1)
    min_instances: int = Field(default=1, strict=True, ge=1)
    max_instances: int = Field(default=15, strict=True, ge=1)

    @model_validator(mode="after")
    def _validate_ranges(self) -> LegCountingConfig:
        if self.max_animals < self.min_animals:
            raise ValueError(f"max_animals={self.max_animals} must be >= min_animals={self.min_animals}")
        if self.max_animals > 37:
            raise ValueError(f"max_animals={self.max_animals} must not exceed the 37 available animals")
        if self.max_instances < self.min_instances:
            raise ValueError(f"max_instances={self.max_instances} must be >= min_instances={self.min_instances}")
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
            raise ValueError(f"max_words={self.max_words} must be >= min_words={self.min_words}")
        if self.max_word_length < self.min_word_length:
            raise ValueError(
                f"max_word_length={self.max_word_length} must be >= min_word_length={self.min_word_length}"
            )
        if not self.vocabulary or any(not item.isalpha() for item in self.vocabulary):
            raise ValueError("word_sorting.vocabulary must contain alphabetic words")
        eligible = {word for word in self.vocabulary if self.min_word_length <= len(word) <= self.max_word_length}
        if len(eligible) < self.max_words:
            raise ValueError(
                f"word_sorting.vocabulary has {len(eligible)} distinct eligible words within "
                f"min_word_length={self.min_word_length} and max_word_length={self.max_word_length}, "
                f"fewer than max_words={self.max_words}"
            )
        return self


def _integer_level(value: object) -> int:
    # Literal comparisons alone accept True or 1.0 as level 1.
    if type(value) is not int:
        raise ValueError(f"curriculum level must be an integer, got {value!r}")
    return value


class CurriculumConfig(RLGymModel):
    levels: tuple[Annotated[Literal[1, 2, 3], BeforeValidator(_integer_level)], ...] = Field(
        default=(1, 2, 3), min_length=1
    )
    process_weight: float = Field(default=0.5, strict=True, gt=0, lt=1)


class RLGymConfig(RLGymModel):
    """One seed/size recipe; a non-None subconfig enables that task."""

    seed: int = Field(default=0, strict=True, ge=0)
    size: int = Field(default=2, strict=True, ge=1)
    arithmetic: ArithmeticConfig | None = Field(default_factory=ArithmeticConfig)
    search: SearchConfig | None = Field(default_factory=SearchConfig)
    decimal_arithmetic: DecimalArithmeticConfig | None = None
    leg_counting: LegCountingConfig | None = None
    word_sorting: WordSortingConfig | None = None
    curriculum: CurriculumConfig | None = None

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
                "curriculum",
            )
            if (config := getattr(self, name)) is not None
        )


IFEVAL_DATASET = "google/IFEval"
# Pinned ``main`` revision of ``google/IFEval`` (541 rows, Apache-2.0); never
# a floating ``main`` reference.
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
IFEVAL_LICENSE = "Apache-2.0"
MULTI_IF_DATASET = "facebook/Multi-IF"
# Pinned ``main`` revision of ``facebook/Multi-IF`` (4501 rows, CC-BY-NC-2.0).
MULTI_IF_REVISION = "0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa"
MULTI_IF_LICENSE = "CC-BY-NC-2.0"
BUILTIN_SOURCE_DATASET = "titaninfra.if_gym"
BUILTIN_LICENSE = "BSD-3-Clause"
IF_DATASET_PATH: Final = "titaninfra.rl.gym:if_gym_dataset"
IF_FACTORY_PATH: Final = "titaninfra.rl.gym:make_if_environment"
IF_GROUP_REWARD_PATH = "titaninfra.rl.gym:if_turn_rewards"
IF_GYM_VERSION = "1"

# Single-turn sources carry one user instruction and no follow-ups; multi-turn
# sources carry a turn budget of three assistant turns with up to two follow-up
# user messages. The budget is an upper bound, not a per-sample guarantee: the
# pinned Multi-IF revision publishes two-turn rows (null turn-3 fields) that
# complete at turn 2 under the same budget.
SOURCE_MAX_TURNS = {
    "builtin_single": 1,
    "ifeval": 1,
    "builtin_multi": 3,
    "multi_if": 3,
}


class IFGymConfig(ConfigModel):
    """One source/split/size/seed selection of instruction-following tasks.

    ``size`` and ``seed`` are strict integers (bool, float and string inputs
    are validation errors, never lax-coerced); ``size`` must be positive and
    is bounded above by the selected source/split pool at dataset build time.
    ``max_turns`` is derived from ``source`` — never set independently — so a
    recipe cannot pair a three-turn dataset with a single-turn budget.
    """

    model_config = ConfigDict(frozen=True)

    source: Literal["builtin_single", "builtin_multi", "ifeval", "multi_if"] = "builtin_single"
    split: Literal["train", "heldout"] = "train"
    size: int = Field(default=4, strict=True, ge=1)
    seed: int = Field(default=0, strict=True, ge=0)

    @property
    def max_turns(self) -> int:
        """Turn budget of the selected source (1 or 3); an upper bound — a
        per-sample conversation (e.g. a published two-turn Multi-IF row) may
        complete earlier under the same budget."""
        return SOURCE_MAX_TURNS[self.source]


__all__ = [
    "BUILTIN_LICENSE",
    "BUILTIN_SOURCE_DATASET",
    "IFEVAL_DATASET",
    "IFEVAL_LICENSE",
    "IFEVAL_REVISION",
    "IF_DATASET_PATH",
    "IF_FACTORY_PATH",
    "IF_GROUP_REWARD_PATH",
    "IF_GYM_VERSION",
    "MULTI_IF_DATASET",
    "MULTI_IF_LICENSE",
    "MULTI_IF_REVISION",
    "RL_GYM_DATASET_PATH",
    "RL_GYM_FACTORY_PATH",
    "RL_GYM_REWARD_FN_PATH",
    "RL_GYM_VERSION",
    "SOURCE_MAX_TURNS",
    "ArithmeticConfig",
    "CurriculumConfig",
    "DecimalArithmeticConfig",
    "IFGymConfig",
    "LegCountingConfig",
    "RLGymConfig",
    "SearchConfig",
    "SearchTaskConfig",
    "WordSortingConfig",
    "normalize_trusted_path",
]
