"""Model-declared parameter boundaries for vision training and checkpoint verification."""

from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass
from typing import Literal

from titaninfra.config.vision_training import VisionGroupTrainingConfig, VisionTrainingConfig

__all__ = [
    "VisionGroupTrainingConfig",
    "VisionGroupTrainingPlan",
    "VisionParameterLayout",
    "VisionTrainingConfig",
    "VisionTrainingPlan",
    "resolve_vision_training",
]


@dataclass(frozen=True, slots=True)
class VisionParameterLayout:
    """The connector may be a submodule of the backbone or a separate projector."""

    backbone: str
    connector: str

    def __post_init__(self):
        if not all(
            isinstance(path, str) and all(part.isidentifier() for part in path.split("."))
            for path in (self.backbone, self.connector)
        ):
            raise ValueError("expected dotted vision module names")
        if self.backbone == self.connector or self.backbone.startswith(self.connector + "."):
            raise ValueError("the vision connector cannot contain the backbone")

    @property
    def roots(self) -> tuple[str, ...]:
        if self.connector.startswith(self.backbone + "."):
            return (self.backbone,)
        return self.backbone, self.connector

    def partition(self, names: Iterable[str]) -> tuple[set[str], set[str]]:
        """Use exact module boundaries. Each physical parameter belongs to at most one group."""
        names = set(names)
        connector = {name for name in names if name.startswith(self.connector + ".")}
        backbone = {name for name in names if name.startswith(self.backbone + ".")} - connector
        if not backbone or not connector:
            raise ValueError("inconsistent Grain vision parameter layout, missing backbone or connector")
        return backbone, connector


VisionGroup = Literal["backbone", "connector"]
VisionStage = Literal["sft", "rl"]
_GROUPS = frozenset(("backbone", "connector"))


@dataclass(frozen=True, slots=True)
class VisionGroupTrainingPlan:
    name: VisionGroup
    parameter_names: tuple[str, ...]
    frozen: bool
    lr_multiplier: float | None


@dataclass(frozen=True, slots=True)
class VisionTrainingPlan:
    backbone: VisionGroupTrainingPlan
    connector: VisionGroupTrainingPlan

    @property
    def groups(self) -> tuple[VisionGroupTrainingPlan, VisionGroupTrainingPlan]:
        return self.backbone, self.connector

    def audit(self) -> dict:
        return asdict(self)


def resolve_vision_training(
    config: VisionTrainingConfig | None,
    *,
    layout: VisionParameterLayout | None,
    named_parameters: Iterable[tuple[str, object]],
    stage: VisionStage,
    frozen_groups: Collection[VisionGroup] | None = None,
    published_groups: Collection[VisionGroup] = (),
) -> VisionTrainingPlan | None:
    """Resolve a model-declared vision partition before constructing optimizers.

    Supply named_parameters(remove_duplicate=False) so aliases spanning
    optimizer groups can be detected. frozen_groups supplies inherited stage
    defaults. An explicit freeze flag overrides an inherited default, while
    frozen groups always omit the LR multiplier. published_groups is a
    caller-owned RL capability gate for verified weight synchronization.
    """
    if config is None or (config.backbone is None and config.connector is None):
        return None
    if stage not in ("sft", "rl"):
        raise ValueError("vision training controls require the SFT or RL stage")
    if layout is None:
        raise ValueError("the model has no declared vision training layout")
    defaults = (_GROUPS if stage == "rl" else frozenset()) if frozen_groups is None else frozenset(frozen_groups)
    published = frozenset(published_groups)
    if not (defaults | published) <= _GROUPS:
        raise ValueError("unknown vision training group")

    by_name = {}
    for name, parameter in named_parameters:
        if name in by_name and by_name[name] is not parameter:
            raise ValueError(f"parameter name {name!r} refers to multiple physical parameters")
        by_name[name] = parameter
    backbone, connector = layout.partition(by_name)
    owners = {}
    names_by_group = {"backbone": [], "connector": []}
    for name, parameter in by_name.items():
        group = "backbone" if name in backbone else "connector" if name in connector else "language"
        key = id(parameter)
        if key in owners:
            previous_group, previous_name = owners[key]
            if previous_group != group:
                raise ValueError(f"physical parameter {previous_name!r} aliases {name!r} across optimizer groups")
            continue
        owners[key] = (group, name)
        if group != "language":
            names_by_group[group].append(name)

    def plan(group):
        options = getattr(config, group)
        frozen = group in defaults if options is None or options.freeze is None else options.freeze
        multiplier = None if options is None else options.lr_multiplier
        if stage == "rl" and group not in published and not frozen:
            raise ValueError(f"RL {group} training requires verified weight publication")
        if frozen and options is not None and options.freeze is None and multiplier is not None:
            raise ValueError(f"{group} LR multiplier requires an active group or explicit freeze")
        return VisionGroupTrainingPlan(
            name=group,
            parameter_names=tuple(names_by_group[group]),
            frozen=frozen,
            lr_multiplier=None if frozen else multiplier if multiplier is not None else 1.0,
        )

    return VisionTrainingPlan(backbone=plan("backbone"), connector=plan("connector"))
