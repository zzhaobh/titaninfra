"""Resolve trainability on transformed target parameters and check the live optimizer."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import chain
from math import prod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import nn


# Legacy RL text recipes can list training-side alternatives for one frozen
# subtree. Model-specific vision controls still check every actual component.
RL_VISION_ROOTS = ("vision_tower", "projector", "vision_encoder", "mm_projector", "multi_modal_projector")


def parameter_aliases(parameters: Mapping[str, nn.Parameter]) -> dict[str, list[str]]:
    """Use the first FQN seen by named_parameters as the physical owner."""
    groups = defaultdict(list)
    for name, param in parameters.items():
        groups[id(param)].append(name)
    return {names[0]: names[1:] for names in groups.values() if len(names) > 1}


def verify_optimizer_ownership(optimizers: Any, trainable: Mapping[int, str], *, label: str = "Target") -> None:
    """Check physical owners, including optimizer state left outside a live group."""
    if hasattr(optimizers, "optimizers"):
        optimizers = optimizers.optimizers
    elif hasattr(optimizers, "param_groups"):
        optimizers = [optimizers]
    claimed = set()
    for optimizer in optimizers:
        owned = set()
        for group in optimizer.param_groups:
            for param in group["params"]:
                key = id(param)
                if key not in trainable:
                    raise ValueError(f"{label} optimizer owns a frozen or unrelated parameter")
                if key in claimed:
                    raise ValueError(f"{label} parameter {trainable[key]!r} has multiple optimizer owners")
                claimed.add(key)
                owned.add(key)
        if any(id(param) not in owned for param in optimizer.state):
            raise ValueError(f"{label} optimizer has state for a frozen or unowned parameter")
    if missing := trainable.keys() - claimed:
        raise ValueError(f"{label} parameter {trainable[next(iter(missing))]!r} has no optimizer owner")


def _inventory(
    model_parts: Iterable[nn.Module],
) -> tuple[dict[str, nn.Parameter], tuple[tuple[str, str], ...]]:
    named = {}
    for part in model_parts:
        for raw, param in part.named_parameters(remove_duplicate=False):
            name = raw
            if "_checkpoint_wrapped_module" in raw:
                from torchtitan.components.checkpointer.utils import canonical_fqn

                name = canonical_fqn(raw)
            if name in named:
                raise ValueError(f"Duplicate target parameter FQN {name!r}")
            named[name] = param
    aliases = tuple((alias, owner) for owner, uses in parameter_aliases(named).items() for alias in uses)
    for alias, _ in aliases:
        del named[alias]
    return named, aliases


@dataclass(frozen=True, slots=True)
class ParameterOwnership:
    """Target FQNs and global shapes, independent of tensor identities across builds."""

    trainable: tuple[str, ...]
    frozen: tuple[str, ...]
    aliases: tuple[tuple[str, str], ...]
    matches: tuple[tuple[str, tuple[str, ...]], ...]
    shapes: tuple[tuple[str, tuple[int, ...]], ...]
    draft_only: bool
    legacy_zero_lr: bool

    @property
    def trainable_parameters(self) -> int:
        active = set(self.trainable)
        return sum(prod(shape) for name, shape in self.shapes if name in active)

    @property
    def frozen_parameters(self) -> int:
        return sum(prod(shape) for _, shape in self.shapes) - self.trainable_parameters

    def for_stage(self, stage_names: Iterable[Iterable[str]], rank: int) -> ParameterOwnership:
        """Project an already resolved root onto a complete, disjoint pipeline partition."""
        stages = tuple(frozenset(names) for names in stage_names)
        inventory = dict(self.shapes).keys() | dict(self.aliases).keys()
        if set().union(*stages) != inventory or sum(map(len, stages)) != len(inventory):
            raise ValueError("Pipeline partition has missing, duplicate or unexpected target parameters")
        local = stages[rank]
        if any((alias in local) != (owner in local) for alias, owner in self.aliases):
            raise ValueError("A tied parameter crosses pipeline stages without a shared optimizer owner")
        return replace(
            self,
            trainable=tuple(name for name in self.trainable if name in local),
            frozen=tuple(name for name in self.frozen if name in local),
            aliases=tuple(pair for pair in self.aliases if pair[0] in local),
            shapes=tuple(pair for pair in self.shapes if pair[0] in local),
            matches=tuple((rule, tuple(n for n in hits if n in local)) for rule, hits in self.matches),
        )

    def _bind(self, model_parts: Iterable[nn.Module]) -> dict[str, nn.Parameter]:
        params, aliases = _inventory(model_parts)
        if dict(aliases) != dict(self.aliases):
            raise ValueError("Target parameter aliases changed after ownership resolution")
        if {name: tuple(p.shape) for name, p in params.items()} != dict(self.shapes):
            raise ValueError("Target parameter names or global shapes changed after ownership resolution")
        for name in self.trainable:
            if not params[name].requires_grad:
                raise ValueError(f"Expected trainable parameter {name!r} is frozen by its component")
        for name in self.frozen:
            if not params[name].is_leaf or params[name].grad is not None:
                raise ValueError(f"Cannot freeze {name!r} with a gradient or a non-leaf parameter")
        return params

    def apply(self, model_parts: Iterable[nn.Module]) -> tuple[nn.Parameter, ...]:
        """Validate all owners before changing flags. Return the unique clipping inputs."""
        params = self._bind(model_parts)
        for name in self.frozen:
            if params[name].requires_grad:
                params[name].requires_grad_(False)
        # Match the live model order even when the plan grouped owners by shape.
        return tuple(param for param in params.values() if param.requires_grad)

    def bind_optimizer(self, model_parts: Iterable[nn.Module], optim: Any) -> None:
        """Check TorchTitan's pre-group clipping snapshot before replacing it in native order."""
        if self.legacy_zero_lr:
            self.verify(model_parts, optim.optimizers)
            return
        active = [p for p in optim.parameters if p.requires_grad]
        self.verify(model_parts, optim.optimizers, clipping=active)
        optim.parameters = active

    def verify(
        self,
        model_parts: Iterable[nn.Module],
        optimizers: Any = None,
        *,
        clipping: Iterable[nn.Parameter] | None = None,
    ) -> None:
        """Recheck live global DTensor shapes, ties, gradients and optional local owners."""
        params = self._bind(model_parts)
        for name in self.frozen:
            if params[name].requires_grad:
                raise ValueError(f"Expected frozen parameter {name!r} is still trainable")
        active = {id(params[name]): name for name in self.trainable}
        if clipping is not None:
            ids = list(map(id, clipping))
            if len(ids) != len(active) or set(ids) != active.keys():
                raise ValueError("Gradient clipping must include each trainable target parameter exactly once")
        if optimizers is not None:
            if self.draft_only:
                raise ValueError("draft_only cannot own a target optimizer")
            verify_optimizer_ownership(optimizers, active)


def resolve_parameter_ownership(
    model_parts: Iterable[nn.Module],
    *,
    freeze_params: list[str] | tuple[str, ...] | None = (),
    vision_roots: Iterable[str] = (),
    draft_only: bool = False,
    legacy_zero_lr: bool = False,
) -> ParameterOwnership:
    """Read a complete target after component transforms, before optimizer construction.

    Use a complete meta model when a pipeline stage cannot see all names.
    Layout-specific sharding and component guards remain with their owners.
    Only a verified historical zero-LR resume should set legacy_zero_lr.
    """
    params, aliases = _inventory(model_parts)
    return resolve_ownership_metadata(
        {name: tuple(param.shape) for name, param in params.items()},
        aliases=aliases,
        frozen=(name for name, param in params.items() if not param.requires_grad),
        freeze_params=freeze_params,
        vision_roots=vision_roots,
        draft_only=draft_only,
        legacy_zero_lr=legacy_zero_lr,
    )


def match_freeze_rules(
    names: Iterable[str],
    freeze_params: list[str] | tuple[str, ...] | None,
    *,
    vision_roots: Iterable[str] = (),
) -> dict[str, set[str]]:
    """Match all declared spellings before changing a single parameter."""
    from titaninfra.config.train import compile_freeze_patterns

    patterns = compile_freeze_patterns(freeze_params or ())
    matches: dict[str, set[str]] = {rule.pattern: set() for rule in patterns}
    roots = {root.removesuffix(".") for root in vision_roots}
    prefixes = tuple(root + "." for root in roots)
    matched_root = False
    for name in names:
        for rule in patterns:
            if rule.search(name):
                matches[rule.pattern].add(name)
                if rule.pattern in roots and name.startswith(prefixes):
                    matched_root = True
    missing = {rule for rule, hits in matches.items() if not hits}
    if matched_root:
        missing.difference_update(roots)
    if missing:
        raise ValueError(f"freeze_params patterns {sorted(missing)!r} matched no training parameter")
    return matches


def resolve_ownership_metadata(
    shapes: Mapping[str, tuple[int, ...]],
    *,
    aliases: Iterable[tuple[str, str]] = (),
    frozen: Iterable[str] = (),
    freeze_params: list[str] | tuple[str, ...] | None = (),
    vision_roots: Iterable[str] = (),
    draft_only: bool = False,
    legacy_zero_lr: bool = False,
) -> ParameterOwnership:
    """Resolve the same rules for offline geometry and complete model inventories.

    Shapes and component freezes use only physical owner names. Each extra
    alias points directly to one owner, as in ShapeReport.aliases.
    """
    if draft_only and legacy_zero_lr:
        raise ValueError("draft_only cannot restore a target optimizer with zero-LR groups")
    if not shapes:
        raise ValueError("Target has no parameters")
    aliases = tuple(aliases)
    alias_owners = dict(aliases)
    if len(alias_owners) != len(aliases) or alias_owners.keys() & shapes.keys():
        raise ValueError("Duplicate target parameter alias or physical owner")
    inactive = set(frozen)
    if unknown := (inactive | set(alias_owners.values())) - shapes.keys():
        raise ValueError(f"Unknown physical target parameter owners: {sorted(unknown)!r}")
    for name, shape in shapes.items():
        if any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError(f"Invalid global shape for target parameter {name!r}")
    matches = match_freeze_rules(chain(shapes, alias_owners), freeze_params, vision_roots=vision_roots)
    selected = set().union(*matches.values())
    if not legacy_zero_lr and not draft_only:
        for alias, owner in aliases:
            if (owner in selected) != (alias in selected):
                raise ValueError(f"Conflicting freeze_params for shared parameter {owner!r} and {alias!r}")
    if draft_only:
        inactive.update(shapes)
    elif not legacy_zero_lr:
        inactive.update(selected)
    active = tuple(name for name in shapes if name not in inactive)
    if not draft_only and not any(prod(shapes[name]) for name in active):
        raise ValueError("No trainable target parameters remain after freezing")
    return ParameterOwnership(
        trainable=active,
        frozen=tuple(name for name in shapes if name in inactive),
        aliases=aliases,
        matches=tuple(
            (rule, tuple(sorted({alias_owners.get(name, name) for name in names})))
            for rule, names in matches.items()
        ),
        shapes=tuple(shapes.items()),
        draft_only=draft_only,
        legacy_zero_lr=legacy_zero_lr,
    )
